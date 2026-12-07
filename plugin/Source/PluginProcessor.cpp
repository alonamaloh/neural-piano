// Neural Piano: JUCE wrapper around PluginCore (cpp/plugin_core.h).
// MIDI in (notes 21-108, sustain/sostenuto/soft pedals), stereo out at the host's rate.
#include <JuceHeader.h>

#include "BinaryData.h"
#include "plugin_core.h"

class NeuralPianoProcessor : public juce::AudioProcessor {
public:
    NeuralPianoProcessor()
        : AudioProcessor(BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true)),
          core(std::make_unique<PluginCore>(BinaryData::ko_bin, static_cast<size_t>(BinaryData::ko_binSize),
                                            BinaryData::res_bin, static_cast<size_t>(BinaryData::res_binSize))),
          params(*this, nullptr, "params", layout(*core)) {
        msgs.reserve(8192);
        yearParam = params.getRawParameterValue("year");
        volumeParam = params.getRawParameterValue("volume");
        roomParam = params.getRawParameterValue("room");
        reverbParam = params.getRawParameterValue("reverb");
    }

    static juce::AudioProcessorValueTreeState::ParameterLayout layout(const PluginCore& c) {
        juce::StringArray years;
        for (int i = 0; i < c.eng.n_years(); ++i) {
            const int y = c.eng.year_label(i);                     // MAESTRO years; 3000 = the Saarland Music Data piano
            years.add(y == 3000 ? juce::String("SMD studio") : "MAESTRO " + juce::String(y));
        }
        int def = std::max(0, years.indexOf("MAESTRO 2015"));
        juce::AudioProcessorValueTreeState::ParameterLayout l;
        l.add(std::make_unique<juce::AudioParameterChoice>(juce::ParameterID{"year", 1}, "Recording", years, def));
        l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{"volume", 1}, "Volume",
                                                          juce::NormalisableRange<float>(-24.0f, 12.0f, 0.1f), 0.0f));
        // residual (hiss, room, noise floor) level between note attacks; hammer and pedal noise are kept
        l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{"room", 1}, "Room & noise",
                                                          juce::NormalisableRange<float>(0.0f, 100.0f, 1.0f), 100.0f));
        // the hall's echo on the partials (0: dry piano, for your own reverb); no effect with models without a hall tail
        l.add(std::make_unique<juce::AudioParameterFloat>(juce::ParameterID{"reverb", 1}, "Reverb",
                                                          juce::NormalisableRange<float>(0.0f, 150.0f, 1.0f), 100.0f));
        return l;
    }

    const juce::String getName() const override { return "Neural Piano"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 3.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    bool isBusesLayoutSupported(const BusesLayout& l) const override {
        auto out = l.getMainOutputChannelSet();
        return out == juce::AudioChannelSet::stereo() || out == juce::AudioChannelSet::mono();
    }

    void prepareToPlay(double sampleRate, int samplesPerBlock) override {
        maxBlock = std::max(64, std::min(samplesPerBlock, 2048));
        core->prepare(sampleRate, maxBlock);                    // allocates: fine here, not in processBlock
        tmpL.assign(maxBlock, 0.0f); tmpR.assign(maxBlock, 0.0f);
        currentYear = -1;
        setLatencySamples(core->latency());
    }
    void releaseResources() override {}

    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) override {
        juce::ScopedNoDenormals noDenormals;
        const int year = static_cast<int>(yearParam->load());
        if (year != currentYear) { core->eng.set_year(year); currentYear = year; }
        core->gain = juce::Decibels::decibelsToGain(volumeParam->load());
        core->eng.room = roomParam->load() / 100.0f;
        core->eng.reverb = reverbParam->load() / 100.0f;

        const int n = buffer.getNumSamples();
        float* L = buffer.getWritePointer(0);
        float* R = buffer.getNumChannels() > 1 ? buffer.getWritePointer(1) : nullptr;
        // MIDI of the whole block, then render in chunks of at most maxBlock samples
        auto it = midi.cbegin();
        for (int start = 0; start < n; start += maxBlock) {
            const int len = std::min(maxBlock, n - start);
            msgs.clear();
            for (; it != midi.cend(); ++it) {
                const auto meta = *it;
                if (meta.samplePosition >= start + len) break;
                const auto m = meta.getMessage();
                if (m.getRawDataSize() < 3 && !m.isNoteOff()) continue;
                const uint8_t* d = m.getRawData();
                if (msgs.size() < msgs.capacity())
                    msgs.push_back({std::max(0, meta.samplePosition - start), d[0], d[1], m.getRawDataSize() > 2 ? d[2] : uint8_t(0)});
            }
            core->process(tmpL.data(), tmpR.data(), len, msgs.data(), static_cast<int>(msgs.size()));
            if (R) {
                std::memcpy(L + start, tmpL.data(), 4 * len);
                std::memcpy(R + start, tmpR.data(), 4 * len);
            } else {
                for (int i = 0; i < len; ++i) L[start + i] = 0.5f * (tmpL[i] + tmpR[i]);
            }
        }
        midi.clear();
    }

    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override { return new juce::GenericAudioProcessorEditor(*this); }

    void getStateInformation(juce::MemoryBlock& dest) override {
        if (auto xml = params.copyState().createXml()) copyXmlToBinary(*xml, dest);
    }
    void setStateInformation(const void* data, int size) override {
        if (auto xml = getXmlFromBinary(data, size))
            if (xml->hasTagName(params.state.getType())) params.replaceState(juce::ValueTree::fromXml(*xml));
    }

private:
    std::unique_ptr<PluginCore> core;
    juce::AudioProcessorValueTreeState params;
    std::atomic<float>* yearParam = nullptr;
    std::atomic<float>* volumeParam = nullptr;
    std::atomic<float>* roomParam = nullptr;
    std::atomic<float>* reverbParam = nullptr;
    std::vector<MidiMsg> msgs;
    std::vector<float> tmpL, tmpR;
    int maxBlock = 2048, currentYear = -1;
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(NeuralPianoProcessor)
};

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new NeuralPianoProcessor(); }
