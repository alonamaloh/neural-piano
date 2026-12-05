// HostTest plugin.vst3 song.mid out.wav [seconds]: load the plugin as a host would, play the MIDI file
// at 44.1 kHz in blocks of varying size, round-trip its state, write a 24-bit wav.
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_formats/juce_audio_formats.h>
#include <iostream>

int main(int argc, char** argv) {
    juce::ScopedJuceInitialiser_GUI init;
    if (argc < 4) { std::cerr << "usage: HostTest plugin.vst3 song.mid out.wav [seconds]\n"; return 2; }
    const double sr = 44100.0, seconds = argc > 4 ? std::atof(argv[4]) : 20.0;
    juce::AudioPluginFormatManager fm;
    fm.addFormat(std::make_unique<juce::VST3PluginFormat>());
    juce::OwnedArray<juce::PluginDescription> found;
    juce::VST3PluginFormat vst3;
    vst3.findAllTypesForFile(found, argv[1]);
    if (found.isEmpty()) { std::cerr << "no plugin found in " << argv[1] << "\n"; return 1; }
    std::cout << "found: " << found[0]->name << " (" << found[0]->pluginFormatName << "), instrument: " << found[0]->isInstrument << "\n";
    juce::String err;
    auto p = fm.createPluginInstance(*found[0], sr, 512, err);
    if (!p) { std::cerr << "load failed: " << err << "\n"; return 1; }
    p->setPlayConfigDetails(0, 2, sr, 1024);
    p->prepareToPlay(sr, 1024);
    std::cout << "latency " << p->getLatencySamples() << " samples; parameters:";
    for (auto* prm : p->getParameters()) std::cout << " [" << prm->getName(32) << " = " << prm->getCurrentValueAsText() << "]";
    std::cout << "\n";
    // state round trip
    juce::MemoryBlock state; p->getStateInformation(state); p->setStateInformation(state.getData(), (int) state.getSize());
    // MIDI file -> events in samples
    juce::FileInputStream in{juce::File(argv[2])};
    juce::MidiFile mf; if (!mf.readFrom(in)) { std::cerr << "cannot read MIDI\n"; return 1; }
    mf.convertTimestampTicksToSeconds();
    juce::MidiMessageSequence seq;
    for (int t = 0; t < mf.getNumTracks(); ++t) seq.addSequence(*mf.getTrack(t), 0.0);
    seq.sort();
    const int total = (int) (seconds * sr);
    juce::AudioBuffer<float> out(2, total);
    juce::Random rng(1);
    int pos = 0, ei = 0;
    auto t0 = juce::Time::getMillisecondCounterHiRes();
    while (pos < total) {
        int n = std::min(total - pos, 16 + rng.nextInt(1000));
        juce::AudioBuffer<float> buf(2, n); buf.clear();
        juce::MidiBuffer mb;
        while (ei < seq.getNumEvents()) {
            const auto& m = seq.getEventPointer(ei)->message;
            int s = (int) std::lround(m.getTimeStamp() * sr);
            if (s >= pos + n) break;
            if (m.isNoteOnOrOff() || m.isController()) mb.addEvent(m, std::max(0, s - pos));
            ++ei;
        }
        p->processBlock(buf, mb);
        for (int c = 0; c < 2; ++c) out.copyFrom(c, pos, buf, c, 0, n);
        pos += n;
    }
    auto ms = juce::Time::getMillisecondCounterHiRes() - t0;
    std::cout << "rendered " << seconds << " s in " << ms / 1000.0 << " s (" << seconds / (ms / 1000.0) << "x real time), peak "
              << out.getMagnitude(0, total) << "\n";
    juce::WavAudioFormat wav;
    std::unique_ptr<juce::OutputStream> os = std::make_unique<juce::FileOutputStream>(juce::File(argv[3]));
    juce::File(argv[3]).deleteFile();
    os = std::make_unique<juce::FileOutputStream>(juce::File(argv[3]));
    auto w = wav.createWriterFor(os, juce::AudioFormatWriterOptions{}.withSampleRate(sr).withNumChannels(2).withBitsPerSample(24));
    if (!w) { std::cerr << "cannot write wav\n"; return 1; }
    w->writeFromAudioSampleBuffer(out, 0, total);
    w.reset();
    p->releaseResources();
    std::cout << "wrote " << argv[3] << "\n";
    return 0;
}
