// The plugin's audio side, free of any plugin framework: host blocks of any size at any sample
// rate, MIDI messages with sample offsets in, stereo out. The engine runs at 48 kHz in 2 ms frames;
// a windowed-sinc resampler converts to the host's rate (bypassed at 48 kHz).
// Real-time safe after prepare(): no allocation, no locks.
#pragma once
#include "engine48.h"

// Arbitrary-ratio windowed-sinc interpolator (Kaiser window), table of phases, linear between them.
struct Resampler {
    static constexpr int HALF = 16, PHASES = 512;
    double ratio = 1.0;                      // input samples per output sample
    std::vector<float> table;                // [PHASES + 1][2 * HALF]
    void setup(double in_sr, double out_sr) {
        ratio = in_sr / out_sr;
        const double cutoff = std::min(1.0, out_sr / in_sr) * 0.94;      // of the input's Nyquist; margin for the transition
        const double beta = 8.0;
        auto bessel0 = [](double x) { double s = 1, t = 1; for (int k = 1; k < 30; ++k) { t *= (x / (2 * k)) * (x / (2 * k)); s += t; } return s; };
        table.assign(static_cast<size_t>(PHASES + 1) * 2 * HALF, 0.0f);
        for (int p = 0; p <= PHASES; ++p) {
            const double frac = static_cast<double>(p) / PHASES;
            for (int k = 0; k < 2 * HALF; ++k) {
                const double t = (k - HALF + 1) - frac;                  // tap k is input sample floor(pos) + k - HALF + 1
                const double x = M_PI * cutoff * t;
                const double sinc = std::fabs(t) < 1e-9 ? 1.0 : std::sin(x) / x;
                const double u = t / HALF;
                const double win = std::fabs(u) >= 1 ? 0.0 : bessel0(beta * std::sqrt(1 - u * u)) / bessel0(beta);
                table[static_cast<size_t>(p) * 2 * HALF + k] = static_cast<float>(cutoff * sinc * win);
            }
        }
    }
    // value at fractional input position (ipos + frac) from x (x[i] is input sample i - base)
    float at(const float* x, long i0, double frac) const {
        const double ph = frac * PHASES;
        const int p = static_cast<int>(ph);
        const float w = static_cast<float>(ph - p);
        const float* t0 = &table[static_cast<size_t>(p) * 2 * HALF];
        const float* t1 = t0 + 2 * HALF;
        const float* xs = x + i0 - HALF + 1;
        float a = 0.0f, b = 0.0f;
        for (int k = 0; k < 2 * HALF; ++k) { a += t0[k] * xs[k]; b += t1[k] * xs[k]; }
        return a + w * (b - a);
    }
};

struct MidiMsg { int offset; uint8_t status, d1, d2; };

struct PluginCore {
    int FIFO = 16384;                         // 48 kHz samples kept (ring); sized in prepare() to hold two host blocks' worth
    Engine eng;
    double host_sr = 48000.0;
    bool bypass = true;
    Resampler rs;
    std::vector<float> fl, fr;               // 48 kHz ring buffers, indexed by absolute sample number mod FIFO
    long written = 0;                        // 48 kHz samples rendered so far
    double pos = 0.0;                        // input position (48 kHz samples) of the next output sample
    long host_samples = 0;                   // host samples output so far (the host clock)
    float gain = 1.0f;
    std::vector<float> lin, rin;             // contiguous copies for the interpolator
    float frameL[Engine::HOP], frameR[Engine::HOP];

    PluginCore(const void* ko, size_t ko_n, const void* res, size_t res_n) : eng(ko, ko_n, res, res_n) { prepare(48000.0, 2048); }
    PluginCore(const std::string& ko, const std::string& res) : eng(ko, res) { prepare(48000.0, 2048); }

    // call outside the audio thread (allocates)
    void prepare(double sr, int max_block) {
        host_sr = sr;
        bypass = std::fabs(sr - 48000.0) < 1e-6;
        rs.setup(48000.0, sr);
        const int need = static_cast<int>(std::ceil(max_block * 48000.0 / sr)) + 4 * Resampler::HALF + 2 * Engine::HOP;
        FIFO = 16384;
        while (FIFO < 2 * need) FIFO *= 2;                  // low host rates (e.g. 11025 Hz) need more 48 kHz audio per block
        fl.assign(FIFO, 0.0f); fr.assign(FIFO, 0.0f);
        lin.assign(need + 4 * Resampler::HALF, 0.0f); rin.assign(need + 4 * Resampler::HALF, 0.0f);
        reset();
    }
    void reset() {
        eng.reset();
        std::fill(fl.begin(), fl.end(), 0.0f); std::fill(fr.begin(), fr.end(), 0.0f);
        // the resampler looks HALF samples ahead: start the output that far back (zeros before time 0)
        written = 0; pos = bypass ? 0.0 : -Resampler::HALF; host_samples = 0;
    }
    // delay of the output behind the MIDI, in host samples
    int latency() const {
        double d48 = eng.latency() + (bypass ? 0 : Resampler::HALF);
        return static_cast<int>(std::lround(d48 * host_sr / 48000.0));
    }

    void midi(const MidiMsg& m, double t) {
        const int type = m.status & 0xF0;
        if (type == 0x90 && m.d2 > 0) { if (m.d1 >= 21 && m.d1 <= 108) eng.note_on(t, m.d1 - 21, m.d2 / 127.0f); }
        else if (type == 0x80 || (type == 0x90 && m.d2 == 0)) { if (m.d1 >= 21 && m.d1 <= 108) eng.note_off(t, m.d1 - 21); }
        else if (type == 0xB0) {
            if (m.d1 == 64) eng.pedal(t, 0, m.d2 / 127.0f);              // sustain
            else if (m.d1 == 66) eng.pedal(t, 1, m.d2 / 127.0f);         // sostenuto
            else if (m.d1 == 67) eng.pedal(t, 2, m.d2 / 127.0f);         // soft
            else if (m.d1 == 120 || m.d1 == 123) eng.all_notes_off(t);    // all sound / notes off
        }
    }

    void render_until(long n48) {           // make sure 48 kHz samples [0, n48) exist
        while (written < n48) {
            eng.render(frameL, frameR);
            for (int i = 0; i < Engine::HOP; ++i) {
                fl[(written + i) % FIFO] = frameL[i]; fr[(written + i) % FIFO] = frameR[i];
            }
            written += Engine::HOP;
        }
    }

    // one host block: msgs sorted by offset (0 .. n-1)
    void process(float* outL, float* outR, int n, const MidiMsg* msgs, int n_msgs) {
        for (int i = 0; i < n_msgs; ++i)
            midi(msgs[i], (host_samples + msgs[i].offset) / host_sr);
        if (bypass) {
            const long start = host_samples;
            render_until(start + n);
            for (int i = 0; i < n; ++i) { outL[i] = gain * fl[(start + i) % FIFO]; outR[i] = gain * fr[(start + i) % FIFO]; }
        } else {
            const double last = pos + (n - 1) * rs.ratio;
            const long lo = static_cast<long>(std::floor(pos)) - Resampler::HALF + 1;
            const long hi = static_cast<long>(std::floor(last)) + Resampler::HALF + 1;
            render_until(hi);
            for (long i = lo; i < hi; ++i) {                      // contiguous copy (zeros before time 0)
                lin[i - lo] = i < 0 ? 0.0f : fl[i % FIFO];
                rin[i - lo] = i < 0 ? 0.0f : fr[i % FIFO];
            }
            for (int j = 0; j < n; ++j) {
                const double p = pos + j * rs.ratio;
                const long i0 = static_cast<long>(std::floor(p));
                const double frac = p - i0;
                const long rel = i0 - lo;
                outL[j] = gain * rs.at(lin.data(), rel, frac);
                outR[j] = gain * rs.at(rin.data(), rel, frac);
            }
            pos += n * rs.ratio;
        }
        host_samples += n;
    }
};
