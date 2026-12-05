// Oscillator piano engine, 48 kHz stereo, one 2 ms frame (96 samples) at a time:
//   MIDI events -> MIDI features -> KeyNetOsc (keynet_osc.py): partial powers per channel + residual frame
//   -> oscillators (one steady tone per partial; stereo phase table)  +  residual vocoder (gan48.Vocoder48
//   on the residual frame, PQMF synthesis)  -> 96 stereo samples.
//
//   ./osc48 ko.bin res.bin events.bin out.wav [--seed S] [--seconds T]
//   ./osc48 ko.bin res.bin events.bin --check check.bin
//
// Files come from export_osc48.py (the recording year is folded in there). float32 math.
// The causal PQMF synthesis delays the residual by L/2 samples; the oscillators are delayed
// by the same amount so the two line up as in training (where synthesis was centred).

#include "engine48.h"

// ---------------------------------------------------------------------------

static void write_wav_stereo(const std::string& path, const std::vector<float>& L, const std::vector<float>& R, int sr) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    uint32_t data = static_cast<uint32_t>(L.size() * 4), riff = 36 + data, fmt = 16, rate = sr, brate = sr * 4;
    uint16_t pcm = 1, ch = 2, align = 4, bits = 16;
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff, 4, 1, f); std::fwrite("WAVEfmt ", 1, 8, f);
    std::fwrite(&fmt, 4, 1, f); std::fwrite(&pcm, 2, 1, f); std::fwrite(&ch, 2, 1, f);
    std::fwrite(&rate, 4, 1, f); std::fwrite(&brate, 4, 1, f); std::fwrite(&align, 2, 1, f);
    std::fwrite(&bits, 2, 1, f); std::fwrite("data", 1, 4, f); std::fwrite(&data, 4, 1, f);
    for (size_t i = 0; i < L.size(); ++i)
        for (float v : {L[i], R[i]}) {
            int16_t s = static_cast<int16_t>(std::lrint(std::max(-1.0f, std::min(1.0f, v)) * 32767.0f));
            std::fwrite(&s, 2, 1, f);
        }
    std::fclose(f);
}

static double max_abs_diff(const float* a, const float* b, size_t n, double* ref_max = nullptr) {
    double d = 0, m = 0;
    for (size_t i = 0; i < n; ++i) { d = std::max(d, static_cast<double>(std::fabs(a[i] - b[i]))); m = std::max(m, static_cast<double>(std::fabs(b[i]))); }
    if (ref_max) *ref_max = m;
    return d;
}

static constexpr int HOP = 96;

static int check(const KeyOsc& ko, const ResVoc& rv, const std::vector<Event>& ev, const std::string& path) {
    Reader r(path);
    char mg[4];
    if (std::fread(mg, 1, 4, r.f) != 4) throw std::runtime_error("empty check file");
    const bool two = !std::memcmp(mg, "CKO2", 4);
    if (two != rv.two) throw std::runtime_error("check file and residual model disagree (one or two branches)");
    const int n = r.i32(), k0 = r.i32();
    const size_t NF = MidiState::N_FEATURES, NB = static_cast<size_t>(ko.nc) * ko.nb, NQ = static_cast<size_t>(ko.nc) * 88 * ko.P;
    auto feats_ref = r.tensor(n * NF);
    auto xo_ref = r.tensor(n * NB);
    auto resid_ref = r.tensor(n * NB);                       // two branches: the mechanical frames
    auto qc_ref = r.tensor(n * NQ);
    auto noise = r.tensor(static_cast<size_t>(n) * rv.sub * rv.n_noise);
    auto yres_ref = r.tensor(static_cast<size_t>(ko.nc) * n * HOP);
    auto yosc_ref = r.tensor(static_cast<size_t>(ko.nc) * n * HOP);
    std::vector<float> ambA_ref;
    if (two) ambA_ref = r.tensor(static_cast<size_t>(n) * 2 * rv.NB);
    AmbStream as(rv, 0);
    std::vector<float> ambA(two ? static_cast<size_t>(n) * 2 * rv.NB : 0);
    std::vector<float> amb_audio(2 * HOP);

    KeyOscStream ks(ko);
    ks.want_xo = true;
    MidiState midi;
    std::vector<float> feats(n * NF), xo(n * NB), resid(n * NB), qc(n * NQ), qprev(NQ);
    Buf f(NF + 8);
    size_t ei = 0;
    for (long k = 0; k < k0 + n; ++k) {
        double t = (k + 1) / 500.0;
        while (ei < ev.size() && static_cast<float>(ev[ei].t) <= static_cast<float>(t)) midi.apply(ev[ei++]);
        midi.features(t, f.p);
        ks.frame(f.p);
        if (two) {
            as.frame(ks.floor_x.p, ks.xo.p, ko.nb, amb_audio.data());
            if (k >= k0) std::memcpy(&ambA[static_cast<size_t>(k - k0) * 2 * rv.NB], as.A.data(), 4 * 2 * rv.NB);
        }
        if (k == k0 - 1) std::memcpy(qprev.data(), ks.qc.p, 4 * NQ);
        if (k >= k0) {
            std::memcpy(&feats[(k - k0) * NF], f.p, 4 * NF);
            std::memcpy(&xo[(k - k0) * NB], ks.xo.p, 4 * NB);
            std::memcpy(&resid[(k - k0) * NB], two ? ks.mech_x.p : ks.resid_x.p, 4 * NB);
            std::memcpy(&qc[(k - k0) * NQ], ks.qc.p, 4 * NQ);
        }
    }
    double m, d;
    bool ok = true;
    d = max_abs_diff(feats.data(), feats_ref.data(), feats.size(), &m); std::printf("MIDI features   max |diff| %.3g (max |ref| %.3g)\n", d, m); ok &= d < 1e-3;
    d = max_abs_diff(xo.data(), xo_ref.data(), xo.size(), &m);        std::printf("KeyNetOsc frames max |diff| %.3g (max |ref| %.3g) (informational: partials carry the EQ at their own frequency)\n", d, m);
    d = max_abs_diff(resid.data(), resid_ref.data(), resid.size(), &m); std::printf("%s frames max |diff| %.3g (max |ref| %.3g)\n", two ? "mechanical" : "residual", d, m); ok &= d < 2e-2;
    double qmax = 0, qrel = 0;
    for (size_t i = 0; i < qc.size(); ++i) {
        qmax = std::max(qmax, static_cast<double>(qc_ref[i]));
        if (qc_ref[i] > 1e-3) qrel = std::max(qrel, std::fabs(qc[i] / qc_ref[i] - 1.0));
    }
    std::printf("partial powers  max relative diff %.3g (where > 1e-3; max %.3g)\n", qrel, qmax); ok &= qrel < 0.05;

    if (two) {
        double amax = 0, arel = 0;
        for (size_t i = 0; i < ambA.size(); ++i) { amax = std::max(amax, (double) ambA_ref[i]); arel = std::max(arel, (double) std::fabs(std::log(ambA[i] / ambA_ref[i]))); }
        std::printf("ambient band amplitudes max |log ratio| %.3g (= %.2f dB; max amplitude %.3g)\n", arel, 20 * arel / std::log(10.0), amax);
        ok &= arel < 0.12;                                   // within 1 dB (C++ frames use banded partial responses)
    }
    ResStream rs(rv, 0);
    std::vector<float> yres(static_cast<size_t>(ko.nc) * n * HOP), buf(2 * HOP);
    float gate = 0.0f;
    for (int k = 0; k < n; ++k) {
        float g0 = 1.0f, g1 = 1.0f;
        if (two) {                                           // the mechanical branch's gate, as in Engine::render
            const float* mx_ = &resid_ref[k * NB];
            float mx = -1e30f; for (size_t i = 0; i < NB; ++i) mx = std::max(mx, 3.0f * mx_[i]);
            double sum = 0; for (size_t i = 0; i < NB; ++i) sum += std::exp(3.0f * mx_[i] - mx);
            const float en = (mx + static_cast<float>(std::log(sum))) / 3.0f;
            g1 = 1.0f / (1.0f + std::exp(-rv.gate_a * (en - rv.gate_b))); g0 = gate; gate = g1;
        }
        rs.frame(&resid_ref[k * NB], &noise[static_cast<size_t>(k) * rv.sub * rv.n_noise], buf.data(), g0, g1);
        for (int c = 0; c < 2; ++c) std::memcpy(&yres[static_cast<size_t>(c) * n * HOP + k * HOP], &buf[c * HOP], 4 * HOP);
    }
    d = max_abs_diff(yres.data(), yres_ref.data(), yres.size(), &m); std::printf("residual audio  max |diff| %.3g (max |ref| %.3g)\n", d, m); ok &= d < 1e-3;

    OscBank ob(ko, HOP);
    ob.prime(qprev.data());
    std::vector<float> yosc(static_cast<size_t>(ko.nc) * n * HOP);
    for (int k = 0; k < n; ++k) {
        ob.frame(&qc_ref[k * NQ], buf.data());
        for (int c = 0; c < 2; ++c) std::memcpy(&yosc[static_cast<size_t>(c) * n * HOP + k * HOP], &buf[c * HOP], 4 * HOP);
    }
    d = max_abs_diff(yosc.data(), yosc_ref.data(), yosc.size(), &m); std::printf("oscillator audio max |diff| %.3g (max |ref| %.3g)\n", d, m); ok &= d < 1e-3 * std::max(1.0, m * 10);
    std::printf("%s\n", ok ? "CHECK OK" : "CHECK FAILED");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    try {
        if (argc < 5) {
            std::fprintf(stderr, "usage: %s ko.bin res.bin events.bin out.wav [--seed S] [--seconds T]\n"
                                 "       %s ko.bin res.bin events.bin --check check.bin\n", argv[0], argv[0]);
            return 2;
        }
        auto ev = read_events(argv[3]);
        for (int i = 5; i < argc; ++i) if (std::string(argv[i]) == "--fp32") g_int16 = false;
        std::printf("products: %s\n", g_int16 ? (std::string("int16, ") + isa_name(g_isa)).c_str() : "float32");
        if (std::string(argv[4]) == "--check") {
            KeyOsc ko(argv[1]);
            ResVoc rv(argv[2]);
            for (int i = 6; i + 1 < argc; ++i) if (std::string(argv[i]) == "--year") ko.set_year(std::atoi(argv[i + 1]));
            return check(ko, rv, ev, argv[5]);
        }
        uint64_t seed = 0;
        double seconds = 0;
        int year = -1;                                        // index into the model's years
        for (int i = 5; i + 1 < argc; i += 2) {
            std::string a = argv[i];
            if (a == "--seed") seed = std::strtoull(argv[i + 1], nullptr, 10);
            else if (a == "--seconds") seconds = std::atof(argv[i + 1]);
            else if (a == "--year") year = std::atoi(argv[i + 1]);
            else if (a == "--fp32") --i;
        }
        double end = (ev.empty() ? 0.0 : ev.back().t) + 2.0;
        if (seconds > 0) end = std::min(end, seconds);
        const long n_frames = static_cast<long>(end * 500.0);
        Engine eng(argv[1], argv[2], seed);
        if (year >= 0) eng.set_year(year);
        eng.timing = true;
        std::vector<float> L(n_frames * HOP), R(n_frames * HOP);
        size_t ei = 0;
        auto T0 = std::chrono::steady_clock::now();
        for (long k = 0; k < n_frames; ++k) {
            // feed the events of this frame (a plugin feeds them as they arrive)
            while (ei < ev.size() && ev[ei].t <= (k + 1) / 500.0 + 1e-9) eng.push(ev[ei++]);
            eng.render(&L[k * HOP], &R[k * HOP]);
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
        write_wav_stereo(argv[4], L, R, 48000);
        std::printf("%.1f s of audio in %.1f s (%.2fx real time, %.0f us per 2 ms frame), year %d\n",
                    n_frames / 500.0, secs, n_frames / 500.0 / secs, 1e6 * secs / n_frames, eng.year_label(eng.ko.year));
        std::printf("  KeyNetOsc %.0f us, residual vocoder %.0f us, oscillators %.0f us\n",
                    1e6 * eng.t_ko / n_frames, 1e6 * eng.t_res / n_frames, 1e6 * eng.t_osc / n_frames);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
