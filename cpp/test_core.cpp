// Drive PluginCore like a DAW: a MIDI performance as messages with sample offsets, host blocks
// of random size, any sample rate. Writes the output as a stereo wav.
//
//   ./test_core ko.bin res.bin events.bin out.wav SR [--block N | --random] [--seconds T] [--year Y]
#include "plugin_core.h"

#include <random>

static void write_wav(const std::string& path, const std::vector<float>& L, const std::vector<float>& R, int sr) {
    FILE* f = std::fopen(path.c_str(), "wb");
    uint32_t data = static_cast<uint32_t>(L.size() * 8), riff = 36 + data, fmt = 16, rate = sr, brate = sr * 8;
    uint16_t fl = 3, ch = 2, align = 8, bits = 32;                       // 32-bit float wav
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff, 4, 1, f); std::fwrite("WAVEfmt ", 1, 8, f);
    std::fwrite(&fmt, 4, 1, f); std::fwrite(&fl, 2, 1, f); std::fwrite(&ch, 2, 1, f);
    std::fwrite(&rate, 4, 1, f); std::fwrite(&brate, 4, 1, f); std::fwrite(&align, 2, 1, f);
    std::fwrite(&bits, 2, 1, f); std::fwrite("data", 1, 4, f); std::fwrite(&data, 4, 1, f);
    for (size_t i = 0; i < L.size(); ++i) { std::fwrite(&L[i], 4, 1, f); std::fwrite(&R[i], 4, 1, f); }
    std::fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: %s ko.bin res.bin events.bin out.wav SR [--block N|--random] [--seconds T] [--year Y]\n", argv[0]); return 2; }
    const double sr = std::atof(argv[5]);
    int block = 256; bool random = false; double seconds = 20; int year = -1; bool osc_only = false, res_only = false; float room = 1.0f; bool room_gate = false; float reverb = 1.0f; float wander = -1.0f; bool shared_noise = false; float mech_db = 0.0f; bool no_noise_tail = false;
    for (int i = 6; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--block") block = std::atoi(argv[++i]);
        else if (a == "--random") random = true;
        else if (a == "--seconds") seconds = std::atof(argv[++i]);
        else if (a == "--year") year = std::atoi(argv[++i]);
        else if (a == "--fp32") g_int16 = false;
        else if (a == "--osc-only") osc_only = true;
        else if (a == "--room") room = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--room-gate") room_gate = true;
        else if (a == "--res-only") res_only = true;
        else if (a == "--reverb") reverb = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--wander") wander = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--shared-noise") shared_noise = true;
        else if (a == "--mech-db") mech_db = static_cast<float>(std::atof(argv[++i]));
        else if (a == "--no-noise-tail") no_noise_tail = true;
    }
    PluginCore core(argv[1], argv[2]);
    if (year >= 0) core.eng.set_year(year);
    core.eng.timing = true;
    core.eng.room = room;
    core.eng.reverb = reverb;
    if (wander >= 0) core.eng.wb.WANDER = wander;
    core.eng.as.shared_noise = shared_noise;
    core.eng.g_mech = std::pow(10.0f, mech_db / 20.0f);
    core.eng.noise_tail = !no_noise_tail;
    core.eng.room_mode = room_gate ? 0 : 1;
    if (osc_only) core.eng.g_res = 0.0f;
    if (res_only) core.eng.g_osc = 0.0f;
    core.prepare(sr, 2048);
    auto ev = read_events(argv[3]);
    // events -> (host sample, MIDI message)
    std::vector<std::pair<long, MidiMsg>> msgs;
    for (auto& e : ev) {
        long s = std::lround(e.t * sr);
        MidiMsg m{0, 0, 0, 0};
        if (e.kind == EVT_ON) m = {0, 0x90, static_cast<uint8_t>(e.idx + 21), static_cast<uint8_t>(std::lround(e.value * 127))};
        else if (e.kind == EVT_OFF) m = {0, 0x80, static_cast<uint8_t>(e.idx + 21), 0};
        else m = {0, 0xB0, static_cast<uint8_t>(e.idx == 0 ? 64 : e.idx == 1 ? 66 : 67), static_cast<uint8_t>(std::lround(e.value * 127))};
        if (m.status == 0x90 && m.d2 == 0) m.d2 = 1;
        msgs.push_back({s, m});
    }
    const long total = static_cast<long>(seconds * sr);
    std::vector<float> L(total), R(total);
    std::mt19937 rng(1);
    std::vector<MidiMsg> blk;
    size_t mi = 0;
    long t = 0;
    auto T0 = std::chrono::steady_clock::now();
    while (t < total) {
        int n = random ? 1 + static_cast<int>(rng() % 2048) : block;
        n = static_cast<int>(std::min<long>(n, total - t));
        blk.clear();
        while (mi < msgs.size() && msgs[mi].first < t + n) {
            MidiMsg m = msgs[mi].second; m.offset = static_cast<int>(std::max(0L, msgs[mi].first - t));
            blk.push_back(m); ++mi;
        }
        core.process(&L[t], &R[t], n, blk.data(), static_cast<int>(blk.size()));
        t += n;
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
    write_wav(argv[4], L, R, static_cast<int>(sr));
    std::printf("%s products, %.0f Hz, %s blocks: %.1f s in %.1f s (%.2fx real time), latency %d samples\n",
                g_int16 ? "int16" : "fp32", sr,
                random ? "random" : std::to_string(block).c_str(), seconds, secs, seconds / secs, core.latency());
    const double frames = static_cast<double>(core.eng.frame);
    std::printf("  per 2 ms frame: KeyNetOsc %.0f us, residual vocoder %.0f us, oscillators %.0f us, other %.0f us\n",
                1e6 * core.eng.t_ko / frames, 1e6 * core.eng.t_res / frames, 1e6 * core.eng.t_osc / frames,
                1e6 * (secs - core.eng.t_ko - core.eng.t_res - core.eng.t_osc) / frames);
    const double* a = core.eng.ks.tk; const double* b = core.eng.rs.tr;
    std::printf("  KeyNetOsc: blocks %.0f, outputs %.0f, body %.0f, knocks+drive %.0f, strings %.0f us; "
                "residual: frame part %.0f, sample blocks %.0f, PQMF %.0f us; active keys %.1f\n",
                1e6 * a[0] / frames, 1e6 * a[1] / frames, 1e6 * a[2] / frames, 1e6 * a[3] / frames, 1e6 * a[4] / frames,
                1e6 * b[0] / frames, 1e6 * b[1] / frames, 1e6 * b[2] / frames, core.eng.ks_keys / frames);
    return 0;
}
