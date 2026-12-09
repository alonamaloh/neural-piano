// Live headless playing on Linux, no DAW and no GUI: ALSA sequencer MIDI in
// (auto-subscribes to readable hardware ports), PluginCore, ALSA PCM out.
//
//   ./np_live ko.bin res.bin [--year IDX] [--reverb 0..1.5] [--room 0..1] [--gain dB]
//             [--rate 48000] [--buffer 128] [--device default] [--midi-name SUBSTR] [--test-note 60]
//
// --year is an index into the model's recording list (read from ko.bin, e.g.
// 0=MAESTRO 2004 ... last index=SMD studio). The engine runs at 48 kHz; other
// host rates go through PluginCore's resampler. Poll the sequencer fd before
// draining events: with PipeWire's ALSA seq plugin, event_input_pending alone
// does not fetch queued events (aseqdump and JUCE poll the same way). Ctrl-C quits.
#include "plugin_core.h"

#include <alsa/asoundlib.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <poll.h>
#include <set>
#include <string>
#include <utility>
#include <vector>

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

static float opt_f(const std::vector<std::string>& a, const char* k, float d) {
    for (size_t i = 0; i + 1 < a.size(); ++i) if (a[i] == k) return std::strtof(a[i + 1].c_str(), nullptr);
    return d;
}
static int opt_i(const std::vector<std::string>& a, const char* k, int d) {
    for (size_t i = 0; i + 1 < a.size(); ++i) if (a[i] == k) return std::atoi(a[i + 1].c_str());
    return d;
}
static std::string opt_s(const std::vector<std::string>& a, const char* k, const char* d) {
    for (size_t i = 0; i + 1 < a.size(); ++i) if (a[i] == k) return a[i + 1];
    return d;
}

int main(int argc, char** argv) {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.size() < 2) { std::fprintf(stderr, "usage: np_live ko.bin res.bin [options]\n"); return 2; }
    const int rate = opt_i(args, "--rate", 48000);
    int period = opt_i(args, "--buffer", 128);
    const std::string device = opt_s(args, "--device", "default");
    const std::string midi_name = opt_s(args, "--midi-name", "");
    const int test_note = opt_i(args, "--test-note", -1);
    const int year = opt_i(args, "--year", 0);

    PluginCore core(args[0], args[1]);
    core.eng.set_year(year);
    core.eng.reverb = opt_f(args, "--reverb", 1.0f);
    core.eng.room = opt_f(args, "--room", 1.0f);
    core.eng.room_mode = 1;
    core.gain = std::pow(10.0f, opt_f(args, "--gain", 0.0f) / 20.0f);
    core.prepare(rate, 4096);

    // ALSA sequencer (MIDI in)
    snd_seq_t* seq = nullptr;
    if (snd_seq_open(&seq, "default", SND_SEQ_OPEN_INPUT, SND_SEQ_NONBLOCK)) { std::perror("snd_seq_open"); return 1; }
    snd_seq_set_client_name(seq, "NeuralPianoLive");
    const int my_client = snd_seq_client_id(seq);
    const int my_port = snd_seq_create_simple_port(seq, "in",
        SND_SEQ_PORT_CAP_READ | SND_SEQ_PORT_CAP_WRITE |
        SND_SEQ_PORT_CAP_SUBS_READ | SND_SEQ_PORT_CAP_SUBS_WRITE,
        SND_SEQ_PORT_TYPE_MIDI_GENERIC);
    if (my_port < 0) { std::perror("snd_seq_create_port"); return 1; }
    std::set<std::pair<int, int>> subscribed;
    auto subscribe_all = [&]() {
        snd_seq_client_info_t* cinfo; snd_seq_port_info_t* pinfo;
        snd_seq_client_info_alloca(&cinfo); snd_seq_port_info_alloca(&pinfo);
        int client = -1;
        while (true) {
            snd_seq_client_info_set_client(cinfo, client);
            if (snd_seq_query_next_client(seq, cinfo) < 0) break;
            client = snd_seq_client_info_get_client(cinfo);
            if (client == 0 || client == my_client) continue;
            int port = -1;
            while (true) {
                snd_seq_port_info_set_client(pinfo, client);
                snd_seq_port_info_set_port(pinfo, port);
                if (snd_seq_query_next_port(seq, pinfo) < 0) break;
                port = snd_seq_port_info_get_port(pinfo);
                if (!(snd_seq_port_info_get_capability(pinfo) & SND_SEQ_PORT_CAP_READ)) continue;
                std::string pname = snd_seq_port_info_get_name(pinfo);
                if (!midi_name.empty() && pname.find(midi_name) == std::string::npos &&
                    std::string(snd_seq_client_info_get_name(cinfo)).find(midi_name) == std::string::npos) continue;
                if (!subscribed.insert({client, port}).second) continue;
                snd_seq_port_subscribe_t* sub; snd_seq_port_subscribe_alloca(&sub);
                snd_seq_addr_t sender{static_cast<uint8_t>(client), static_cast<uint8_t>(port)};
                snd_seq_addr_t dest{static_cast<uint8_t>(my_client), static_cast<uint8_t>(my_port)};
                snd_seq_port_subscribe_set_sender(sub, &sender);
                snd_seq_port_subscribe_set_dest(sub, &dest);
                if (snd_seq_subscribe_port(seq, sub) >= 0)
                    std::printf("[np_live] MIDI in: %s : %s (%d:%d)\n", snd_seq_client_info_get_name(cinfo), pname.c_str(), client, port);
            }
        }
    };
    subscribe_all();

    // ALSA PCM (audio out)
    snd_pcm_t* pcm = nullptr;
    if (snd_pcm_open(&pcm, device.c_str(), SND_PCM_STREAM_PLAYBACK, 0)) { std::perror("snd_pcm_open"); return 1; }
    snd_pcm_hw_params_t* hw; snd_pcm_hw_params_alloca(&hw);
    snd_pcm_hw_params_any(pcm, hw);
    snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED);
    snd_pcm_hw_params_set_format(pcm, hw, SND_PCM_FORMAT_FLOAT_LE);
    unsigned int r = static_cast<unsigned int>(rate);
    snd_pcm_hw_params_set_rate_near(pcm, hw, &r, nullptr);
    snd_pcm_hw_params_set_channels(pcm, hw, 2);
    snd_pcm_uframes_t per = static_cast<snd_pcm_uframes_t>(period);
    snd_pcm_hw_params_set_period_size_near(pcm, hw, &per, nullptr);
    snd_pcm_uframes_t buf = per * 4;
    snd_pcm_hw_params_set_buffer_size_near(pcm, hw, &buf);
    if (snd_pcm_hw_params(pcm, hw)) { std::perror("snd_pcm_hw_params"); return 1; }
    period = static_cast<int>(per);
    snd_pcm_prepare(pcm);

    std::signal(SIGINT, on_sig); std::signal(SIGTERM, on_sig);
    std::printf("[np_live] rate=%u period=%d latency=%d samples (%.1f ms) year=%d reverb=%.2f room=%.2f — Ctrl-C to quit%s\n",
                r, period, core.latency(), core.latency() * 1000.0 / static_cast<double>(r),
                year, core.eng.reverb, core.eng.room, test_note >= 0 ? " (test note sounding)" : "");
    std::fflush(stdout);

    const int nfds = snd_seq_poll_descriptors_count(seq, POLLIN);
    std::vector<struct pollfd> pfds(nfds > 0 ? nfds : 1);
    if (nfds > 0) snd_seq_poll_descriptors(seq, pfds.data(), nfds, POLLIN);

    std::vector<float> outL(4096), outR(4096), inter(8192);
    std::vector<MidiMsg> msgs;
    long host_samp = 0, n_notes = 0, n_seqev = 0;
    snd_seq_event_t* ev = nullptr;
    int since_scan = 1000000;
    while (!g_stop) {
        msgs.clear();
        if (nfds > 0 && poll(pfds.data(), nfds, 0) > 0) {
            while (snd_seq_event_input(seq, &ev) > 0 && ev) {
                ++n_seqev;
                // offset 0: events are drained once per period, jitter <= one period
                if (ev->type == SND_SEQ_EVENT_NOTEON && ev->data.note.velocity > 0) {
                    msgs.push_back({0, 0x90, ev->data.note.note, ev->data.note.velocity}); ++n_notes;
                } else if (ev->type == SND_SEQ_EVENT_NOTEOFF ||
                           (ev->type == SND_SEQ_EVENT_NOTEON && ev->data.note.velocity == 0)) {
                    msgs.push_back({0, 0x80, ev->data.note.note, 0});
                } else if (ev->type == SND_SEQ_EVENT_CONTROLLER) {
                    msgs.push_back({0, 0xB0, static_cast<uint8_t>(ev->data.control.param),
                                    static_cast<uint8_t>(ev->data.control.value)});
                }
            }
        }
        if (test_note >= 0) {
            if (host_samp == period * 4) { msgs.push_back({0, 0x90, static_cast<uint8_t>(test_note), 90}); ++n_notes; }
            if (host_samp == period * 4 + rate) msgs.push_back({0, 0x80, static_cast<uint8_t>(test_note), 0});
        }
        core.process(outL.data(), outR.data(), period, msgs.data(), static_cast<int>(msgs.size()));
        host_samp += period;
        for (int i = 0; i < period; ++i) { inter[2 * i] = outL[i]; inter[2 * i + 1] = outR[i]; }
        snd_pcm_sframes_t w = snd_pcm_writei(pcm, inter.data(), period);
        if (w < 0) w = snd_pcm_recover(pcm, static_cast<int>(w), 0);
        if (w < 0) { std::fprintf(stderr, "[np_live] snd_pcm_writei failed: %s\n", snd_strerror(static_cast<int>(w))); break; }
        if (++since_scan >= 60) { since_scan = 0; subscribe_all(); }  // pick up hot-plugged keyboards
    }
    snd_pcm_drain(pcm); snd_pcm_close(pcm); snd_seq_close(seq);
    std::printf("[np_live] stopped. notes received: %ld, seq events: %ld\n", n_notes, n_seqev);
    return 0;
}
