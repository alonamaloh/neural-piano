// The oscillator piano engine (MIDI -> 48 kHz stereo), as a library: KeyNetOsc, oscillator bank,
// residual vocoder, and Engine (events in, 96 samples per call). Used by osc48.cpp and the plugin.
// Model files from export_osc48.py: ko.bin (KOS2: all recording years) and res.bin (RES1).
#pragma once
#include "qlinear.h"
#include <algorithm>
#include <chrono>

static bool g_int16 = PIANO_X86;          // int16 products for the many-row matrices: x86 only (on ARM, fp32 is faster)               // int16 products for the many-row matrices (--fp32: off)

#include <array>

static constexpr int TAPS = 24;            // bank response bins kept per partial (export_osc48.TAPS)

static inline void exp3_inplace(float* x, int n, float cap = 8.0f) {     // x <- e^{3 min(x, cap)}
    const __m256 three = _mm256_set1_ps(3.0f), c = _mm256_set1_ps(cap);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(x + i, exp8(_mm256_mul_ps(three, _mm256_min_ps(_mm256_loadu_ps(x + i), c))));
    for (; i < n; ++i) x[i] = std::exp(3.0f * std::min(x[i], cap));
}

// ---------------------------------------------------------------------------
// KeyNetOsc
// ---------------------------------------------------------------------------

struct KeyOsc {
    int C, N, H, nb_blk, Cb, n_body, nb, nc, P, NN, NLO, NHI, J, NREL, out_pad, body_pad;
    float frame_sr, sr;
    Linear stem8, out, body_stem, body_out;
    Buf stem_bias, norm, body_norm, interp;
    std::vector<GBlock> blocks, body;
    Buf knock_exp, floor_exp, eq, valid, i0, w, start, Rb, g, a_free, tau_free, tau_damp, ped, gain, kp, freq, dph;
    std::vector<QBlock> qblocks;
    // per recording year (KOS2): the year's values are copied into stem_bias, eq, gain, freq, dph by set_year
    int n_years = 1, year = 0;
    std::vector<int> years;
    Buf all_bias, all_eq, all_gain, all_freq, all_dph;
    // optional (ROOM section): the learned hall tail per partial, a = decay per frame, g = feed, [nc][88 * P]
    bool has_room = false;
    Buf all_room_a, all_room_g, room_a, room_g;
    // optional (ROMB section): the hall tail of the noise, per bank bin [nc][nb], and its band-noise calibration
    bool has_noise_tail = false;
    Buf all_rb_a, all_rb_g, rb_a, rb_g;
    std::vector<int> band_of_bin; std::vector<float> c_band;

    explicit KeyOsc(const std::string& path) { Reader r(path); load(r); }
    KeyOsc(const void* data, size_t n) { Reader r(data, n); load(r); }

    void set_year(int y) {
        if (y < 0 || y >= n_years) return;
        year = y;
        const size_t KP = static_cast<size_t>(88) * P;
        std::memcpy(stem_bias.p, all_bias.p + static_cast<size_t>(y) * 88 * C, 4 * 88 * C);
        std::memcpy(eq.p, all_eq.p + static_cast<size_t>(y) * nc * nb, 4 * nc * nb);
        std::memcpy(gain.p, all_gain.p + static_cast<size_t>(y) * KP * nc, 4 * KP * nc);
        std::memcpy(freq.p, all_freq.p + static_cast<size_t>(y) * KP, 4 * KP);
        std::memcpy(dph.p, all_dph.p + static_cast<size_t>(y) * KP, 4 * KP);
        if (has_room) {
            std::memcpy(room_a.p, all_room_a.p + static_cast<size_t>(y) * nc * KP, 4 * nc * KP);
            std::memcpy(room_g.p, all_room_g.p + static_cast<size_t>(y) * nc * KP, 4 * nc * KP);
        }
        if (has_noise_tail) {
            std::memcpy(rb_a.p, all_rb_a.p + static_cast<size_t>(y) * nc * nb, 4 * nc * nb);
            std::memcpy(rb_g.p, all_rb_g.p + static_cast<size_t>(y) * nc * nb, 4 * nc * nb);
        }
    }

    void load(Reader& r) {
        char magic[4];
        if (r.read(magic, 1, 4) != 4) throw std::runtime_error("empty KeyNetOsc file");
        const bool multi = !std::memcmp(magic, "KOS2", 4);
        if (!multi && std::memcmp(magic, "KOS1", 4)) throw std::runtime_error("not a KeyNetOsc file");
        if (multi) { n_years = r.i32(); for (int i = 0; i < n_years; ++i) years.push_back(r.i32()); }
        else years.push_back(0);
        C = r.i32(); N = r.i32(); H = r.i32(); nb_blk = r.i32(); Cb = r.i32(); n_body = r.i32(); nb = r.i32();
        nc = r.i32(); P = r.i32(); NN = r.i32(); NLO = r.i32(); NHI = r.i32(); J = r.i32();
        frame_sr = r.get<float>(); sr = r.get<float>();
        NREL = NLO + NHI;
        out_pad = (nc * NN + J + P + 15) / 16 * 16;
        body_pad = (J + 15) / 16 * 16;
        stem8.load(r, C, 8);
        all_bias = to_buf(r.tensor(static_cast<size_t>(n_years) * 88 * C));
        stem_bias = Buf(static_cast<size_t>(88) * C);
        blocks.resize(nb_blk);
        for (auto& b : blocks) b.load(r, C, N, H);
        norm = to_buf(r.tensor(C));
        out.load(r, out_pad, C);
        interp = to_buf(r.tensor(static_cast<size_t>(NN) * NREL));
        body_stem.load(r, Cb, 6);
        body.resize(n_body);
        for (auto& b : body) b.load(r, Cb, Cb, 2 * Cb);
        body_norm = to_buf(r.tensor(Cb));
        body_out.load(r, body_pad, Cb);
        const size_t KP = static_cast<size_t>(88) * P;
        knock_exp = to_buf(r.tensor(static_cast<size_t>(nc) * J * nb));
        floor_exp = to_buf(r.tensor(static_cast<size_t>(nc) * nb));
        all_eq = to_buf(r.tensor(static_cast<size_t>(n_years) * nc * nb));
        eq = Buf(static_cast<size_t>(nc) * nb);
        valid = to_buf(r.tensor(KP)); i0 = to_buf(r.tensor(KP)); w = to_buf(r.tensor(KP));
        start = to_buf(r.tensor(KP)); Rb = to_buf(r.tensor(KP * TAPS));
        g = to_buf(r.tensor(KP)); a_free = to_buf(r.tensor(KP));
        tau_free = to_buf(r.tensor(KP)); tau_damp = to_buf(r.tensor(KP));
        ped = to_buf(r.tensor(2));
        all_gain = to_buf(r.tensor(n_years * KP * nc)); kp = to_buf(r.tensor(static_cast<size_t>(J) * KP));
        all_freq = to_buf(r.tensor(n_years * KP)); all_dph = to_buf(r.tensor(n_years * KP));
        gain = Buf(KP * nc); freq = Buf(KP); dph = Buf(KP);
        if (r.pos + 4 <= r.size) {
            char m2[4];
            r.read(m2, 1, 4);
            if (std::memcmp(m2, "ROOM", 4) != 0) throw std::runtime_error("unknown section in KeyNetOsc file");
            all_room_a = to_buf(r.tensor(n_years * nc * KP)); all_room_g = to_buf(r.tensor(n_years * nc * KP));
            room_a = Buf(nc * KP); room_g = Buf(nc * KP); has_room = true;
            if (r.pos + 4 <= r.size) {
                char m3[4];
                r.read(m3, 1, 4);
                if (std::memcmp(m3, "ROMB", 4) != 0) throw std::runtime_error("unknown section in KeyNetOsc file");
                all_rb_a = to_buf(r.tensor(static_cast<size_t>(n_years) * nc * nb)); all_rb_g = to_buf(r.tensor(static_cast<size_t>(n_years) * nc * nb));
                const std::vector<float> bb = r.tensor(nb);
                band_of_bin.resize(nb);
                for (int b = 0; b < nb; ++b) band_of_bin[b] = static_cast<int>(bb[b]);
                c_band = r.tensor(0);
                rb_a = Buf(static_cast<size_t>(nc) * nb); rb_g = Buf(static_cast<size_t>(nc) * nb); has_noise_tail = true;
            }
        }
        set_year(0);
        qblocks.resize(nb_blk);
        for (int i = 0; i < nb_blk; ++i) qblocks[i].from(blocks[i], 88);
    }
};

struct KeyOscStream {
    const KeyOsc& m;
    std::vector<Buf> hr, hi, ar, ai;           // hammer block states [88][N], gathered [K][N]
    std::vector<BlockState> bst;               // body block states
    Scratch s, sb;
    Buf in, x, xn, o, rel, relog, relm, noise, knock, kamp, xb, xbn, ob, hp, own, E, s_str, e_prev, ehat;
    Buf qc, resid_x, xo;                       // outputs: [nc][88][P], [nc][nb], [nc][nb]
    Buf mech_x, floor_x;                       // two-branch residual inputs: noise + knocks, steady floor (normalized, EQ)
    float prev_ped[3] = {}; bool first = true;
    int keys[88], n_active = 0; bool want_xo = false;
    float floor_scale = 1.0f;                  // steady background (hiss, air) in the residual's input
    double tk[5] = {};                         // seconds: stem+blocks, outputs, body, knocks+drive, string bank+gains
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    explicit KeyOscStream(const KeyOsc& m_)
        : m(m_), s(88, m_.C, m_.N, m_.H), sb(1, m_.Cb, m_.Cb, 2 * m_.Cb), in(88 * 8),
          x(static_cast<size_t>(88) * m_.C), xn(static_cast<size_t>(88) * m_.C), o(static_cast<size_t>(88) * m_.out_pad),
          rel(static_cast<size_t>(m_.nc) * m_.NREL + 8), relog(m_.NREL + 8), relm(m_.NREL + 8),
          noise(static_cast<size_t>(m_.nc) * m_.nb), knock(static_cast<size_t>(m_.nc) * m_.nb), kamp(m_.J + 8),
          xb(m_.Cb), xbn(m_.Cb), ob(m_.body_pad), hp(88 * m_.P), own(88 * m_.P), E(m_.nb + 8),
          s_str(88 * m_.P), e_prev(88 * m_.P), ehat(88 * m_.P),
          qc(static_cast<size_t>(m_.nc) * 88 * m_.P), resid_x(static_cast<size_t>(m_.nc) * m_.nb),
          xo(static_cast<size_t>(m_.nc) * m_.nb), mech_x(static_cast<size_t>(m_.nc) * m_.nb), floor_x(static_cast<size_t>(m_.nc) * m_.nb) {
        for (int i = 0; i < m.nb_blk; ++i) {
            hr.emplace_back(static_cast<size_t>(88) * m.N); hi.emplace_back(static_cast<size_t>(88) * m.N);
            ar.emplace_back(static_cast<size_t>(88) * m.N); ai.emplace_back(static_cast<size_t>(88) * m.N);
        }
        for (int i = 0; i < m.n_body; ++i) bst.emplace_back(m.Cb);
    }

    void reset() {
        for (auto& b : hr) std::memset(b.p, 0, 4 * b.n);
        for (auto& b : hi) std::memset(b.p, 0, 4 * b.n);
        for (auto& b : bst) { std::memset(b.hr.p, 0, 4 * b.hr.n); std::memset(b.hi.p, 0, 4 * b.hi.n); }
        std::memset(s_str.p, 0, 4 * s_str.n); std::memset(e_prev.p, 0, 4 * e_prev.n);
        first = true;
    }

    void frame(const float* f) {
        const int C = m.C, N = m.N, P = m.P, nb = m.nb, nc = m.nc, NREL = m.NREL, J = m.J;
        // 1. hammer path, active keys only
        int K = 0;
        for (int k = 0; k < 88; ++k) {
            bool active = f[88 + k] > 0.5f || (f[k] > 0.0f && f[176 + k] < 0.999f);
            if (!active) {
                for (int i = 0; i < m.nb_blk; ++i) {
                    std::memset(hr[i].p + static_cast<size_t>(k) * N, 0, 4 * N);
                    std::memset(hi[i].p + static_cast<size_t>(k) * N, 0, 4 * N);
                }
                continue;
            }
            float* row = in.p + K * 8;
            row[0] = f[k]; row[1] = f[88 + k]; row[2] = f[176 + k]; row[3] = f[264 + k];
            row[4] = f[352]; row[5] = f[353]; row[6] = f[354]; row[7] = -1.0f + 2.0f * k / 87.0f;
            keys[K++] = k;
        }
        n_active = K;
        std::memset(noise.p, 0, 4 * nc * nb);
        std::memset(hp.p, 0, 4 * 88 * P); std::memset(own.p, 0, 4 * 88 * P);
        for (int j = 0; j < J; ++j) kamp[j] = 0.0f;
        double c0 = now(), c1 = c0;
        if (K) {
            if (K == 1) m.stem8.apply(in.p, x.p); else m.stem8.apply_rows(in.p, 8, K, x.p, C, false);
            for (int t = 0; t < K; ++t) add_rows(x.p + t * C, m.stem_bias.p + static_cast<size_t>(keys[t]) * C, C);
            for (int i = 0; i < m.nb_blk; ++i) {
                for (int t = 0; t < K; ++t) {
                    std::memcpy(ar[i].p + t * N, hr[i].p + static_cast<size_t>(keys[t]) * N, 4 * N);
                    std::memcpy(ai[i].p + t * N, hi[i].p + static_cast<size_t>(keys[t]) * N, 4 * N);
                }
                if (g_int16) run_block_q(m.blocks[i], m.qblocks[i], x.p, K, ar[i].p, ai[i].p, s, true);
                else run_block(m.blocks[i], x.p, K, ar[i].p, ai[i].p, s, true);
                for (int t = 0; t < K; ++t) {
                    std::memcpy(hr[i].p + static_cast<size_t>(keys[t]) * N, ar[i].p + t * N, 4 * N);
                    std::memcpy(hi[i].p + static_cast<size_t>(keys[t]) * N, ai[i].p + t * N, 4 * N);
                }
            }
            c1 = now();
            for (int t = 0; t < K; ++t) rmsnorm(x.p + t * C, m.norm.p, xn.p + t * C, C);
            if (K == 1) m.out.apply(xn.p, o.p); else m.out.apply_rows(xn.p, C, K, o.p, m.out_pad, false);
            for (int t = 0; t < K; ++t) {
                const int k = keys[t];
                float* ot = o.p + static_cast<size_t>(t) * m.out_pad;
                for (int i = 0; i < m.out_pad; ++i) ot[i] = std::min(ot[i], 8.0f);
                for (int r = 0; r < NREL; ++r) relm[r] = 0.0f;
                for (int c = 0; c < nc; ++c) {                       // noise: control points -> relative bins
                    const float* ctrl = ot + c * m.NN;
                    for (int r = 0; r < NREL; ++r) relog[r] = 0.0f;
                    for (int j = 0; j < m.NN; ++j) {
                        const float cj = ctrl[j], *ip = m.interp.p + static_cast<size_t>(j) * NREL;
                        for (int r = 0; r < NREL; ++r) relog[r] += cj * ip[r];
                    }
                    exp3_inplace(relog.p, NREL, 1e30f);
                    float* nz = noise.p + static_cast<size_t>(c) * nb;
                    for (int r = 0; r < NREL; ++r) {
                        relm[r] += relog[r];
                        int b = 2 * k + r - m.NLO;
                        if (b >= 0 && b < nb) nz[b] += relog[r];
                    }
                }
                float* amp = ot + nc * m.NN;
                exp3_inplace(amp, J, 1e30f);
                for (int j = 0; j < J; ++j) kamp[j] += amp[j];
                float* q = ot + nc * m.NN + J;
                exp3_inplace(q, P, 1e30f);
                for (int h = 0; h < P; ++h) {
                    const size_t kh = static_cast<size_t>(k) * P + h;
                    hp[kh] = q[h] * m.valid[kh];
                    int i0 = static_cast<int>(m.i0[kh]);
                    int ri = std::min(std::max(i0 - 2 * k + m.NLO, 0), NREL - 2);
                    float wk = m.w[kh];
                    float on = relm[ri] * (1.0f - wk) + relm[ri + 1] * wk;
                    for (int j = 0; j < J; ++j) on += amp[j] * m.kp[static_cast<size_t>(j) * 88 * P + kh];
                    own[kh] = on + hp[kh];
                }
            }
        }
        double c2 = now();
        tk[0] += c1 - c0; tk[1] += c2 - c1;
        // 2. body path (pedals)
        if (first) { for (int p = 0; p < 3; ++p) prev_ped[p] = f[352 + p]; first = false; }
        float bin6[8] = {f[352], f[353], f[354], 4.0f * (f[352] - prev_ped[0]), 4.0f * (f[353] - prev_ped[1]),
                         4.0f * (f[354] - prev_ped[2]), 0.0f, 0.0f};
        for (int p = 0; p < 3; ++p) prev_ped[p] = f[352 + p];
        m.body_stem.apply(bin6, xb.p);
        for (int i = 0; i < m.n_body; ++i) run_block(m.body[i], xb.p, 1, bst[i].hr.p, bst[i].hi.p, sb);
        rmsnorm(xb.p, m.body_norm.p, xbn.p, m.Cb);
        m.body_out.apply(xbn.p, ob.p);
        exp3_inplace(ob.p, J);
        for (int j = 0; j < J; ++j) kamp[j] += ob[j];
        double c3 = now(); tk[2] += c3 - c2;
        // 3. knocks, soundboard drive, string bank
        for (int c = 0; c < nc; ++c)
            for (int b = 0; b < nb; ++b) {
                float v = 0.0f;
                for (int j = 0; j < J; ++j) v += kamp[j] * m.knock_exp[(static_cast<size_t>(c) * J + j) * nb + b];
                knock[static_cast<size_t>(c) * nb + b] = v;
            }
        for (int b = 0; b < nb; ++b) {
            float v = 0.0f;
            for (int c = 0; c < nc; ++c) v += noise[static_cast<size_t>(c) * nb + b] + knock[static_cast<size_t>(c) * nb + b];
            E[b] = v;
        }
        for (int t = 0; t < K; ++t)                                     // struck partials into the bins (mono)
            for (int h = 0; h < P; ++h) {
                const size_t kh = static_cast<size_t>(keys[t]) * P + h;
                if (hp[kh] <= 0.0f) continue;
                const int st = static_cast<int>(m.start[kh]);
                const float* rb = m.Rb.p + kh * TAPS;
                for (int i = 0; i < TAPS; ++i) E[st + i] += hp[kh] * rb[i];
            }
        double c4 = now(); tk[3] += c4 - c3;
        const float sus = 1.0f / (1.0f + std::exp(-(f[352] - m.ped[0]) / m.ped[1]));
        for (int kh = 0; kh < 88 * P; ++kh) {                          // soundboard power at each partial, minus its own
            int i0 = static_cast<int>(m.i0[kh]);
            float wk = m.w[kh];
            ehat[kh] = std::max(E[i0] * (1.0f - wk) + E[std::min(i0 + 1, nb - 1)] * wk - own[kh], 0.0f);
        }
        const __m256 neg_inv_fr = _mm256_set1_ps(-1.0f / m.frame_sr), one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps();
        for (int k = 0; k < 88; ++k) {
            const __m256 lift = _mm256_set1_ps(std::max(f[88 + k], sus));
            for (int h = 0; h < P; h += 8) {
                const size_t kh = static_cast<size_t>(k) * P + h;
                __m256 d = _mm256_loadu_ps(m.tau_damp.p + kh), fr = _mm256_loadu_ps(m.tau_free.p + kh);
                __m256 lt = _mm256_fmadd_ps(lift, _mm256_sub_ps(fr, d), d);
                __m256 a = exp8(_mm256_div_ps(neg_inv_fr, exp8(lt)));            // e^{-1 / (e^lt fr)}
                __m256 drive = _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(one, _mm256_loadu_ps(m.a_free.p + kh)),
                                                           _mm256_loadu_ps(m.g.p + kh)), _mm256_loadu_ps(e_prev.p + kh));
                __m256 sv = _mm256_fmadd_ps(a, _mm256_loadu_ps(s_str.p + kh), drive);
                _mm256_storeu_ps(s_str.p + kh, sv);
                _mm256_storeu_ps(e_prev.p + kh, _mm256_loadu_ps(ehat.p + kh));
                __m256 qa = _mm256_add_ps(_mm256_loadu_ps(hp.p + kh), _mm256_max_ps(sv, zero));
                for (int c = 0; c < nc; ++c) {
                    alignas(32) float gtmp[8];
                    for (int z = 0; z < 8; ++z) gtmp[z] = m.gain[(kh + z) * nc + c];
                    _mm256_storeu_ps(qc.p + (static_cast<size_t>(c) * 88 + k) * P + h, _mm256_mul_ps(qa, _mm256_load_ps(gtmp)));
                }
            }
        }
        tk[4] += now() - c4;
        // 4. residual frame (and the whole frame, for checking)
        for (int c = 0; c < nc; ++c)
            for (int b = 0; b < nb; ++b) {
                const size_t cb = static_cast<size_t>(c) * nb + b;
                float rp = noise[cb] + knock[cb] + m.floor_exp[cb];
                resid_x[cb] = std::log(noise[cb] + knock[cb] + floor_scale * m.floor_exp[cb] + 1e-30f) / 3.0f + m.eq[cb];
                mech_x[cb] = std::log(noise[cb] + knock[cb] + 1e-30f) / 3.0f + m.eq[cb];
                floor_x[cb] = std::log(m.floor_exp[cb]) / 3.0f + m.eq[cb];
                xo[cb] = rp * std::exp(3.0f * m.eq[cb]);          // qc already carries the EQ
            }
        if (want_xo) {
            for (int c = 0; c < nc; ++c)
                for (int kh = 0; kh < 88 * P; ++kh) {
                    float q = qc[static_cast<size_t>(c) * 88 * P + kh];
                    if (q <= 0.0f) continue;
                    const int st = static_cast<int>(m.start[kh]);
                    const float* rb = m.Rb.p + static_cast<size_t>(kh) * TAPS;
                    for (int i = 0; i < TAPS; ++i) xo[static_cast<size_t>(c) * nb + st + i] += q * rb[i];
                }
            for (int cb = 0; cb < nc * nb; ++cb) xo[cb] = std::log(xo[cb]) / 3.0f;
        }
    }
};

// ---------------------------------------------------------------------------
// Residual vocoder (gan48.Vocoder48) + causal PQMF synthesis
// ---------------------------------------------------------------------------

struct ResVoc {
    int Cf, Nf, Hf, nf, Cs, Ns, Hs, ns, n_noise, sub, n_cond, n_out, L, out_pad, M = 3, nc = 2;
    Linear frame_stem, up, noise_in, out;
    std::vector<GBlock> fb, sb;
    Buf frame_norm, out_norm, syn;               // syn [M][L]
    std::vector<QBlock> qsb;
    // RES2: this is the mechanical branch (gated) and an ambient branch follows
    bool two = false;
    float gate_a = 1.0f, gate_b = 0.0f;
    // optional (MCMP section): the hammer-and-key branch turned down for loud input, by up to comp_db,
    // ramping in linearly between input energies comp_e0 and comp_e1 (normalized log units)
    float comp_e0 = 0.0f, comp_e1 = 1.0f, comp_db = 0.0f;
    int amb_in = 0, amb_C = 0, NB = 0, n_oct = 9;
    float amb_smooth = 0.0f;
    Linear amb_inp, amb_m1, amb_m2;
    Buf sos;                                     // [NB][2 sections][b0 b1 b2 a0 a1 a2]
    explicit ResVoc(const std::string& path) { Reader r(path); load(r); }
    ResVoc(const void* data, size_t n) { Reader r(data, n); load(r); }
    void load(Reader& r) {
        char magic[4];
        if (r.read(magic, 1, 4) != 4) throw std::runtime_error("empty residual file");
        two = !std::memcmp(magic, "RES2", 4);
        if (!two && std::memcmp(magic, "RES1", 4)) throw std::runtime_error("not a residual file");
        Cf = r.i32(); Nf = r.i32(); Hf = r.i32(); nf = r.i32(); Cs = r.i32(); Ns = r.i32(); Hs = r.i32(); ns = r.i32();
        n_noise = r.i32(); sub = r.i32(); n_cond = r.i32(); n_out = r.i32(); L = r.i32();
        out_pad = (n_out + 15) / 16 * 16;
        frame_stem.load(r, Cf, n_cond);
        fb.resize(nf);
        for (auto& b : fb) b.load(r, Cf, Nf, Hf);
        frame_norm = to_buf(r.tensor(Cf));
        up.load(r, Cs, Cf);
        noise_in.load(r, Cs, n_noise);
        sb.resize(ns);
        for (auto& b : sb) b.load(r, Cs, Ns, Hs);
        out_norm = to_buf(r.tensor(Cs));
        out.load(r, out_pad, Cs);
        syn = to_buf(r.tensor(static_cast<size_t>(M) * L));
        qsb.resize(ns);
        for (int i = 0; i < ns; ++i) qsb[i].from(sb[i], sub);
        if (two) {
            gate_a = r.get<float>(); gate_b = r.get<float>();
            amb_in = r.i32(); amb_C = r.i32(); NB = r.i32(); n_oct = r.i32();
            amb_smooth = r.get<float>();
            amb_inp.load(r, amb_C, amb_in); amb_m1.load(r, amb_C, amb_C); amb_m2.load(r, 2 * NB, amb_C);
            sos = to_buf(r.tensor(static_cast<size_t>(NB) * 12));
            if (r.pos + 4 <= r.size) {
                char m2[4];
                r.read(m2, 1, 4);
                if (std::memcmp(m2, "MCMP", 4) != 0) throw std::runtime_error("unknown section in residual file");
                comp_e0 = r.get<float>(); comp_e1 = r.get<float>(); comp_db = r.get<float>();
            }
        }
    }
};

// Ambient branch: frame-rate MLP -> per band and channel amplitude of filtered Gaussian noise (resid2.AmbientBranch)
// Fast unit-variance noise for the band filters: 8 interleaved xorshift32 streams, each sample the sum of four
// uniforms (Irwin-Hall, excess kurtosis -0.3, scaled to variance 1). After the band filters the output is close to
// Gaussian like the training's (numpy normal) noise: excess kurtosis about -0.05 in the widest (top) bands.
struct FastNoise {
    uint32_t st[8];
    explicit FastNoise(uint64_t seed) {
        for (int j = 0; j < 8; ++j) {
            uint64_t z = seed + 0x9E3779B97F4A7C15ull * (j + 1);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            st[j] = static_cast<uint32_t>(z ^ (z >> 31)) | 1u;
        }
    }
    void fill(float* out, int n) {                        // n: multiple of 8
        const float k = 1.7320508f / 16777216.0f;           // sum of 4 uniforms in [0, 2^24): variance 4/12 * 2^48 -> 1
        for (int i = 0; i < n; i += 8)
            for (int j = 0; j < 8; ++j) {
                uint32_t x = st[j];
                float acc = 0.0f;
                for (int u = 0; u < 4; ++u) {
                    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
                    acc += static_cast<float>(x >> 8);
                }
                st[j] = x;
                out[i + j] = (acc - 33554432.0f) * k;        // minus the mean 2 * 2^24
            }
    }
};

// The hall tail of the noise (thud, action noise): per bank bin and channel X(t) = a X(t-1) + g P(t) on the
// noise power P (the tone network's mech frames), tail(t) = a X(t-1); summed per room band and played as
// independent band noise (the room branch's filters) at amplitude sqrt(c_band * e^-16 * band power) x Reverb.
struct TailNoise {
    int nc = 2, nb = 0, NB = 0;
    FastNoise rng;
    std::vector<float> X, S, A, A_prev, z, wn;
    bool first = true;
    static constexpr int HOP = 96;
    TailNoise(const KeyOsc& m, const ResVoc& rv, uint64_t seed) : rng(seed * 104729 + 7) {
        if (!m.has_noise_tail || !rv.two) return;
        nc = m.nc; nb = m.nb; NB = rv.NB;
        X.assign(static_cast<size_t>(nc) * nb, 0.0f); S.assign(static_cast<size_t>(nc) * NB, 0.0f);
        A.assign(static_cast<size_t>(nc) * NB, 0.0f); A_prev = A;
        z.assign(static_cast<size_t>(nc) * NB * 4, 0.0f); wn.assign(static_cast<size_t>(nc) * NB * HOP, 0.0f);
    }
    void reset() { std::fill(X.begin(), X.end(), 0.0f); std::fill(z.begin(), z.end(), 0.0f); std::fill(A.begin(), A.end(), 0.0f); first = true; }
    // mech_x: [nc][nb] normalized log noise frames; out [2][HOP] is ADDED to
    void frame(const KeyOsc& m, const ResVoc& rv, const float* mech_x, float gain, float* out) {
        if (NB == 0) return;
        std::fill(S.begin(), S.end(), 0.0f);
        for (int c = 0; c < nc; ++c)
            for (int b = 0; b < nb; ++b) {
                const size_t i = static_cast<size_t>(c) * nb + b;
                const float ax = m.rb_a[i] * X[i];
                S[static_cast<size_t>(c) * NB + m.band_of_bin[b]] += ax;
                X[i] = ax + m.rb_g[i] * std::exp(3.0f * std::min(mech_x[i], 8.0f));
            }
        A_prev = A;
        for (int c = 0; c < nc; ++c)
            for (int k = 0; k < NB; ++k)
                A[c * NB + k] = gain * std::sqrt(m.c_band[k] * 1.1253517e-07f * S[c * NB + k]);
        if (first) { A_prev = A; first = false; }
        rng.fill(wn.data(), static_cast<int>(wn.size()));
        for (int c = 0; c < std::min(nc, 2); ++c) {
            float* y = out + c * HOP;
            for (int k = 0; k < NB; ++k) {
                const float a0 = A_prev[c * NB + k], da = (A[c * NB + k] - a0) / HOP;
                if (a0 == 0.0f && da == 0.0f) continue;
                const float* q = rv.sos.p + k * 12;
                float* zz = &z[(static_cast<size_t>(c) * NB + k) * 4];
                const float* wb = wn.data() + (static_cast<size_t>(c) * NB + k) * HOP;
                for (int t = 0; t < HOP; ++t) {
                    float v = wb[t];
                    for (int sct = 0; sct < 2; ++sct) {
                        const float* kk = q + 6 * sct;
                        float yv = kk[0] * v + zz[2 * sct];
                        zz[2 * sct] = kk[1] * v - kk[4] * yv + zz[2 * sct + 1];
                        zz[2 * sct + 1] = kk[2] * v - kk[5] * yv;
                        v = yv;
                    }
                    y[t] += (a0 + da * (t + 1)) * v;
                }
            }
        }
    }
};

struct AmbStream {
    const ResVoc& m;
    std::vector<float> s, A, A_prev, z;          // smoothed loudness; amplitudes; filter states [2][NB][2][2]
    std::vector<float> wn;                       // white noise [2][NB][HOP] (sized once)
    bool shared_noise = false;                   // legacy: all bands of a channel filter the same noise
    Buf x, h1, h2, o;
    FastNoise rng;
    bool first = true;
    static constexpr int HOP = 96;
    AmbStream(const ResVoc& m_, uint64_t seed) : m(m_), rng(seed * 7919 + 13) {
        if (!m.two) return;
        s.assign(2 * (m.n_oct + 1), 0.0f); A.assign(2 * m.NB, 0.0f); A_prev.assign(2 * m.NB, 0.0f);
        z.assign(2 * m.NB * 4, 0.0f); wn.assign(static_cast<size_t>(2) * m.NB * HOP, 0.0f);
        x = Buf(m.amb_in + 8); h1 = Buf(m.amb_C); h2 = Buf(m.amb_C); o = Buf(2 * m.NB);
    }
    void reset() { std::fill(s.begin(), s.end(), 0.0f); std::fill(z.begin(), z.end(), 0.0f); first = true; }
    static inline float silu(float v) { return v / (1.0f + std::exp(-v)); }
    // floor_x, xo: [2][nb] normalized log frames -> audio [2][HOP] (overwritten)
    void frame(const float* floor_x, const float* xo, int nb, float* audio) {
        const int NO = m.n_oct + 1, NB = m.NB;
        for (int c = 0; c < 2; ++c) {                              // loudness per octave (+ total), smoothed as power
            const float* p = xo + static_cast<size_t>(c) * nb;
            for (int j = 0; j <= m.n_oct; ++j) {
                const int b0 = j < m.n_oct ? 24 * j : 0, b1 = j < m.n_oct ? 24 * j + 24 : nb;
                float mx = -1e30f;
                for (int b = b0; b < b1; ++b) mx = std::max(mx, 3.0f * p[b]);
                double sum = 0.0;
                for (int b = b0; b < b1; ++b) sum += std::exp(3.0f * p[b] - mx);
                const float pw = std::exp(mx) * static_cast<float>(sum);          // power (e^{3 L})
                float& sv = s[c * NO + j];
                sv = m.amb_smooth * sv + (1.0f - m.amb_smooth) * pw;
            }
        }
        std::memcpy(x.p, floor_x, 4 * 2 * nb);
        for (int i = 0; i < 2 * NO; ++i) x[2 * nb + i] = std::log(s[i] + 1e-30f) / 3.0f;
        m.amb_inp.apply(x.p, h1.p);
        for (int i = 0; i < m.amb_C; ++i) h1[i] = silu(h1[i]);
        m.amb_m1.apply(h1.p, h2.p);
        for (int i = 0; i < m.amb_C; ++i) h2[i] = silu(h2[i]);
        m.amb_m2.apply(h2.p, o.p);
        for (int i = 0; i < 2 * NB; ++i) { A_prev[i] = A[i]; A[i] = std::exp(o[i]); }
        if (first) { A_prev = A; first = false; }
        wn.resize(static_cast<size_t>(2) * NB * HOP);           // independent noise per band (powers add)
        rng.fill(wn.data(), static_cast<int>(wn.size()));
        if (shared_noise)                                        // legacy (models trained before 2026-12-06): one noise per channel
            for (int c = 0; c < 2; ++c)
                for (int bnd = 1; bnd < NB; ++bnd)
                    std::memcpy(wn.data() + (static_cast<size_t>(c) * NB + bnd) * HOP, wn.data() + static_cast<size_t>(c) * NB * HOP, 4 * HOP);
        for (int c = 0; c < 2; ++c) {
            float* y = audio + c * HOP;
            for (int t = 0; t < HOP; ++t) y[t] = 0.0f;
            for (int bnd = 0; bnd < NB; ++bnd) {
                const float* q = m.sos.p + bnd * 12;
                float* zz = &z[(static_cast<size_t>(c) * NB + bnd) * 4];
                const float a0 = A_prev[c * NB + bnd], da = (A[c * NB + bnd] - a0) / HOP;
                const float* wb = wn.data() + (static_cast<size_t>(c) * NB + bnd) * HOP;
                for (int t = 0; t < HOP; ++t) {
                    float v = wb[t];
                    for (int sct = 0; sct < 2; ++sct) {                       // transposed direct form II
                        const float* k = q + 6 * sct;
                        float yv = k[0] * v + zz[2 * sct];
                        zz[2 * sct] = k[1] * v - k[4] * yv + zz[2 * sct + 1];
                        zz[2 * sct + 1] = k[2] * v - k[5] * yv;
                        v = yv;
                    }
                    y[t] += (a0 + da * (t + 1)) * v;
                }
            }
        }
    }
};

struct ResStream {
    const ResVoc& m;
    std::vector<BlockState> fst, sst;
    Scratch sf, ss;
    Buf xf, xn, cur, prev, xs, xsn, noise, yo;
    std::vector<std::vector<float>> hist;        // per channel and band: zero-stuffed history (L-1 + 3*sub)
    Rng rng;
    double tr[3] = {};                         // seconds: frame-rate part, sample-rate blocks, output + PQMF
    ResStream(const ResVoc& m_, uint64_t seed)
        : m(m_), sf(1, m_.Cf, m_.Nf, m_.Hf), ss(m_.sub, m_.Cs, m_.Ns, m_.Hs), xf(m_.Cf), xn(m_.Cf), cur(m_.Cs), prev(m_.Cs),
          xs(static_cast<size_t>(m_.sub) * m_.Cs), xsn(static_cast<size_t>(m_.sub) * m_.Cs),
          noise(static_cast<size_t>(m_.sub) * m_.n_noise), yo(static_cast<size_t>(m_.sub) * m_.out_pad), rng(seed) {
        for (int i = 0; i < m.nf; ++i) fst.emplace_back(m.Nf);
        for (int i = 0; i < m.ns; ++i) sst.emplace_back(m.Ns);
        hist.assign(m.nc * m.M, std::vector<float>(m.L - 1 + m.M * m.sub, 0.0f));
    }
    void reset() {
        for (auto& b : fst) { std::memset(b.hr.p, 0, 4 * b.hr.n); std::memset(b.hi.p, 0, 4 * b.hi.n); }
        for (auto& b : sst) { std::memset(b.hr.p, 0, 4 * b.hr.n); std::memset(b.hi.p, 0, 4 * b.hi.n); }
        std::memset(prev.p, 0, 4 * prev.n);
        for (auto& h : hist) std::fill(h.begin(), h.end(), 0.0f);
    }
    // cond [n_cond] -> audio [nc][M*sub] (channel-major); g0 -> g1: gate ramp (mechanical branch)
    void frame(const float* cond, const float* noise_given, float* audio, float g0 = 1.0f, float g1 = 1.0f) {
        const int Cs = m.Cs, S = m.sub, M = m.M, L = m.L;
        double r0 = KeyOscStream::now();
        m.frame_stem.apply(cond, xf.p);
        for (int i = 0; i < m.nf; ++i) run_block(m.fb[i], xf.p, 1, fst[i].hr.p, fst[i].hi.p, sf);
        rmsnorm(xf.p, m.frame_norm.p, xn.p, m.Cf);
        m.up.apply(xn.p, cur.p);
        for (int j = 0; j < S; ++j) {
            __m256 ramp = _mm256_set1_ps(static_cast<float>(j + 1) / S);
            for (int i = 0; i < Cs; i += 8) {
                __m256 p = _mm256_load_ps(prev.p + i), c = _mm256_load_ps(cur.p + i);
                _mm256_storeu_ps(xs.p + j * Cs + i, _mm256_add_ps(p, _mm256_mul_ps(ramp, _mm256_sub_ps(c, p))));
            }
        }
        std::memcpy(prev.p, cur.p, 4 * Cs);
        const float* nz = noise_given;
        if (!nz) { rng.gaussians(noise.p, S * m.n_noise); nz = noise.p; }
        m.noise_in.apply_rows(nz, m.n_noise, S, xs.p, Cs, true);
        double r1 = KeyOscStream::now();
        for (int i = 0; i < m.ns; ++i) {
            if (g_int16) run_block_q(m.sb[i], m.qsb[i], xs.p, S, sst[i].hr.p, sst[i].hi.p, ss);
            else run_block(m.sb[i], xs.p, S, sst[i].hr.p, sst[i].hi.p, ss);
        }
        double r2 = KeyOscStream::now();
        for (int j = 0; j < S; ++j) rmsnorm(xs.p + j * Cs, m.out_norm.p, xsn.p + j * Cs, Cs);
        m.out.apply_rows(xsn.p, Cs, S, yo.p, m.out_pad, false);
        if (g0 != 1.0f || g1 != 1.0f)
            for (int j = 0; j < S; ++j) {
                const float gj = g0 + (g1 - g0) * (j + 1) / S;
                for (int i = 0; i < m.out_pad; ++i) yo[static_cast<size_t>(j) * m.out_pad + i] *= gj;
            }
        // PQMF: y[n] = sum_b sum_l syn[b][l] up_b[n + l - (L-1)], up_b zero-stuffed by M
        const int n_out = M * S, keep = L - 1;
        for (int c = 0; c < m.nc; ++c) {
            float* y = audio + static_cast<size_t>(c) * n_out;
            for (int n = 0; n < n_out; ++n) y[n] = 0.0f;
            for (int b = 0; b < M; ++b) {
                std::vector<float>& h = hist[c * M + b];
                for (int j = 0; j < S; ++j) {
                    h[keep + M * j] = yo[static_cast<size_t>(j) * m.out_pad + c * M + b];
                    for (int z = 1; z < M; ++z) h[keep + M * j + z] = 0.0f;
                }
                const float* sy = m.syn.p + static_cast<size_t>(b) * L;
                for (int n = 0; n < n_out; ++n) {               // nonzero slots: index = keep (mod M)
                    float v = 0.0f;
                    for (int l = ((keep - n) % M + M) % M; l < L; l += M) v += sy[l] * h[n + l];
                    y[n] += v;
                }
                std::memmove(h.data(), h.data() + n_out, 4 * keep);
            }
        }
        double r3 = KeyOscStream::now();
        tr[0] += r1 - r0; tr[1] += r2 - r1; tr[2] += r3 - r2;
    }
};

// ---------------------------------------------------------------------------
// Oscillator bank: one phasor per partial, amplitude ramped over each frame from the
// previous frame's value; exact phase (double) re-seeded at every frame start.
// ---------------------------------------------------------------------------

struct OscBank {
    int P, nc, hop;
    float sr;
    std::vector<int> idx;                  // all partials (k * P + h); those at or above Nyquist are skipped (ok = 0)
    std::vector<char> ok;
    std::vector<double> omega, pr, pi, wr96, wi96;     // exact phasor at frame start (double), rotation per frame
    std::vector<float> wr1, wi1;                       // rotation per sample
    std::vector<float> cd, sd, a_prev;     // stereo phase cos/sin; previous amplitudes [nc][n]
    std::vector<float> walk_e;             // wet: this frame's phase step per partial
    Buf zr, zi, wr, wi, aL, dL, aR, dR, aI, dI, accL, accR;
    long frames = 0;
    // wet = true: the hall tail's oscillators. Same frequencies, but a random left/right phase per partial,
    // a random start phase, and a slow random walk of the phase (std WANDER radians per frame, spread evenly
    // over the frame), so the tail is diffuse and adds in power to the dry partial (room_render.py).
    bool wet = false;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    float WANDER = 0.05f;                  // phase walk per frame (radians, std); 0.05 measured best (design/research_plan.md)
    float uni() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return static_cast<float>(rng >> 40) * (1.0f / 16777216.0f); }
    float gauss() { return (uni() + uni() + uni() + uni() - 2.0f) * 1.7320508f; }      // approx. N(0, 1)
    OscBank(const KeyOsc& m, int hop_, bool wet_ = false) : P(m.P), nc(m.nc), hop(hop_), sr(m.sr), wet(wet_) {
        const size_t n = static_cast<size_t>(88) * P;
        for (size_t kh = 0; kh < n; ++kh) idx.push_back(static_cast<int>(kh));
        ok.assign(n, 0); omega.assign(n, 0.0); wr96.assign(n, 1.0); wi96.assign(n, 0.0); walk_e.assign(n, 0.0f);
        wr1.assign(n, 1.0f); wi1.assign(n, 0.0f); cd.assign(n, 1.0f); sd.assign(n, 0.0f);
        pr.assign(n, 1.0); pi.assign(n, 0.0);
        a_prev.assign(static_cast<size_t>(nc) * n, 0.0f);
        zr = Buf(n + 8); zi = Buf(n + 8); wr = Buf(n + 8); wi = Buf(n + 8); aL = Buf(n + 8); dL = Buf(n + 8);
        aR = Buf(n + 8); dR = Buf(n + 8); aI = Buf(n + 8); dI = Buf(n + 8);
        accL = Buf(static_cast<size_t>(hop) * 8); accR = Buf(static_cast<size_t>(hop) * 8);
        set_year(m);
    }
    // frequencies and stereo phases of the model's current year (no allocation)
    void set_year(const KeyOsc& m) {
        for (size_t j = 0; j < idx.size(); ++j) {
            const int kh = idx[j];
            ok[j] = m.freq[kh] < sr / 2;
            omega[j] = tau * m.freq[kh] / sr;
            wr96[j] = std::cos(hop * omega[j]); wi96[j] = std::sin(hop * omega[j]);
            wr1[j] = static_cast<float>(std::cos(omega[j])); wi1[j] = static_cast<float>(std::sin(omega[j]));
            const float ph = wet ? tau * static_cast<float>(((kh * 2654435761u) >> 8) & 0xFFFF) / 65536.0f : m.dph[kh];
            cd[j] = std::cos(ph); sd[j] = std::sin(ph);
        }
    }
    void reset() {
        std::fill(pr.begin(), pr.end(), 1.0); std::fill(pi.begin(), pi.end(), 0.0);
        if (wet)
            for (size_t j = 0; j < idx.size(); ++j) { const double ph = tau * uni(); pr[j] = std::cos(ph); pi[j] = std::sin(ph); }
        std::fill(a_prev.begin(), a_prev.end(), 0.0f);
    }
    // set the 'previous' amplitudes without producing sound (for the check)
    void prime(const float* qc) {
        for (size_t j = 0; j < idx.size(); ++j)
            for (int c = 0; c < nc; ++c)
                a_prev[c * idx.size() + j] = 2.0f * std::sqrt(qc[static_cast<size_t>(c) * 88 * P + idx[j]] * 1.1253517e-07f);
    }
    int active = 0;
    // qc [nc][88][P] -> out [nc][hop] (overwritten)
    void frame(const float* qc, float* out) {
        const size_t n = idx.size();
        int K = 0;
        const float inv = 1.0f / hop;
        for (size_t j = 0; j < n; ++j) {
            float A0 = 2.0f * std::sqrt(qc[idx[j]] * 1.1253517e-07f);                 // e^-16
            float A1 = 2.0f * std::sqrt(qc[static_cast<size_t>(88) * P + idx[j]] * 1.1253517e-07f);
            float p0 = a_prev[j], p1 = a_prev[n + j];
            a_prev[j] = A0; a_prev[n + j] = A1;
            if (ok[j] && std::max(std::max(A0, A1), std::max(p0, p1)) > 1e-7f) {
                zr[K] = static_cast<float>(pr[j]); zi[K] = static_cast<float>(pi[j]);
                wr[K] = wr1[j]; wi[K] = wi1[j];
                if (wet) {                                                     // this frame's phase step, spread per sample
                    const float e = WANDER * gauss() * inv;
                    const float c = 1.0f - 0.5f * e * e;
                    wr[K] = wr1[j] * c - wi1[j] * e; wi[K] = wr1[j] * e + wi1[j] * c;
                    walk_e[j] = e * hop;
                }
                // right channel: A1 Re(z e^{i dph}) = (A1 cd) zr - (A1 sd) zi
                aL[K] = p0; dL[K] = (A0 - p0) * inv;
                aR[K] = p1 * cd[j]; dR[K] = (A1 * cd[j] - p1 * cd[j]) * inv;
                aI[K] = -p1 * sd[j]; dI[K] = (-A1 * sd[j] + p1 * sd[j]) * inv;
                ++K;
            }
            double nr = pr[j] * wr96[j] - pi[j] * wi96[j], ni = pr[j] * wi96[j] + pi[j] * wr96[j];
            if (wet && walk_e[j] != 0.0f) {                                    // the same phase step on the exact phasor
                const double e = walk_e[j], c = std::cos(e), s1 = std::sin(e);
                const double tr = nr * c - ni * s1; ni = nr * s1 + ni * c; nr = tr;
                walk_e[j] = 0.0f;
            }
            double g = 1.5 - 0.5 * (nr * nr + ni * ni);                       // keep |z| = 1
            pr[j] = nr * g; pi[j] = ni * g;
        }
        active = K;
        for (int k = K; k < (K + 7) / 8 * 8; ++k) { aL[k] = dL[k] = aR[k] = dR[k] = aI[k] = dI[k] = 0; zr[k] = zi[k] = 0; wr[k] = 1; wi[k] = 0; }
        std::memset(accL.p, 0, 4 * hop * 8); std::memset(accR.p, 0, 4 * hop * 8);
        for (int k = 0; k < K; k += 8) {
            __m256 r = _mm256_loadu_ps(zr.p + k), i = _mm256_loadu_ps(zi.p + k);
            const __m256 c = _mm256_loadu_ps(wr.p + k), s = _mm256_loadu_ps(wi.p + k);
            __m256 al = _mm256_loadu_ps(aL.p + k), ar = _mm256_loadu_ps(aR.p + k), ai = _mm256_loadu_ps(aI.p + k);
            const __m256 dl = _mm256_loadu_ps(dL.p + k), dr = _mm256_loadu_ps(dR.p + k), di = _mm256_loadu_ps(dI.p + k);
            for (int t = 0; t < hop; ++t) {
                al = _mm256_add_ps(al, dl); ar = _mm256_add_ps(ar, dr); ai = _mm256_add_ps(ai, di);   // ramp: step t+1
                _mm256_store_ps(accL.p + 8 * t, _mm256_fmadd_ps(al, r, _mm256_load_ps(accL.p + 8 * t)));
                _mm256_store_ps(accR.p + 8 * t, _mm256_fmadd_ps(ai, i, _mm256_fmadd_ps(ar, r, _mm256_load_ps(accR.p + 8 * t))));
                __m256 nr = _mm256_fmsub_ps(r, c, _mm256_mul_ps(i, s));
                i = _mm256_fmadd_ps(r, s, _mm256_mul_ps(i, c));
                r = nr;
            }
        }
        for (int t = 0; t < hop; ++t) { out[t] = hsum8(_mm256_load_ps(accL.p + 8 * t)); out[hop + t] = hsum8(_mm256_load_ps(accR.p + 8 * t)); }
        ++frames;
    }
};


// ---------------------------------------------------------------------------
// Engine: events in, 96 stereo samples at 48 kHz per call. Real-time safe after construction
// (no allocation, no locks) except the constructor itself.
// ---------------------------------------------------------------------------

struct Engine {
    static constexpr int HOP = 96, SR = 48000, QCAP = 8192;
    KeyOsc ko;
    ResVoc rv;
    KeyOscStream ks;
    ResStream rs;
    AmbStream as;
    OscBank ob, wb;                     // dry partials; hall tail (wet) partials, if the model has a ROOM section
    TailNoise tn;                       // hall tail of the noise (ROMB section)
    MidiState midi;
    Buf wx, wq, wosc;                   // tail state X and tail power per partial [nc][88 * P]; wet audio
    float reverb = 1.0f;                // "Reverb" (0..1.5): amplitude of the hall tail
    bool noise_tail = true;             // testing: the hall tail of the noise on/off
    Buf f, res, osc;
    std::vector<Event> q;               // ring buffer of pending events (times in engine seconds)
    size_t qh = 0, qt = 0;
    std::vector<float> dL, dR;          // oscillator delay line (the causal PQMF's delay), ring of D + HOP
    int D = 0, dpos = 0;
    long frame = 0;
    Buf amb; std::vector<float> ambd;    // ambient audio, delayed like the oscillators (it has no PQMF delay)
    float gate = 0.0f;
    float g_osc = 1.0f, g_res = 1.0f;   // part gains (testing: oscillators only / residual only)
    float g_mech = 1.0f;                // testing: gain of the hammer-and-key branch alone
    // "Room & noise" (0..1): level of the residual (hiss, room, noise floor) EXCEPT right after a note-on or a
    // pedal change, where it stays at full level for HOLD frames and fades over ~40 ms (hammer, key, pedal noise)
    float room = 1.0f;
    int room_mode = 1;                  // 1: scale the residual's steady noise floor (default); 0: gate between attacks
    static constexpr int HOLD = 30;     // 60 ms (attack noise lasts ~80 ms: thud strongest at 10-30 ms, still clear at 30-80 ms)
    float env = 0.0f; int hold = 0;

    Engine(const void* ko_data, size_t ko_n, const void* res_data, size_t res_n, uint64_t seed = 0)
        : ko(ko_data, ko_n), rv(res_data, res_n), ks(ko), rs(rv, seed), as(rv, seed), ob(ko, HOP), wb(ko, HOP, true), tn(ko, rv, seed), f(MidiState::N_FEATURES + 8),
          res(2 * HOP), osc(2 * HOP), q(QCAP) { init(); }
    Engine(const std::string& ko_path, const std::string& res_path, uint64_t seed = 0)
        : ko(ko_path), rv(res_path), ks(ko), rs(rv, seed), as(rv, seed), ob(ko, HOP), wb(ko, HOP, true), tn(ko, rv, seed), f(MidiState::N_FEATURES + 8),
          res(2 * HOP), osc(2 * HOP), q(QCAP) { init(); }
    void init() {
        D = (rv.L - 1) / 2;
        dL.assign(D + HOP, 0.0f); dR.assign(D + HOP, 0.0f);
        amb = Buf(2 * HOP); ambd.assign(2 * (D + HOP), 0.0f);
        if (rv.two) ks.want_xo = true;                      // the ambient branch reads the whole predicted frame
        const size_t n = static_cast<size_t>(ko.nc) * 88 * ko.P;
        wx = Buf(n); wq = Buf(n); wosc = Buf(2 * HOP);
        wb.reset();
    }
    bool has_reverb() const { return ko.has_room; }

    int n_years() const { return ko.n_years; }
    int year_label(int i) const { return ko.years[i]; }
    void set_year(int y) { ko.set_year(y); ob.set_year(ko); wb.set_year(ko); }
    int latency() const { return D; }                     // samples at 48 kHz
    double time() const { return frame * (HOP / static_cast<double>(SR)); }

    // t: seconds on the engine's clock (time() is the start of the next frame to render)
    bool push(const Event& e) {
        size_t n = (qt + 1) % QCAP;
        if (n == qh) return false;                        // full: drop
        q[qt] = e; qt = n; return true;
    }
    void note_on(double t, int key, float vel) { push({t, EVT_ON, key, vel}); }
    void note_off(double t, int key) { push({t, EVT_OFF, key, 0.0f}); }
    void pedal(double t, int idx, float v) { push({t, EVT_PEDAL, idx, v}); }
    void all_notes_off(double t) { for (int k = 0; k < 88; ++k) note_off(t, k); for (int p = 0; p < 3; ++p) pedal(t, p, 0.0f); }

    void reset() {
        ks.reset(); rs.reset(); as.reset(); ob.reset(); wb.reset(); tn.reset(); midi = MidiState(); gate = 0.0f;
        std::fill(wx.p, wx.p + wx.n, 0.0f);
        std::fill(ambd.begin(), ambd.end(), 0.0f);
        std::fill(dL.begin(), dL.end(), 0.0f); std::fill(dR.begin(), dR.end(), 0.0f);
        qh = qt = 0; frame = 0; dpos = 0; env = 0.0f; hold = 0;
    }

    double t_ko = 0, t_res = 0, t_osc = 0, ks_keys = 0;
    bool timing = false;
    // render the next 96 samples into L and R
    void render(float* L, float* R) {
        const double t = (frame + 1) * (HOP / static_cast<double>(SR));     // MIDI state at the frame's end
        while (qh != qt && static_cast<float>(q[qh].t) <= static_cast<float>(t)) {
            const Event& e = q[qh];
            if ((e.kind == EVT_ON && e.value > 0.0f) ||
                (e.kind == EVT_PEDAL && e.idx >= 0 && e.idx < 3 && std::fabs(e.value - midi.ped[e.idx]) > 0.2f) ||
                e.kind == EVT_OFF) hold = HOLD;                        // key releases: the damper noise
            midi.apply(e); qh = (qh + 1) % QCAP;
        }
        const float env_prev = env;
        if (hold > 0) { env = 1.0f; --hold; } else env *= 0.9672161f;          // e^{-2 ms / 60 ms}
        std::chrono::steady_clock::time_point a, b, c, d;
        if (timing) a = std::chrono::steady_clock::now();
        midi.features(t, f.p);
        ks.floor_scale = (room_mode == 1 && !rv.two) ? room : 1.0f;
        ks.frame(f.p);
        ks_keys += ks.n_active;
        if (timing) b = std::chrono::steady_clock::now();
        if (rv.two) {
            float mx = -1e30f;
            const int n2 = ko.nc * ko.nb;
            for (int i = 0; i < n2; ++i) mx = std::max(mx, 3.0f * ks.mech_x[i]);
            double sum = 0.0;
            for (int i = 0; i < n2; ++i) sum += std::exp(3.0f * ks.mech_x[i] - mx);
            const float en = (mx + static_cast<float>(std::log(sum))) / 3.0f;
            float g = 1.0f / (1.0f + std::exp(-rv.gate_a * (en - rv.gate_b)));
            if (rv.comp_db != 0.0f) {                         // louder input: hammer-and-key branch turned down
                const float u = std::min(1.0f, std::max(0.0f, (en - rv.comp_e0) / (rv.comp_e1 - rv.comp_e0)));
                g *= std::pow(10.0f, -rv.comp_db * u / 20.0f);
            }
            rs.frame(ks.mech_x.p, nullptr, res.p, gate, g);
            gate = g;
            as.frame(ks.floor_x.p, ks.xo.p, ko.nb, amb.p);
        } else {
            rs.frame(ks.resid_x.p, nullptr, res.p);
        }
        if (timing) c = std::chrono::steady_clock::now();
        ob.frame(ks.qc.p, osc.p);
        if (ko.has_room) {                                    // hall tail: X(t) = a X(t-1) + g q(t), tail(t) = a X(t-1)
            const float r2 = reverb * reverb;
            const size_t n = wx.n;
            for (size_t i = 0; i < n; ++i) {
                const float ax = ko.room_a[i] * wx[i];
                wq[i] = r2 * ax;
                wx[i] = ax + ko.room_g[i] * ks.qc[i];
            }
            wb.frame(wq.p, wosc.p);
            for (int i = 0; i < 2 * HOP; ++i) osc[i] += wosc[i];
            if (noise_tail) tn.frame(ko, rv, ks.mech_x.p, reverb, osc.p);
        }
        if (timing) {
            d = std::chrono::steady_clock::now();
            t_ko += std::chrono::duration<double>(b - a).count();
            t_res += std::chrono::duration<double>(c - b).count();
            t_osc += std::chrono::duration<double>(d - c).count();
        }
        const int n = D + HOP;
        // "Room & noise" below 100%: the hammer-and-key branch (two-branch models) is gated by the MIDI envelope too,
        // so everything steady is scaled whichever branch makes it, while key strikes, releases and pedal changes keep
        // their noise (HOLD frames at full level, then a ~40 ms fade)
        if (room < 1.0f && (room_mode == 0 || rv.two))
            for (int i = 0; i < HOP; ++i) {
                const float en = env_prev + (env - env_prev) * (i + 1) / HOP;
                const float gr = room + (1.0f - room) * en;
                res[i] *= gr; res[HOP + i] *= gr;
            }
        const float ga = rv.two ? room : 0.0f;               // ambient (scaled by "Room & noise"), part of the residual
        for (int i = 0; i < HOP; ++i) {                       // oscillators and ambient delayed by D samples (no PQMF delay)
            const int w = (dpos + D + i) % n, r = (dpos + i) % n;
            dL[w] = osc[i]; dR[w] = osc[HOP + i];
            ambd[w] = ga * amb[i]; ambd[n + w] = ga * amb[HOP + i];
            L[i] = g_res * (g_mech * res[i] + ambd[r]) + g_osc * dL[r];
            R[i] = g_res * (g_mech * res[HOP + i] + ambd[n + r]) + g_osc * dR[r];
        }
        dpos = (dpos + HOP) % n;
        ++frame;
    }
};
