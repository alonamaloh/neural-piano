// int16 matrix products for the C++ engines (used for products over many rows: the
// residual vocoder's 32 sub-steps per frame, KeyNetOsc's active keys).
//
// Weights: int16 per output row, scale max|w| / Q. Activations: int16 per input row
// (time step or key), scale max|x| / Q. Q = floor(sqrt((2^31 - 1) / in)), so even
// if every product were at its maximum the int32 sum could not overflow (Q = 2896 for
// in = 256, 4096 for in = 128: 11.5-12 bits).
//
// Three kernels, chosen once at start-up (override: env OSC48_ISA=avx2|avxvnni|avx512vnni):
//   avx2        vpmaddwd + vpaddd       every x86 CPU with AVX2 (Intel Haswell 2013+, all AMD Zen)
//   avxvnni     vpdpwssd (VEX)          Intel Alder Lake (12th gen) and newer, AMD Zen 5
//   avx512vnni  vpdpwssd (EVEX, 256 b)  Intel Ice/Tiger/Rocket Lake, AMD Zen 4
#pragma once
#include <cstdlib>

#include "nn.h"
#if PIANO_X86
#include <cpuid.h>
#endif

enum class ISA { AVX2, AVXVNNI, AVX512VNNI };

static ISA detect_isa() {
#if !PIANO_X86
    return ISA::AVX2;              // other CPUs: the AVX2 kernel, translated by SIMDe
#else
    if (const char* e = std::getenv("OSC48_ISA")) {
        std::string s(e);
        if (s == "avx2") return ISA::AVX2;
        if (s == "avxvnni") return ISA::AVXVNNI;
        if (s == "avx512vnni") return ISA::AVX512VNNI;
    }
    unsigned a, b, c, d;
    if (__get_cpuid_count(7, 1, &a, &b, &c, &d) && (a & (1u << 4))) return ISA::AVXVNNI;     // AVX-VNNI
    if (__get_cpuid_count(7, 0, &a, &b, &c, &d)) {
        bool vnni512 = c & (1u << 11), vl = b & (1u << 31), f = b & (1u << 16);
        unsigned xa, xd;                                                                  // OS saves ZMM state?
        __asm__("xgetbv" : "=a"(xa), "=d"(xd) : "c"(0));
        if (vnni512 && vl && f && (xa & 0xE6) == 0xE6) return ISA::AVX512VNNI;
    }
    return ISA::AVX2;
#endif
}
static const char* isa_name(ISA i) { return i == ISA::AVX2 ? "avx2" : i == ISA::AVXVNNI ? "avxvnni" : "avx512vnni"; }
static ISA g_isa = detect_isa();

#define QTILE_BODY(DOT)                                                                            \
    __m256i a0[R], a1[R];                                                                          \
    for (int r = 0; r < R; ++r) { a0[r] = _mm256_setzero_si256(); a1[r] = _mm256_setzero_si256(); } \
    for (int p = 0; p < np; ++p) {                                                                 \
        __m256i w0v = _mm256_load_si256(reinterpret_cast<const __m256i*>(w0 + 16 * p));            \
        __m256i w1v = _mm256_load_si256(reinterpret_cast<const __m256i*>(w1 + 16 * p));            \
        for (int r = 0; r < R; ++r) {                                                              \
            __m256i xb = _mm256_set1_epi32(xp[r * ldp + p]);                                       \
            a0[r] = DOT(a0[r], w0v, xb);                                                           \
            a1[r] = DOT(a1[r], w1v, xb);                                                           \
        }                                                                                          \
    }                                                                                              \
    for (int r = 0; r < R; ++r) { o0[r] = a0[r]; o1[r] = a1[r]; }

#define DOT_AVX2(a, w, x) _mm256_add_epi32(a, _mm256_madd_epi16(w, x))
#define DOT_VNNI(a, w, x) _mm256_dpwssd_avx_epi32(a, w, x)
#define DOT_V512(a, w, x) _mm256_dpwssd_epi32(a, w, x)

#if PIANO_X86
#define TARGET_AVX2 __attribute__((target("avx2,fma")))
#else
#define TARGET_AVX2
#endif
template <int R> TARGET_AVX2
static void qtile_avx2(const int16_t* w0, const int16_t* w1, const int32_t* xp, int ldp, int np, __m256i* o0, __m256i* o1) { QTILE_BODY(DOT_AVX2) }
#if PIANO_X86
template <int R> __attribute__((target("avx2,fma,avxvnni")))
static void qtile_vnni(const int16_t* w0, const int16_t* w1, const int32_t* xp, int ldp, int np, __m256i* o0, __m256i* o1) { QTILE_BODY(DOT_VNNI) }
template <int R> __attribute__((target("avx2,fma,avx512f,avx512vl,avx512vnni")))
static void qtile_v512(const int16_t* w0, const int16_t* w1, const int32_t* xp, int ldp, int np, __m256i* o0, __m256i* o1) { QTILE_BODY(DOT_V512) }
#endif

template <int R>
static inline void qtile(const int16_t* w0, const int16_t* w1, const int32_t* xp, int ldp, int np, __m256i* o0, __m256i* o1) {
#if PIANO_X86
    if (g_isa == ISA::AVXVNNI) { qtile_vnni<R>(w0, w1, xp, ldp, np, o0, o1); return; }
    if (g_isa == ISA::AVX512VNNI) { qtile_v512<R>(w0, w1, xp, ldp, np, o0, o1); return; }
#endif
    qtile_avx2<R>(w0, w1, xp, ldp, np, o0, o1);
}

struct QLinear {
    int out = 0, in = 0, in2 = 0, Q = 0, max_rows = 0;
    AlignedVec<int16_t> w;          // [out/8][in2/2][8 outputs x 2 inputs]
    Buf scale, b;
    mutable std::vector<int32_t> xq; // activation scratch, sized once (no allocation while playing)
    mutable std::vector<float> sx;

    void from(const Linear& L, int rows = 96) {
        max_rows = rows;
        out = L.out; in = L.in; in2 = (in + 1) / 2 * 2;
        Q = std::min(32767, static_cast<int>(std::floor(std::sqrt(2147483647.0 / in2))));
        w = AlignedVec<int16_t>(static_cast<size_t>(out) * in2);
        scale = Buf(out); b = Buf(out);
        std::memcpy(b.p, L.b.p, 4 * out);
        xq.assign(static_cast<size_t>(rows) * (in2 / 2), 0);
        sx.assign(rows, 0.0f);
        for (int o = 0; o < out; ++o) {
            float mx = 0.0f;
            for (int j = 0; j < in; ++j) mx = std::max(mx, std::fabs(static_cast<float>(L.w[(static_cast<size_t>(o / 8) * in + j) * 8 + o % 8])));
            float s = mx > 0 ? mx / Q : 1.0f;
            scale[o] = s;
            for (int j = 0; j < in; ++j) {
                float v = static_cast<float>(L.w[(static_cast<size_t>(o / 8) * in + j) * 8 + o % 8]) / s;
                w[((static_cast<size_t>(o / 8) * (in2 / 2) + j / 2) * 8 + o % 8) * 2 + j % 2] = static_cast<int16_t>(std::lrint(v));
            }
        }
    }

    // Y (+)= W X + b for T rows of X (stride ldx); see Linear::apply_rows.
    void apply_rows(const float* X, int ldx, int T, float* Y, int ldy, bool accumulate) const {
        const int np = in2 / 2;
        if (T > max_rows) throw std::runtime_error("QLinear: too many rows");
        const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
        const int in16 = in / 16 * 16;
        for (int t = 0; t < T; ++t) {                    // quantize each row (vectorized)
            const float* x = X + static_cast<size_t>(t) * ldx;
            __m256 mv = _mm256_setzero_ps();
            int j = 0;
            for (; j + 8 <= in; j += 8) mv = _mm256_max_ps(mv, _mm256_and_ps(_mm256_loadu_ps(x + j), absmask));
            alignas(32) float mm[8];
            _mm256_store_ps(mm, mv);
            float mx = 0.0f;
            for (int z = 0; z < 8; ++z) mx = std::max(mx, mm[z]);
            for (; j < in; ++j) mx = std::max(mx, std::fabs(x[j]));
            float s = mx > 0 ? mx / Q : 1.0f, inv = 1.0f / s;
            sx[t] = s;
            int16_t* q = reinterpret_cast<int16_t*>(xq.data() + static_cast<size_t>(t) * np);
            const __m256 iv = _mm256_set1_ps(inv);
            for (j = 0; j < in16; j += 16) {
                __m256i a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + j), iv));
                __m256i b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + j + 8), iv));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + j), _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xD8));
            }
            for (; j < in; ++j) q[j] = static_cast<int16_t>(std::lrint(x[j] * inv));
        }
        for (int ob = 0; ob < out / 8; ob += 2) {
            const int16_t* w0 = w.p + static_cast<size_t>(ob) * np * 16;
            const int16_t* w1 = w0 + static_cast<size_t>(np) * 16;
            const __m256 s0 = _mm256_load_ps(scale.p + 8 * ob), s1 = _mm256_load_ps(scale.p + 8 * ob + 8);
            const __m256 b0 = _mm256_load_ps(b.p + 8 * ob), b1 = _mm256_load_ps(b.p + 8 * ob + 8);
            for (int t = 0; t < T; t += 6) {
                const int R = std::min(6, T - t);
                __m256i o0[6], o1[6];
                const int32_t* xp = xq.data() + static_cast<size_t>(t) * np;
                switch (R) {
                    case 6: qtile<6>(w0, w1, xp, np, np, o0, o1); break;
                    case 5: qtile<5>(w0, w1, xp, np, np, o0, o1); break;
                    case 4: qtile<4>(w0, w1, xp, np, np, o0, o1); break;
                    case 3: qtile<3>(w0, w1, xp, np, np, o0, o1); break;
                    case 2: qtile<2>(w0, w1, xp, np, np, o0, o1); break;
                    default: qtile<1>(w0, w1, xp, np, np, o0, o1); break;
                }
                for (int r = 0; r < R; ++r) {
                    const __m256 xs = _mm256_set1_ps(sx[t + r]);
                    float* y = Y + static_cast<size_t>(t + r) * ldy + 8 * ob;
                    __m256 v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(o0[r]), _mm256_mul_ps(s0, xs), b0);
                    __m256 v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(o1[r]), _mm256_mul_ps(s1, xs), b1);
                    if (accumulate) { v0 = _mm256_add_ps(v0, _mm256_loadu_ps(y)); v1 = _mm256_add_ps(v1, _mm256_loadu_ps(y + 8)); }
                    _mm256_storeu_ps(y, v0); _mm256_storeu_ps(y + 8, v1);
                }
            }
        }
    }
};

// int16 copies of a GBlock's four matrices
struct QBlock {
    QLinear in_proj, out_proj, mlp_in, mlp_out;
    void from(const GBlock& g, int rows) { in_proj.from(g.in_proj, rows); out_proj.from(g.out_proj, rows); mlp_in.from(g.mlp_in, rows); mlp_out.from(g.mlp_out, rows); }
};

// run_block (nn.h) with the T-row products in int16; T == 1 stays float.
static void run_block_q(const GBlock& b, const QBlock& q, float* x, int T, float* hr, float* hi, Scratch& s, bool per_row = false) {
    if (T == 1) { run_block(b, x, T, hr, hi, s, per_row); return; }
    const int C = b.C, N = b.N, H = b.H;
    for (int t = 0; t < T; ++t) rmsnorm(x + t * C, b.norm1.p, s.xn.p + t * C, C);
    q.in_proj.apply_rows(s.xn.p, C, T, s.u.p, 3 * N, false);
    for (int t = 0; t < T; ++t) {
        const float* u = s.u.p + static_cast<size_t>(t) * 3 * N;
        float* hc = s.hcat.p + static_cast<size_t>(t) * 2 * N;
        if (per_row) { hr += (t ? N : 0); hi += (t ? N : 0); }
        std::memcpy(hc, hr, 4 * N);
        std::memcpy(hc + N, hi, 4 * N);
        for (int i = 0; i < N; i += 8) {
            __m256 z = _mm256_load_ps(u + i);
            __m256 g = sigmoid8(z);
            __m256 keep = sigmoid8(_mm256_sub_ps(_mm256_setzero_ps(), z));
            __m256 ar = _mm256_mul_ps(g, _mm256_load_ps(b.cos_t.p + i));
            __m256 ai = _mm256_mul_ps(g, _mm256_load_ps(b.sin_t.p + i));
            __m256 vr = _mm256_mul_ps(keep, _mm256_load_ps(u + N + i));
            __m256 vi = _mm256_mul_ps(keep, _mm256_load_ps(u + 2 * N + i));
            __m256 h_r = _mm256_load_ps(hr + i), h_i = _mm256_load_ps(hi + i);
            _mm256_store_ps(hr + i, _mm256_add_ps(_mm256_fmsub_ps(ar, h_r, _mm256_mul_ps(ai, h_i)), vr));
            _mm256_store_ps(hi + i, _mm256_add_ps(_mm256_fmadd_ps(ar, h_i, _mm256_mul_ps(ai, h_r)), vi));
        }
    }
    q.out_proj.apply_rows(s.hcat.p, 2 * N, T, x, C, true);
    for (int t = 0; t < T; ++t) rmsnorm(x + t * C, b.norm2.p, s.xn.p + t * C, C);
    q.mlp_in.apply_rows(s.xn.p, C, T, s.t.p, 2 * H, false);
    for (int t = 0; t < T; ++t) {
        float* tt = s.t.p + static_cast<size_t>(t) * 2 * H;
        for (int i = 0; i < H; i += 8) {
            __m256 a = _mm256_load_ps(tt + i), gg = _mm256_load_ps(tt + H + i);
            _mm256_store_ps(tt + i, _mm256_mul_ps(_mm256_mul_ps(a, sigmoid8(a)), gg));
        }
    }
    q.mlp_out.apply_rows(s.t.p, 2 * H, T, x, C, true);
}
