// Shared building blocks of the C++ engines (copied from chain.cpp): aligned buffers, file reader,
// AVX2 helpers, blocked Linear, RMSNorm, the complex gated block, MIDI features, RNG, event files.
#pragma once
#include "simd.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers (as in piano.cpp)
// ---------------------------------------------------------------------------

#ifdef _WIN32
static inline void* aligned_malloc32(size_t n) { return _aligned_malloc(n, 32); }
static inline void aligned_free32(void* p) { _aligned_free(p); }
#else
static inline void* aligned_malloc32(size_t n) { return std::aligned_alloc(32, n); }
static inline void aligned_free32(void* p) { std::free(p); }
#endif

template <class T>
struct AlignedVec {
    T* p = nullptr;
    size_t n = 0;
    AlignedVec() = default;
    explicit AlignedVec(size_t n_) : n(n_) {
        p = static_cast<T*>(aligned_malloc32(((n * sizeof(T) + 31) / 32) * 32 + 32));
        std::memset(p, 0, n * sizeof(T));
    }
    AlignedVec(const AlignedVec&) = delete;
    AlignedVec(AlignedVec&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    AlignedVec& operator=(AlignedVec&& o) noexcept {
        aligned_free32(p); p = o.p; n = o.n; o.p = nullptr; o.n = 0; return *this;
    }
    ~AlignedVec() { aligned_free32(p); }
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
};
using Buf = AlignedVec<float>;

// Reads a model file, or a model embedded in memory (the plugin), the same way on every platform.
struct Reader {
    std::vector<char> own;                   // file contents (when read from a path)
    const char* data = nullptr;
    size_t size = 0, pos = 0;
    explicit Reader(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        std::fseek(f, 0, SEEK_END); own.resize(static_cast<size_t>(std::ftell(f))); std::fseek(f, 0, SEEK_SET);
        const size_t got = own.empty() ? 0 : std::fread(own.data(), 1, own.size(), f);
        std::fclose(f);
        if (got != own.size()) throw std::runtime_error("cannot read " + path);
        data = own.data(); size = own.size();
    }
    Reader(const void* d, size_t n) : data(static_cast<const char*>(d)), size(n) {}     // from memory
    size_t read(void* dst, size_t elem, size_t count) {                 // like fread: returns whole elements read
        const size_t k = std::min(count, elem ? (size - pos) / elem : 0);
        std::memcpy(dst, data + pos, k * elem); pos += k * elem;
        return k;
    }
    void magic(const char* m) {
        char got[4];
        if (read(got, 1, 4) != 4 || std::memcmp(got, m, 4))
            throw std::runtime_error(std::string("bad file magic, expected ") + m);
    }
    template <class T> T get() {
        T v;
        if (read(&v, sizeof(T), 1) != 1) throw std::runtime_error("unexpected end of file");
        return v;
    }
    int32_t i32() { return get<int32_t>(); }
    std::vector<float> tensor(size_t expect) {
        size_t n = static_cast<size_t>(i32());
        if (expect && n != expect)
            throw std::runtime_error("tensor size " + std::to_string(n) + " != expected " + std::to_string(expect));
        std::vector<float> v(n);
        if (read(v.data(), 4, n) != n) throw std::runtime_error("unexpected end of file");
        return v;
    }
};

static inline __m256 exp8(__m256 x) {
    const __m256 hi = _mm256_set1_ps(88.3762626647949f), lo = _mm256_set1_ps(-87.3365478515625f);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

static inline __m256 sigmoid8(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(one, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}

static inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

#ifdef WEIGHTS_FP16
using WT = uint16_t;
static inline __m256 load_w(const uint16_t* p) {
    return _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(p)));
}
static inline uint16_t store_w(float v) {
    return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT), 0));
}
#else
using WT = float;
static inline __m256 load_w(const float* p) { return _mm256_load_ps(p); }
static inline float store_w(float v) { return v; }
#endif
using WBuf = AlignedVec<WT>;

// y = W x + b, weights in blocked layout [out/8][in][8].
struct Linear {
    int out = 0, in = 0;
    WBuf w;
    Buf b;

    void load(Reader& r, int out_, int in_) {
        out = out_; in = in_;
        if (out % 16) throw std::runtime_error("Linear: out must be a multiple of 16");
        std::vector<float> wr = r.tensor(static_cast<size_t>(out) * in);
        w = WBuf(static_cast<size_t>(out) * in);
        for (int o = 0; o < out; ++o)
            for (int j = 0; j < in; ++j)
                w[(static_cast<size_t>(o / 8) * in + j) * 8 + o % 8] = store_w(wr[static_cast<size_t>(o) * in + j]);
        std::vector<float> br = r.tensor(out);
        b = Buf(out);
        std::memcpy(b.p, br.data(), 4 * out);
    }

    // One vector: up to 64 rows at a time, independent FMA chains.
    template <int G>
    void apply_group(const float* x, float* y, int ob) const {
        __m256 acc[G];
        for (int k = 0; k < G; ++k) acc[k] = _mm256_load_ps(b.p + 8 * (ob + k));
        const WT* wp[G];
        for (int k = 0; k < G; ++k) wp[k] = w.p + static_cast<size_t>(ob + k) * in * 8;
        for (int j = 0; j < in; ++j) {
            __m256 xj = _mm256_set1_ps(x[j]);
            for (int k = 0; k < G; ++k) acc[k] = _mm256_fmadd_ps(load_w(wp[k] + 8 * j), xj, acc[k]);
        }
        for (int k = 0; k < G; ++k) _mm256_storeu_ps(y + 8 * (ob + k), acc[k]);
    }
    void apply(const float* x, float* y) const {
        const int nb = out / 8;
        int ob = 0;
        for (; ob + 8 <= nb; ob += 8) apply_group<8>(x, y, ob);
        for (; ob + 2 <= nb; ob += 2) apply_group<2>(x, y, ob);
    }

    // T vectors (rows of X, stride ldx) -> rows of Y (stride ldy).
    // accumulate: Y += W x + b, else Y = W x + b.
    template <int R>
    void tile(const WT* w0, const WT* w1, const float* X, int ldx, float* Y, int ldy,
              __m256 b0, __m256 b1, bool accumulate) const {
        __m256 a0[R], a1[R];
        for (int r = 0; r < R; ++r) {
            a0[r] = accumulate ? _mm256_add_ps(_mm256_loadu_ps(Y + r * ldy), b0) : b0;
            a1[r] = accumulate ? _mm256_add_ps(_mm256_loadu_ps(Y + r * ldy + 8), b1) : b1;
        }
        for (int j = 0; j < in; ++j) {
            __m256 w0v = load_w(w0 + 8 * j), w1v = load_w(w1 + 8 * j);
            for (int r = 0; r < R; ++r) {
                __m256 xb = _mm256_broadcast_ss(X + r * ldx + j);
                a0[r] = _mm256_fmadd_ps(w0v, xb, a0[r]);
                a1[r] = _mm256_fmadd_ps(w1v, xb, a1[r]);
            }
        }
        for (int r = 0; r < R; ++r) {
            _mm256_storeu_ps(Y + r * ldy, a0[r]);
            _mm256_storeu_ps(Y + r * ldy + 8, a1[r]);
        }
    }

#if PIANO_NEON && !defined(WEIGHTS_FP16)
    // NEON: 16 outputs x R rows per tile, 4R accumulators + 4 weight registers (of 32)
    template <int R>
    void tile_neon(const float* w0, const float* w1, const float* X, int ldx, float* Y, int ldy,
                   const float32x4_t* bb, bool accumulate) const {
        float32x4_t a[R][4];
        for (int r = 0; r < R; ++r)
            for (int q = 0; q < 4; ++q)
                a[r][q] = accumulate ? vaddq_f32(vld1q_f32(Y + r * ldy + 4 * q), bb[q]) : bb[q];
        for (int j = 0; j < in; ++j) {
            const float32x4_t v0 = vld1q_f32(w0 + 8 * j), v1 = vld1q_f32(w0 + 8 * j + 4);
            const float32x4_t v2 = vld1q_f32(w1 + 8 * j), v3 = vld1q_f32(w1 + 8 * j + 4);
            for (int r = 0; r < R; ++r) {
                const float x = X[r * ldx + j];
                a[r][0] = vfmaq_n_f32(a[r][0], v0, x); a[r][1] = vfmaq_n_f32(a[r][1], v1, x);
                a[r][2] = vfmaq_n_f32(a[r][2], v2, x); a[r][3] = vfmaq_n_f32(a[r][3], v3, x);
            }
        }
        for (int r = 0; r < R; ++r)
            for (int q = 0; q < 4; ++q) vst1q_f32(Y + r * ldy + 4 * q, a[r][q]);
    }
    void apply_rows(const float* X, int ldx, int T, float* Y, int ldy, bool accumulate) const {
        for (int ob = 0; ob < out / 8; ob += 2) {
            const float* w0 = w.p + static_cast<size_t>(ob) * in * 8;
            const float* w1 = w0 + static_cast<size_t>(in) * 8;
            float32x4_t bb[4];
            for (int q = 0; q < 4; ++q) bb[q] = vld1q_f32(b.p + 8 * ob + 4 * q);
            float* Yo = Y + 8 * ob;
            int t = 0;
            for (; t + 6 <= T; t += 6) tile_neon<6>(w0, w1, X + t * ldx, ldx, Yo + t * ldy, ldy, bb, accumulate);
            switch (T - t) {
                case 5: tile_neon<5>(w0, w1, X + t * ldx, ldx, Yo + t * ldy, ldy, bb, accumulate); break;
                case 4: tile_neon<4>(w0, w1, X + t * ldx, ldx, Yo + t * ldy, ldy, bb, accumulate); break;
                case 3: tile_neon<3>(w0, w1, X + t * ldx, ldx, Yo + t * ldy, ldy, bb, accumulate); break;
                case 2: tile_neon<2>(w0, w1, X + t * ldx, ldx, Yo + t * ldy, ldy, bb, accumulate); break;
                case 1: tile_neon<1>(w0, w1, X + t * ldx, ldx, Yo + t * ldy, ldy, bb, accumulate); break;
                default: break;
            }
        }
    }
#else
    void apply_rows(const float* X, int ldx, int T, float* Y, int ldy, bool accumulate) const {
        for (int ob = 0; ob < out / 8; ob += 2) {
            const WT* w0 = w.p + static_cast<size_t>(ob) * in * 8;
            const WT* w1 = w0 + static_cast<size_t>(in) * 8;
            __m256 b0 = _mm256_load_ps(b.p + 8 * ob), b1 = _mm256_load_ps(b.p + 8 * ob + 8);
            float* Yo = Y + 8 * ob;
            int t = 0;
            for (; t + 6 <= T; t += 6) tile<6>(w0, w1, X + t * ldx, ldx, Yo + t * ldy, ldy, b0, b1, accumulate);
            switch (T - t) {
                case 5: tile<5>(w0, w1, X + t * ldx, ldx, Yo + t * ldy, ldy, b0, b1, accumulate); break;
                case 4: tile<4>(w0, w1, X + t * ldx, ldx, Yo + t * ldy, ldy, b0, b1, accumulate); break;
                case 3: tile<3>(w0, w1, X + t * ldx, ldx, Yo + t * ldy, ldy, b0, b1, accumulate); break;
                case 2: tile<2>(w0, w1, X + t * ldx, ldx, Yo + t * ldy, ldy, b0, b1, accumulate); break;
                case 1: tile<1>(w0, w1, X + t * ldx, ldx, Yo + t * ldy, ldy, b0, b1, accumulate); break;
                default: break;
            }
        }
    }
#endif
};

static void rmsnorm(const float* x, const float* w, float* y, int n) {
    __m256 s = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        s = _mm256_fmadd_ps(v, v, s);
    }
    float r = 1.0f / std::sqrt(hsum8(s) / n + 1.1920928955078125e-07f);
    __m256 rv = _mm256_set1_ps(r);
    for (int i = 0; i < n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), rv), _mm256_load_ps(w + i)));
}

static Buf to_buf(const std::vector<float>& v) {
    Buf b(v.size());
    std::memcpy(b.p, v.data(), 4 * v.size());
    return b;
}

static inline void add_rows(float* y, const float* x, int n) {
    for (int i = 0; i < n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_loadu_ps(x + i)));
}

// ---------------------------------------------------------------------------
// Complex gated block (model.ComplexGatedBlock), over T time steps at once
// ---------------------------------------------------------------------------

struct GBlock {
    int C = 0, N = 0, H = 0;
    Buf norm1, norm2, cos_t, sin_t;
    Linear in_proj, out_proj, mlp_in, mlp_out;

    void load(Reader& r, int C_, int N_, int H_) {
        C = C_; N = N_; H = H_;
        norm1 = to_buf(r.tensor(C));
        in_proj.load(r, 3 * N, C);
        out_proj.load(r, C, 2 * N);
        norm2 = to_buf(r.tensor(C));
        mlp_in.load(r, 2 * H, C);
        mlp_out.load(r, C, H);
        cos_t = to_buf(r.tensor(N));
        sin_t = to_buf(r.tensor(N));
    }
};

struct Scratch {
    Buf xn, u, hcat, t;
    Scratch() = default;
    Scratch(int T, int C, int N, int H)
        : xn(static_cast<size_t>(T) * C), u(static_cast<size_t>(T) * 3 * N),
          hcat(static_cast<size_t>(T) * 2 * N), t(static_cast<size_t>(T) * 2 * H) {}
};

// x [T][C] in place. per_row = false: the T rows are consecutive time steps of
// one stream, state (hr, hi) [N] carried through them. per_row = true: the T
// rows are independent streams (e.g. piano keys) at one time step, each with
// its own state hr + t*N, hi + t*N.
static void run_block(const GBlock& b, float* x, int T, float* hr, float* hi, Scratch& s, bool per_row = false) {
    const int C = b.C, N = b.N, H = b.H;
    for (int t = 0; t < T; ++t) rmsnorm(x + t * C, b.norm1.p, s.xn.p + t * C, C);
    if (T == 1) b.in_proj.apply(s.xn.p, s.u.p);
    else b.in_proj.apply_rows(s.xn.p, C, T, s.u.p, 3 * N, false);
    for (int t = 0; t < T; ++t) {
        const float* u = s.u.p + static_cast<size_t>(t) * 3 * N;
        float* hc = s.hcat.p + static_cast<size_t>(t) * 2 * N;
        if (per_row) { hr += (t ? N : 0); hi += (t ? N : 0); }
        std::memcpy(hc, hr, 4 * N);            // the block reads the state BEFORE this step
        std::memcpy(hc + N, hi, 4 * N);
        for (int i = 0; i < N; i += 8) {       // h = |g| e^{i theta} h + (1 - |g|) v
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
    if (T == 1) { b.out_proj.apply(s.hcat.p, s.xn.p); add_rows(x, s.xn.p, C); }
    else b.out_proj.apply_rows(s.hcat.p, 2 * N, T, x, C, true);
    for (int t = 0; t < T; ++t) rmsnorm(x + t * C, b.norm2.p, s.xn.p + t * C, C);
    if (T == 1) b.mlp_in.apply(s.xn.p, s.t.p);
    else b.mlp_in.apply_rows(s.xn.p, C, T, s.t.p, 2 * H, false);
    for (int t = 0; t < T; ++t) {
        float* tt = s.t.p + static_cast<size_t>(t) * 2 * H;
        for (int i = 0; i < H; i += 8) {
            __m256 a = _mm256_load_ps(tt + i), g = _mm256_load_ps(tt + H + i);
            _mm256_store_ps(tt + i, _mm256_mul_ps(_mm256_mul_ps(a, sigmoid8(a)), g));
        }
    }
    if (T == 1) { b.mlp_out.apply(s.t.p, s.xn.p); add_rows(x, s.xn.p, C); }
    else b.mlp_out.apply_rows(s.t.p, 2 * H, T, x, C, true);
}

struct BlockState {
    Buf hr, hi;
    explicit BlockState(int N) : hr(N), hi(N) {}
};
// ---------------------------------------------------------------------------
// MIDI state -> features (midi_features.py), at the end of each frame
// ---------------------------------------------------------------------------

enum { EVT_ON = 0, EVT_OFF = 1, EVT_PEDAL = 2 };
struct Event { double t; int kind, idx; float value; };

struct MidiState {
    static constexpr int N_FEATURES = 88 * 4 + 3;
    bool has[88] = {}, held[88] = {};
    double on[88] = {}, off[88] = {};
    float vel[88] = {}, ped[3] = {};

    void apply(const Event& e) {
        if (e.kind == EVT_ON) {
            has[e.idx] = held[e.idx] = true;
            on[e.idx] = e.t; vel[e.idx] = e.value;
        } else if (e.kind == EVT_OFF) {
            if (held[e.idx]) { held[e.idx] = false; off[e.idx] = e.t; }
        } else if (e.kind == EVT_PEDAL && e.idx >= 0 && e.idx < 3) {
            ped[e.idx] = e.value;
        }
    }
    static float enc(double dt) {
        static const double scale = std::log1p(30.0 / 1e-3);
        return static_cast<float>(std::min(1.0, std::log1p(std::max(dt, 0.0) / 1e-3) / scale));
    }
    void features(double t, float* f) const {
        for (int k = 0; k < 88; ++k) {
            if (!has[k]) { f[k] = 0; f[88 + k] = 0; f[176 + k] = 1; f[264 + k] = 1; continue; }
            f[k] = vel[k];
            f[88 + k] = held[k] ? 1.0f : 0.0f;
            f[176 + k] = enc(t - on[k]);
            f[264 + k] = held[k] ? 0.0f : enc(t - off[k]);
        }
        for (int p = 0; p < 3; ++p) f[352 + p] = ped[p];
    }
};
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint64_t next() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1Dull; }
    double uniform() { return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }   // (0, 1)
    void gaussians(float* out, int n) {                                                  // Box-Muller
        for (int i = 0; i < n; i += 2) {
            double r = std::sqrt(-2.0 * std::log(uniform())), a = 6.283185307179586 * uniform();
            out[i] = static_cast<float>(r * std::cos(a));
            if (i + 1 < n) out[i + 1] = static_cast<float>(r * std::sin(a));
        }
    }
};

static std::vector<Event> read_events(const std::string& path) {
    Reader r(path);
    r.magic("EVT1");
    int n = r.i32();
    std::vector<Event> ev(n);
    for (auto& e : ev) { e.t = r.get<double>(); e.kind = r.i32(); e.idx = r.i32(); e.value = r.get<float>(); }
    return ev;
}
