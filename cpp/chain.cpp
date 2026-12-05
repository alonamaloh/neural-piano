// Whole piano chain on the CPU with AVX2 + FMA:
//   MIDI events -> MIDI features -> stage 1 (SpecNet) -> spectrogram frame
//   -> vocoder -> 80 audio samples, one 5 ms frame at a time (streaming).
//
//   ./chain spec.bin voc.bin events.bin out.wav [--seed S] [--seconds T]
//   ./chain spec.bin voc.bin events.bin --check check.bin
//
// Files come from export_chain.py. The math follows stage1.SpecNet and
// gan.Vocoder in float32.
//
// Speed: the frame-rate parts (stage 1, the vocoder's frame blocks) run one
// vector at a time. The vocoder's sample-rate blocks are not autoregressive,
// so all 80 samples of a frame go through each matrix together (a small
// matrix-matrix product, weights reused 6x from registers); only the cheap
// elementwise recurrence runs sample by sample.

#include <immintrin.h>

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

template <class T>
struct AlignedVec {
    T* p = nullptr;
    size_t n = 0;
    AlignedVec() = default;
    explicit AlignedVec(size_t n_) : n(n_) {
        p = static_cast<T*>(std::aligned_alloc(32, ((n * sizeof(T) + 31) / 32) * 32 + 32));
        std::memset(p, 0, n * sizeof(T));
    }
    AlignedVec(const AlignedVec&) = delete;
    AlignedVec(AlignedVec&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    AlignedVec& operator=(AlignedVec&& o) noexcept {
        std::free(p); p = o.p; n = o.n; o.p = nullptr; o.n = 0; return *this;
    }
    ~AlignedVec() { std::free(p); }
    T& operator[](size_t i) { return p[i]; }
    const T& operator[](size_t i) const { return p[i]; }
};
using Buf = AlignedVec<float>;

struct Reader {
    FILE* f;
    explicit Reader(const std::string& path) : f(std::fopen(path.c_str(), "rb")) {
        if (!f) throw std::runtime_error("cannot open " + path);
    }
    ~Reader() { std::fclose(f); }
    void magic(const char* m) {
        char got[4];
        if (std::fread(got, 1, 4, f) != 4 || std::memcmp(got, m, 4))
            throw std::runtime_error(std::string("bad file magic, expected ") + m);
    }
    template <class T> T get() {
        T v;
        if (std::fread(&v, sizeof(T), 1, f) != 1) throw std::runtime_error("unexpected end of file");
        return v;
    }
    int32_t i32() { return get<int32_t>(); }
    std::vector<float> tensor(size_t expect) {
        size_t n = static_cast<size_t>(i32());
        if (expect && n != expect)
            throw std::runtime_error("tensor size " + std::to_string(n) + " != expected " + std::to_string(expect));
        std::vector<float> v(n);
        if (std::fread(v.data(), 4, n, f) != n) throw std::runtime_error("unexpected end of file");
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

// ---------------------------------------------------------------------------
// Stage 1: SpecNet
// ---------------------------------------------------------------------------

struct SpecNet {
    int C, N, H, nb, n_in, n_out, n_out_pad;
    Linear stem, out;
    std::vector<GBlock> blocks;
    Buf norm;

    explicit SpecNet(const std::string& path) {
        Reader r(path);
        r.magic("SPN1");
        C = r.i32(); N = r.i32(); H = r.i32(); nb = r.i32(); n_in = r.i32(); n_out = r.i32(); n_out_pad = r.i32();
        stem.load(r, C, n_in);
        blocks.resize(nb);
        for (auto& b : blocks) b.load(r, C, N, H);
        norm = to_buf(r.tensor(C));
        out.load(r, n_out_pad, C);
    }
};

// Any stage 1: MIDI features [355] -> one normalized log-power frame.
struct Stage1Stream {
    virtual ~Stage1Stream() = default;
    virtual void frame(const float* feats, float* frame_out) = 0;
};

struct SpecStream : Stage1Stream {
    const SpecNet& m;
    std::vector<BlockState> st;
    Scratch s;
    Buf x, xn, y;
    explicit SpecStream(const SpecNet& m_) : m(m_), s(1, m_.C, m_.N, m_.H), x(m_.C), xn(m_.C), y(m_.n_out_pad) {
        for (int i = 0; i < m.nb; ++i) st.emplace_back(m.N);
    }
    // features [n_in] -> frame [n_out]
    void frame(const float* feats, float* frame_out) override {
        m.stem.apply(feats, x.p);
        for (int i = 0; i < m.nb; ++i) run_block(m.blocks[i], x.p, 1, st[i].hr.p, st[i].hi.p, s);
        rmsnorm(x.p, m.norm.p, xn.p, m.C);
        m.out.apply(xn.p, y.p);
        std::memcpy(frame_out, y.p, 4 * m.n_out);
    }
};


// ---------------------------------------------------------------------------
// Stage 1, per key: KeyNet (keynet.py). The same small network runs for every
// active key, all active keys as rows of one matrix product, each key with its
// own recurrent state; their spectra are summed as power.
// ---------------------------------------------------------------------------

struct KeyNet {
    int C, N, H, nb, n_rel, rel_lo, n_knock, n_bins, out_pad;
    Linear stem8, out;               // stem8: the 8 per-key inputs (bias: per key, below)
    Buf stem_bias;                   // [88][C]: key vector and year vector folded in
    std::vector<GBlock> blocks;
    Buf norm, knock_exp, floor_exp, eq;

    explicit KeyNet(Reader& r) {
        C = r.i32(); N = r.i32(); H = r.i32(); nb = r.i32(); n_rel = r.i32(); rel_lo = r.i32();
        n_knock = r.i32(); n_bins = r.i32(); out_pad = r.i32();
        stem8.load(r, C, 8);
        stem_bias = to_buf(r.tensor(static_cast<size_t>(88) * C));
        blocks.resize(nb);
        for (auto& b : blocks) b.load(r, C, N, H);
        norm = to_buf(r.tensor(C));
        out.load(r, out_pad, C);
        knock_exp = to_buf(r.tensor(static_cast<size_t>(n_knock) * n_bins));
        floor_exp = to_buf(r.tensor(n_bins));
        eq = to_buf(r.tensor(n_bins));
    }
};

struct KeyStream : Stage1Stream {
    const KeyNet& m;
    std::vector<Buf> hr, hi;         // per block: [88][N]
    std::vector<Buf> ar, ai;         // per block: active keys' states, gathered [K][N]
    Scratch s;
    Buf in, x, xn, o, power, kamp;
    int keys[88];
    explicit KeyStream(const KeyNet& m_)
        : m(m_), s(88, m_.C, m_.N, m_.H), in(88 * 8), x(static_cast<size_t>(88) * m_.C),
          xn(static_cast<size_t>(88) * m_.C), o(static_cast<size_t>(88) * m_.out_pad),
          power(m_.n_bins + m_.n_rel + 8), kamp(m_.n_knock + 8) {
        for (int i = 0; i < m.nb; ++i) {
            hr.emplace_back(static_cast<size_t>(88) * m.N); hi.emplace_back(static_cast<size_t>(88) * m.N);
            ar.emplace_back(static_cast<size_t>(88) * m.N); ai.emplace_back(static_cast<size_t>(88) * m.N);
        }
    }
    void frame(const float* f, float* frame_out) override {
        const int C = m.C, N = m.N;
        int K = 0;
        for (int k = 0; k < 88; ++k) {
            bool active = f[88 + k] > 0.5f || (f[k] > 0.0f && f[176 + k] < 0.999f);
            if (!active) {           // silent key: no sound, fresh state when it comes back
                for (int i = 0; i < m.nb; ++i) {
                    std::memset(hr[i].p + static_cast<size_t>(k) * N, 0, 4 * N);
                    std::memset(hi[i].p + static_cast<size_t>(k) * N, 0, 4 * N);
                }
                continue;
            }
            float* row = in.p + K * 8;
            row[0] = f[k]; row[1] = f[88 + k]; row[2] = f[176 + k]; row[3] = f[264 + k];
            row[4] = f[352]; row[5] = f[353]; row[6] = f[354];
            row[7] = -1.0f + 2.0f * k / 87.0f;
            keys[K++] = k;
        }
        for (int i = 0; i < m.n_bins + m.n_rel; ++i) power[i] = 0.0f;
        for (int j = 0; j < m.n_knock; ++j) kamp[j] = 0.0f;
        if (K) {
            if (K == 1) m.stem8.apply(in.p, x.p);
            else m.stem8.apply_rows(in.p, 8, K, x.p, C, false);
            for (int t = 0; t < K; ++t) add_rows(x.p + t * C, m.stem_bias.p + static_cast<size_t>(keys[t]) * C, C);
            for (int i = 0; i < m.nb; ++i) {
                for (int t = 0; t < K; ++t) {
                    std::memcpy(ar[i].p + t * N, hr[i].p + static_cast<size_t>(keys[t]) * N, 4 * N);
                    std::memcpy(ai[i].p + t * N, hi[i].p + static_cast<size_t>(keys[t]) * N, 4 * N);
                }
                run_block(m.blocks[i], x.p, K, ar[i].p, ai[i].p, s, true);
                for (int t = 0; t < K; ++t) {
                    std::memcpy(hr[i].p + static_cast<size_t>(keys[t]) * N, ar[i].p + t * N, 4 * N);
                    std::memcpy(hi[i].p + static_cast<size_t>(keys[t]) * N, ai[i].p + t * N, 4 * N);
                }
            }
            for (int t = 0; t < K; ++t) rmsnorm(x.p + t * C, m.norm.p, xn.p + t * C, C);
            if (K == 1) m.out.apply(xn.p, o.p);
            else m.out.apply_rows(xn.p, C, K, o.p, m.out_pad, false);
            const __m256 three = _mm256_set1_ps(3.0f), cap = _mm256_set1_ps(8.0f);
            for (int t = 0; t < K; ++t) {
                float* ot = o.p + static_cast<size_t>(t) * m.out_pad;
                for (int i = 0; i < m.out_pad; i += 8)          // e^{3 min(o, 8)}
                    _mm256_storeu_ps(ot + i, exp8(_mm256_mul_ps(three, _mm256_min_ps(_mm256_loadu_ps(ot + i), cap))));
                float* pk = power.p + 2 * keys[t];               // relative bin r -> buffer index 2k + r
                for (int r = 0; r < m.n_rel; ++r) pk[r] += ot[r];
                for (int j = 0; j < m.n_knock; ++j) kamp[j] += ot[m.n_rel + j];
            }
        }
        for (int bi = 0; bi < m.n_bins; ++bi) {
            float p = power[m.rel_lo + bi] + m.floor_exp[bi];
            for (int j = 0; j < m.n_knock; ++j) p += kamp[j] * m.knock_exp[static_cast<size_t>(j) * m.n_bins + bi];
            frame_out[bi] = std::log(p) / 3.0f + m.eq[bi];
        }
    }
};

// Load stage 1 of either kind (file magic SPN1 or KEY1).
struct Stage1 {
    std::unique_ptr<SpecNet> spec;
    std::unique_ptr<KeyNet> key;
    int n_out = 0;
    explicit Stage1(const std::string& path) {
        char magic[5] = {};
        { Reader r(path); if (std::fread(magic, 1, 4, r.f) != 4) throw std::runtime_error("empty stage 1 file"); }
        if (std::string(magic) == "SPN1") { spec = std::make_unique<SpecNet>(path); n_out = spec->n_out; }
        else if (std::string(magic) == "KEY1") { Reader r(path); r.magic("KEY1"); key = std::make_unique<KeyNet>(r); n_out = key->n_bins; }
        else throw std::runtime_error("unknown stage 1 file " + path);
    }
    std::unique_ptr<Stage1Stream> stream() const {
        if (spec) return std::make_unique<SpecStream>(*spec);
        return std::make_unique<KeyStream>(*key);
    }
};

// ---------------------------------------------------------------------------
// Vocoder (gan.Vocoder)
// ---------------------------------------------------------------------------

struct Vocoder {
    int Cf, Nf, Hf, nf, Cs, Ns, Hs, ns, n_noise, hop, n_cond;
    Linear frame_stem, up, noise_in, out;
    std::vector<GBlock> fb, sb;
    Buf frame_norm, out_norm;

    explicit Vocoder(const std::string& path) {
        Reader r(path);
        r.magic("VOC1");
        Cf = r.i32(); Nf = r.i32(); Hf = r.i32(); nf = r.i32(); Cs = r.i32(); Ns = r.i32(); Hs = r.i32(); ns = r.i32();
        n_noise = r.i32(); hop = r.i32(); n_cond = r.i32();
        frame_stem.load(r, Cf, n_cond);
        fb.resize(nf);
        for (auto& b : fb) b.load(r, Cf, Nf, Hf);
        frame_norm = to_buf(r.tensor(Cf));
        up.load(r, Cs, Cf);
        noise_in.load(r, Cs, n_noise);
        sb.resize(ns);
        for (auto& b : sb) b.load(r, Cs, Ns, Hs);
        out_norm = to_buf(r.tensor(Cs));
        out.load(r, 64, Cs);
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

struct VocStream {
    const Vocoder& m;
    std::vector<BlockState> fst, sst;
    Scratch sf, ss;
    Buf xf, xn, cur, prev, xs, xsn, noise, yo;
    Rng rng;
    explicit VocStream(const Vocoder& m_, uint64_t seed)
        : m(m_), sf(1, m_.Cf, m_.Nf, m_.Hf), ss(m_.hop, m_.Cs, m_.Ns, m_.Hs),
          xf(m_.Cf), xn(m_.Cf), cur(m_.Cs), prev(m_.Cs),
          xs(static_cast<size_t>(m_.hop) * m_.Cs), xsn(static_cast<size_t>(m_.hop) * m_.Cs),
          noise(static_cast<size_t>(m_.hop) * m_.n_noise), yo(static_cast<size_t>(m_.hop) * 64), rng(seed) {
        for (int i = 0; i < m.nf; ++i) fst.emplace_back(m.Nf);
        for (int i = 0; i < m.ns; ++i) sst.emplace_back(m.Ns);
    }
    // one frame [n_cond] -> hop samples. noise_in: hop*n_noise values, or null to draw them.
    void frame(const float* cond, const float* noise_given, float* audio) {
        const int Cs = m.Cs, hop = m.hop;
        m.frame_stem.apply(cond, xf.p);
        for (int i = 0; i < m.nf; ++i) run_block(m.fb[i], xf.p, 1, fst[i].hr.p, fst[i].hi.p, sf);
        rmsnorm(xf.p, m.frame_norm.p, xn.p, m.Cf);
        m.up.apply(xn.p, cur.p);
        for (int j = 0; j < hop; ++j) {          // blend from the previous frame's vector to this one
            __m256 ramp = _mm256_set1_ps(static_cast<float>(j + 1) / hop);
            for (int i = 0; i < Cs; i += 8) {
                __m256 p = _mm256_load_ps(prev.p + i), c = _mm256_load_ps(cur.p + i);
                _mm256_storeu_ps(xs.p + j * Cs + i, _mm256_add_ps(p, _mm256_mul_ps(ramp, _mm256_sub_ps(c, p))));
            }
        }
        std::memcpy(prev.p, cur.p, 4 * Cs);
        const float* nz = noise_given;
        if (!nz) { rng.gaussians(noise.p, hop * m.n_noise); nz = noise.p; }
        m.noise_in.apply_rows(nz, m.n_noise, hop, xs.p, Cs, true);
        for (int i = 0; i < m.ns; ++i) run_block(m.sb[i], xs.p, hop, sst[i].hr.p, sst[i].hi.p, ss);
        for (int j = 0; j < hop; ++j) rmsnorm(xs.p + j * Cs, m.out_norm.p, xsn.p + j * Cs, Cs);
        m.out.apply_rows(xsn.p, Cs, hop, yo.p, 64, false);
        for (int j = 0; j < hop; ++j) audio[j] = yo[static_cast<size_t>(j) * 64];
    }
};

// ---------------------------------------------------------------------------
// Whole chain, streaming: events in, 80 samples per frame out
// ---------------------------------------------------------------------------

struct Chain {
    const Stage1& spec;
    const Vocoder& voc;
    std::unique_ptr<Stage1Stream> s1;
    VocStream s2;
    MidiState midi;
    Buf feats, frame;
    long k = 0;                     // frames rendered so far
    double frame_s;
    explicit Chain(const Stage1& a, const Vocoder& b, uint64_t seed)
        : spec(a), voc(b), s1(a.stream()), s2(b, seed), feats(MidiState::N_FEATURES + 8), frame(256),
          frame_s(static_cast<double>(b.hop) / 16000.0) {
        if (a.n_out != b.n_cond) throw std::runtime_error("stage 1 output size != vocoder input size");
    }
    double frame_end() const { return (k + 1) * frame_s; }     // MIDI state is taken here
    // Has event e happened by the end of the current frame? Compared in float32,
    // as in training (an event exactly at the frame end counts).
    bool due(const Event& e) const { return static_cast<float>(e.t) <= static_cast<float>(frame_end()); }
    void event(const Event& e) { midi.apply(e); }
    double t_s1 = 0, t_s2 = 0;     // seconds spent in stage 1 and in the vocoder
    void render(float* audio) {
        auto a = std::chrono::steady_clock::now();
        midi.features(frame_end(), feats.p);
        s1->frame(feats.p, frame.p);
        auto b = std::chrono::steady_clock::now();
        s2.frame(frame.p, nullptr, audio);
        auto c = std::chrono::steady_clock::now();
        t_s1 += std::chrono::duration<double>(b - a).count();
        t_s2 += std::chrono::duration<double>(c - b).count();
        ++k;
    }
};

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

static std::vector<Event> read_events(const std::string& path) {
    Reader r(path);
    r.magic("EVT1");
    int n = r.i32();
    std::vector<Event> ev(n);
    for (auto& e : ev) { e.t = r.get<double>(); e.kind = r.i32(); e.idx = r.i32(); e.value = r.get<float>(); }
    return ev;
}

static void write_wav(const std::string& path, const std::vector<float>& x, int sr) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    uint32_t data = static_cast<uint32_t>(x.size() * 2), riff = 36 + data, fmt = 16, rate = sr, brate = sr * 2;
    uint16_t pcm = 1, ch = 1, align = 2, bits = 16;
    std::fwrite("RIFF", 1, 4, f); std::fwrite(&riff, 4, 1, f); std::fwrite("WAVEfmt ", 1, 8, f);
    std::fwrite(&fmt, 4, 1, f); std::fwrite(&pcm, 2, 1, f); std::fwrite(&ch, 2, 1, f);
    std::fwrite(&rate, 4, 1, f); std::fwrite(&brate, 4, 1, f); std::fwrite(&align, 2, 1, f);
    std::fwrite(&bits, 2, 1, f); std::fwrite("data", 1, 4, f); std::fwrite(&data, 4, 1, f);
    for (float v : x) {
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

static int check(const Stage1& spec, const Vocoder& voc, const std::vector<Event>& ev, const std::string& path) {
    Reader r(path);
    r.magic("CHK2");
    int n = r.i32(), k0 = r.i32();
    auto feats_ref = r.tensor(static_cast<size_t>(n) * MidiState::N_FEATURES);
    auto frames_ref = r.tensor(static_cast<size_t>(n) * spec.n_out);
    auto noise = r.tensor(static_cast<size_t>(n) * voc.hop * voc.n_noise);
    auto audio_ref = r.tensor(static_cast<size_t>(n) * voc.hop);

    // MIDI features and stage 1, from frame 0 (as the reference)
    Chain ch(spec, voc, 0);
    std::vector<float> feats(static_cast<size_t>(n) * MidiState::N_FEATURES), frames(static_cast<size_t>(n) * spec.n_out);
    size_t ei = 0;
    for (long k = 0; k < k0 + n; ++k) {
        ch.k = k;
        double t = ch.frame_end();
        while (ei < ev.size() && ch.due(ev[ei])) ch.event(ev[ei++]);
        ch.midi.features(t, ch.feats.p);
        ch.s1->frame(ch.feats.p, ch.frame.p);
        if (k >= k0) {
            std::memcpy(&feats[(k - k0) * MidiState::N_FEATURES], ch.feats.p, 4 * MidiState::N_FEATURES);
            std::memcpy(&frames[(k - k0) * spec.n_out], ch.frame.p, 4 * spec.n_out);
        }
    }
    double m;
    double df = max_abs_diff(feats.data(), feats_ref.data(), feats.size(), &m);
    std::printf("MIDI features: max |diff| %.3g (max |ref| %.3g)\n", df, m);
    double ds = max_abs_diff(frames.data(), frames_ref.data(), frames.size(), &m);
    std::printf("stage 1 frames: max |diff| %.3g (max |ref| %.3g)\n", ds, m);

    // vocoder on the reference frames with the reference noise, from zero state
    VocStream vs(voc, 0);
    std::vector<float> audio(static_cast<size_t>(n) * voc.hop);
    for (int k = 0; k < n; ++k)
        vs.frame(&frames_ref[static_cast<size_t>(k) * spec.n_out], &noise[static_cast<size_t>(k) * voc.hop * voc.n_noise],
                 &audio[static_cast<size_t>(k) * voc.hop]);
    double da = max_abs_diff(audio.data(), audio_ref.data(), audio.size(), &m);
    std::printf("vocoder audio: max |diff| %.3g (max |ref| %.3g)\n", da, m);
    bool ok = df < 1e-3 && ds < 1e-2 && da < 1e-3;
    std::printf("%s\n", ok ? "CHECK OK" : "CHECK FAILED");
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    try {
        if (argc < 5) {
            std::fprintf(stderr, "usage: %s spec.bin voc.bin events.bin out.wav [--seed S] [--seconds T]\n"
                                 "       %s spec.bin voc.bin events.bin --check check.bin\n", argv[0], argv[0]);
            return 2;
        }
        Stage1 spec(argv[1]);
        Vocoder voc(argv[2]);
        auto ev = read_events(argv[3]);
        if (std::string(argv[4]) == "--check") {
            if (argc < 6) throw std::runtime_error("--check needs a file");
            return check(spec, voc, ev, argv[5]);
        }
        uint64_t seed = 0;
        double seconds = 0;
        for (int i = 5; i + 1 < argc; i += 2) {
            std::string a = argv[i];
            if (a == "--seed") seed = std::strtoull(argv[i + 1], nullptr, 10);
            else if (a == "--seconds") seconds = std::atof(argv[i + 1]);
        }
        double end = (ev.empty() ? 0.0 : ev.back().t) + 2.0;
        if (seconds > 0) end = std::min(end, seconds);
        Chain ch(spec, voc, seed);
        long n_frames = static_cast<long>(end / ch.frame_s);
        std::vector<float> audio(static_cast<size_t>(n_frames) * voc.hop);
        size_t ei = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (long k = 0; k < n_frames; ++k) {
            while (ei < ev.size() && ch.due(ev[ei])) ch.event(ev[ei++]);
            ch.render(&audio[static_cast<size_t>(k) * voc.hop]);
        }
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        write_wav(argv[4], audio, 16000);
        std::printf("%.1f s of audio in %.1f s (%.2fx real time, %.0f us per 5 ms frame)\n",
                    n_frames * ch.frame_s, secs, n_frames * ch.frame_s / secs, 1e6 * secs / n_frames);
        std::printf("  stage 1 %.0f us, vocoder %.0f us per frame\n", 1e6 * ch.t_s1 / n_frames, 1e6 * ch.t_s2 / n_frames);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
