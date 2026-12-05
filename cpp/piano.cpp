// PianoNet inference on the CPU, one sample at a time, with AVX2 + FMA.
//
//   ./piano model.bin job.bin out.wav [--temperature 1.0] [--seed 0]
//   ./piano model.bin --check check.bin
//
// model.bin, job.bin and check.bin come from export_cpp.py. The math follows
// PianoNet.step and DualSoftmaxHead.sample in model.py exactly, in float32.
//
// Matrices are stored in "blocked" layout: rows are grouped in blocks of 8,
// and within a block the 8 weights of each input column are adjacent. A
// matrix-vector product then streams the weights once, front to back, and
// keeps 8 output rows in one AVX register: no horizontal sums.

#include <immintrin.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <functional>
#include <thread>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

template <class T>
struct AlignedVec {  // 32-byte aligned float buffer
    T* p = nullptr;
    size_t n = 0;
    AlignedVec() = default;
    explicit AlignedVec(size_t n_) : n(n_) {
        p = static_cast<T*>(std::aligned_alloc(32, ((n * sizeof(T) + 31) / 32) * 32));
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
    int32_t i32() {
        int32_t v;
        if (std::fread(&v, 4, 1, f) != 1) throw std::runtime_error("unexpected end of file");
        return v;
    }
    std::vector<float> tensor(size_t expect) {
        size_t n = static_cast<size_t>(i32());
        if (expect && n != expect)
            throw std::runtime_error("tensor size " + std::to_string(n) + " != expected " +
                                     std::to_string(expect));
        std::vector<float> v(n);
        if (std::fread(v.data(), 4, n, f) != n) throw std::runtime_error("unexpected end of file");
        return v;
    }
};

// exp(x) for 8 floats, Cephes-style polynomial (relative error ~2e-7).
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

// ---------------------------------------------------------------------------
// Linear layer y = W x + b, blocked layout
// ---------------------------------------------------------------------------

// Weights are float32, or float16 when built with -DWEIGHTS_FP16 (half the
// memory traffic; F16C converts 8 of them per instruction, math stays float32).
#ifdef WEIGHTS_FP16
using WBuf = AlignedVec<uint16_t>;
static inline __m256 load_w(const uint16_t* p) {
    return _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(p)));
}
static inline uint16_t store_w(float v) {
    return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(v), _MM_FROUND_TO_NEAREST_INT), 0));
}
static constexpr int W_BYTES = 2;
#else
using WBuf = AlignedVec<float>;
static inline __m256 load_w(const float* p) { return _mm256_load_ps(p); }
static inline float store_w(float v) { return v; }
static constexpr int W_BYTES = 4;
#endif

struct Linear {
    int out = 0, in = 0;
    WBuf w;    // [out/8][in][8]
    Buf b;     // [out]

    void load(Reader& r, int out_, int in_, bool bias = true) {
        out = out_; in = in_;
        if (out % 64) throw std::runtime_error("Linear: out must be a multiple of 64");
        std::vector<float> wr = r.tensor(static_cast<size_t>(out) * in);   // row-major [out][in]
        w = WBuf(static_cast<size_t>(out) * in);
        for (int o = 0; o < out; ++o)
            for (int j = 0; j < in; ++j)
                w[(static_cast<size_t>(o / 8) * in + j) * 8 + o % 8] = store_w(wr[static_cast<size_t>(o) * in + j]);
        b = Buf(out);
        if (bias) {
            std::vector<float> br = r.tensor(out);
            std::memcpy(b.p, br.data(), 4 * out);
        }
    }

    // 8 row-blocks (64 rows) at a time: 8 independent FMA chains hide latency.
    void apply(const float* x, float* y) const {
        for (int ob = 0; ob < out / 8; ob += 8) {
            __m256 acc[8];
            for (int k = 0; k < 8; ++k) acc[k] = _mm256_load_ps(b.p + 8 * (ob + k));
            const std::remove_reference_t<decltype(w[0])>* wp[8];
            for (int k = 0; k < 8; ++k) wp[k] = w.p + static_cast<size_t>(ob + k) * in * 8;
            for (int j = 0; j < in; ++j) {
                __m256 xj = _mm256_set1_ps(x[j]);
                for (int k = 0; k < 8; ++k)
                    acc[k] = _mm256_fmadd_ps(load_w(wp[k] + 8 * j), xj, acc[k]);
            }
            for (int k = 0; k < 8; ++k) _mm256_store_ps(y + 8 * (ob + k), acc[k]);
        }
    }
};

// RMSNorm as in torch.nn.RMSNorm (eps = float32 machine epsilon)
static void rmsnorm(const float* x, const float* w, float* y, int n) {
    __m256 s = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) {
        __m256 v = _mm256_load_ps(x + i);
        s = _mm256_fmadd_ps(v, v, s);
    }
    float r = 1.0f / std::sqrt(hsum8(s) / n + 1.1920928955078125e-07f);
    __m256 rv = _mm256_set1_ps(r);
    for (int i = 0; i < n; i += 8)
        _mm256_store_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_load_ps(x + i), rv),
                                             _mm256_load_ps(w + i)));
}

static Buf to_buf(const std::vector<float>& v) {
    Buf b(v.size());
    std::memcpy(b.p, v.data(), 4 * v.size());
    return b;
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

struct Rng {  // xoshiro128+ style generator, enough for sampling
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint64_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    float uniform() { return (next() >> 40) * (1.0f / 16777216.0f); }
};

// Draw from softmax(logits / temperature) over 256 classes.
// Draw from softmax(logits / temperature) over 256 classes. If logp is given,
// it receives the log-probability of the drawn class under that distribution.
static int sample256(float* logits, float temperature, Rng& rng, float* logp = nullptr) {
    __m256 inv_t = _mm256_set1_ps(1.0f / temperature);
    __m256 mx = _mm256_set1_ps(-INFINITY);
    for (int i = 0; i < 256; i += 8) {
        __m256 v = _mm256_mul_ps(_mm256_load_ps(logits + i), inv_t);
        _mm256_store_ps(logits + i, v);
        mx = _mm256_max_ps(mx, v);
    }
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    __m256 mv = _mm256_set1_ps(_mm_cvtss_f32(m4));
    __m256 s = _mm256_setzero_ps();
    for (int i = 0; i < 256; i += 8) {
        __m256 e = exp8(_mm256_sub_ps(_mm256_load_ps(logits + i), mv));
        _mm256_store_ps(logits + i, e);
        s = _mm256_add_ps(s, e);
    }
    float total = hsum8(s);
    float target = rng.uniform() * total;
    float acc = 0.0f;
    int pick = 255;
    for (int i = 0; i < 256; ++i) {
        acc += logits[i];
        if (acc > target) { pick = i; break; }
    }
    while (logits[pick] <= 0.0f && pick > 0) --pick;   // never return a zero-probability class
    if (logp) *logp = std::log(logits[pick]) - std::log(total);
    return pick;
}

struct Block {
    Buf norm1, norm2, cos_t, sin_t;
    Linear in_proj, out_proj, mlp_in, mlp_out;
};

struct Model {
    int C, N, H, n_blocks, n_cond, Hf, sr;
    Linear stem, coarse, fine_in, fine_out;
    std::vector<Block> blocks;
    Buf norm_out, coarse_emb;   // coarse_emb [256][Hf]

    explicit Model(const std::string& path) {
        Reader r(path);
        r.magic("PNO1");
        C = r.i32(); N = r.i32(); H = r.i32(); n_blocks = r.i32();
        n_cond = r.i32(); Hf = r.i32(); sr = r.i32();
        if (C % 64 || N % 32 || H % 64 || Hf % 64)
            throw std::runtime_error("unsupported sizes");
        stem.load(r, C, 2 + n_cond);
        blocks.resize(n_blocks);
        for (auto& b : blocks) {
            b.norm1 = to_buf(r.tensor(C));
            b.in_proj.load(r, 3 * N, C);
            b.out_proj.load(r, C, 2 * N);
            b.norm2 = to_buf(r.tensor(C));
            b.mlp_in.load(r, 2 * H, C);
            b.mlp_out.load(r, C, H);
            b.cos_t = to_buf(r.tensor(N));
            b.sin_t = to_buf(r.tensor(N));
        }
        norm_out = to_buf(r.tensor(C));
        coarse.load(r, 256, C);
        fine_in.load(r, Hf, C);
        coarse_emb = to_buf(r.tensor(256 * static_cast<size_t>(Hf)));
        fine_out.load(r, 256, Hf);
    }

    size_t n_params() const {
        size_t n = static_cast<size_t>(stem.out) * stem.in + coarse.out * coarse.in +
                   fine_in.out * fine_in.in + fine_out.out * fine_out.in + 256 * Hf;
        for (auto& b : blocks)
            n += static_cast<size_t>(b.in_proj.out) * b.in_proj.in + b.out_proj.out * b.out_proj.in +
                 b.mlp_in.out * b.mlp_in.in + b.mlp_out.out * b.mlp_out.in;
        return n;
    }
};

// Recurrent state and scratch space for one stream.
struct Stream {
    const Model& m;
    std::vector<Buf> hr, hi;      // state per block, real and imaginary parts
    Buf in, x, xn, u, hcat, t, hidden, logits, f;

    explicit Stream(const Model& m_) : m(m_) {
        for (int i = 0; i < m.n_blocks; ++i) { hr.emplace_back(m.N); hi.emplace_back(m.N); }
        in = Buf(2 + m.n_cond); x = Buf(m.C); xn = Buf(m.C); u = Buf(3 * m.N);
        hcat = Buf(2 * m.N); t = Buf(2 * m.H); hidden = Buf(m.C); logits = Buf(256);
        f = Buf(m.Hf);
    }

    void copy_state_from(const Stream& o) {
        for (int i = 0; i < m.n_blocks; ++i) {
            std::memcpy(hr[i].p, o.hr[i].p, 4 * m.N);
            std::memcpy(hi[i].p, o.hi[i].p, 4 * m.N);
        }
    }

    // Draw the next sample (coarse, then fine) after step(); returns the
    // 16-bit index 0..65535 and adds its log-probability to *logp if given.
    int sample(float temperature, Rng& rng, float* logp = nullptr) {
        float lc = 0, lf = 0;
        coarse_logits();
        int c = sample256(logits.p, temperature, rng, logp ? &lc : nullptr);
        fine_logits(c);
        int fi = sample256(logits.p, temperature, rng, logp ? &lf : nullptr);
        if (logp) *logp = lc + lf;
        return c * 256 + fi;
    }

    // One step: input sample x[t-1] and conditioning for time t -> hidden vector.
    void step(float prev, const float* cond) {
        const int C = m.C, N = m.N, H = m.H;
        in[0] = prev;
        in[1] = std::copysign(std::log1p(255.0f * std::fabs(prev)) / std::log1p(255.0f), prev);
        if (prev == 0.0f) in[1] = 0.0f;
        std::memcpy(in.p + 2, cond, 4 * m.n_cond);
        m.stem.apply(in.p, x.p);
        for (int bi = 0; bi < m.n_blocks; ++bi) {
            const Block& b = m.blocks[bi];
            float* Hr = hr[bi].p;
            float* Hi = hi[bi].p;
            // horizontal: gate and value from norm1(x)
            rmsnorm(x.p, b.norm1.p, xn.p, C);
            b.in_proj.apply(xn.p, u.p);
            // vertical reads the state *before* this step
            std::memcpy(hcat.p, Hr, 4 * N);
            std::memcpy(hcat.p + N, Hi, 4 * N);
            b.out_proj.apply(hcat.p, xn.p);                       // xn reused as scratch
            for (int i = 0; i < C; i += 8)
                _mm256_store_ps(x.p + i, _mm256_add_ps(_mm256_load_ps(x.p + i), _mm256_load_ps(xn.p + i)));
            // state update h = |g| e^{i theta} h + (1 - |g|) v
            for (int i = 0; i < N; i += 8) {
                __m256 z = _mm256_load_ps(u.p + i);
                __m256 g = sigmoid8(z);
                __m256 keep = sigmoid8(_mm256_sub_ps(_mm256_setzero_ps(), z));
                __m256 ar = _mm256_mul_ps(g, _mm256_load_ps(b.cos_t.p + i));
                __m256 ai = _mm256_mul_ps(g, _mm256_load_ps(b.sin_t.p + i));
                __m256 vr = _mm256_mul_ps(keep, _mm256_load_ps(u.p + N + i));
                __m256 vi = _mm256_mul_ps(keep, _mm256_load_ps(u.p + 2 * N + i));
                __m256 h_r = _mm256_load_ps(Hr + i), h_i = _mm256_load_ps(Hi + i);
                __m256 nr = _mm256_add_ps(_mm256_fmsub_ps(ar, h_r, _mm256_mul_ps(ai, h_i)), vr);
                __m256 ni = _mm256_add_ps(_mm256_fmadd_ps(ar, h_i, _mm256_mul_ps(ai, h_r)), vi);
                _mm256_store_ps(Hr + i, nr);
                _mm256_store_ps(Hi + i, ni);
            }
            // SwiGLU MLP
            rmsnorm(x.p, b.norm2.p, xn.p, C);
            b.mlp_in.apply(xn.p, t.p);
            for (int i = 0; i < H; i += 8) {
                __m256 a = _mm256_load_ps(t.p + i);
                __m256 g = _mm256_load_ps(t.p + H + i);
                _mm256_store_ps(t.p + i, _mm256_mul_ps(_mm256_mul_ps(a, sigmoid8(a)), g));
            }
            b.mlp_out.apply(t.p, xn.p);
            for (int i = 0; i < C; i += 8)
                _mm256_store_ps(x.p + i, _mm256_add_ps(_mm256_load_ps(x.p + i), _mm256_load_ps(xn.p + i)));
        }
        rmsnorm(x.p, m.norm_out.p, hidden.p, C);
    }

    void coarse_logits() { m.coarse.apply(hidden.p, logits.p); }

    void fine_logits(int c) {
        m.fine_in.apply(hidden.p, f.p);
        const float* e = m.coarse_emb.p + static_cast<size_t>(c) * m.Hf;
        for (int i = 0; i < m.Hf; i += 8) {
            __m256 v = _mm256_add_ps(_mm256_load_ps(f.p + i), _mm256_loadu_ps(e + i));
            _mm256_store_ps(f.p + i, _mm256_mul_ps(v, sigmoid8(v)));
        }
        m.fine_out.apply(f.p, logits.p);
    }
};

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

[[maybe_unused]] static void write_wav(const std::string& path, const std::vector<int16_t>& s, int sr) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    auto u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, f); };
    auto u16 = [&](uint16_t v) { std::fwrite(&v, 2, 1, f); };
    uint32_t data = static_cast<uint32_t>(s.size() * 2);
    std::fwrite("RIFF", 1, 4, f); u32(36 + data); std::fwrite("WAVEfmt ", 1, 8, f);
    u32(16); u16(1); u16(1); u32(sr); u32(sr * 2); u16(2); u16(16);
    std::fwrite("data", 1, 4, f); u32(data);
    std::fwrite(s.data(), 2, s.size(), f);
    std::fclose(f);
}

using Clock = std::chrono::steady_clock;

[[maybe_unused]] static int run_check(const Model& m, const std::string& path) {
    Reader r(path);
    r.magic("PCK1");
    int k = r.i32();
    std::vector<float> prev = r.tensor(k), cond = r.tensor(static_cast<size_t>(k) * m.n_cond);
    std::vector<float> hid = r.tensor(static_cast<size_t>(k) * m.C), lg = r.tensor(static_cast<size_t>(k) * 256);
    Stream st(m);
    double max_h = 0, max_l = 0, ref_h = 0, ref_l = 0;
    for (int t = 0; t < k; ++t) {
        st.step(prev[t], cond.data() + static_cast<size_t>(t) * m.n_cond);
        st.coarse_logits();
        for (int i = 0; i < m.C; ++i) {
            max_h = std::fmax(max_h, std::fabs(st.hidden[i] - hid[static_cast<size_t>(t) * m.C + i]));
            ref_h = std::fmax(ref_h, std::fabs(hid[static_cast<size_t>(t) * m.C + i]));
        }
        for (int i = 0; i < 256; ++i) {
            max_l = std::fmax(max_l, std::fabs(st.logits[i] - lg[static_cast<size_t>(t) * 256 + i]));
            ref_l = std::fmax(ref_l, std::fabs(lg[static_cast<size_t>(t) * 256 + i]));
        }
    }
    std::printf("check over %d teacher-forced steps:\n", k);
    std::printf("  hidden        max |diff| %.2e  (largest value %.2f)\n", max_h, ref_h);
    std::printf("  coarse logits max |diff| %.2e  (largest value %.2f)\n", max_l, ref_l);
    bool ok = max_h < 1e-3 * std::fmax(1.0, ref_h) && max_l < 1e-3 * std::fmax(1.0, ref_l);
    std::printf("%s\n", ok ? "MATCH" : "MISMATCH");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Library API (libpiano.so, used by rl.py through ctypes)
// ---------------------------------------------------------------------------

static void parallel_for(int n, int n_threads, const std::function<void(int)>& fn) {
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    n_threads = std::max(1, std::min(n_threads, n));
    for (int k = 0; k < n_threads; ++k)
        pool.emplace_back([&] {
            for (int i; (i = next.fetch_add(1)) < n;) fn(i);
        });
    for (auto& t : pool) t.join();
}

extern "C" {

void* pn_load(const char* path) {
    try { return new Model(path); } catch (const std::exception& e) {
        std::fprintf(stderr, "pn_load: %s\n", e.what());
        return nullptr;
    }
}

void pn_free(void* m) { delete static_cast<Model*>(m); }

// Rollouts for RL. For each of n_starts starting points: teacher-force the
// state through n_prime real samples, then run `group` independent
// continuations of n_gen samples each from that same state.
//   frames  [n_starts][n_frames][n_cond]  conditioning, frame t/hop at sample t
//                                         (t counts from the first prime sample)
//   prime   [n_starts][n_prime + 1]       inputs x[t-1]; the last one is the
//                                         first input of generation
//   out_u   [n_starts][group][n_gen]      sampled 16-bit indices 0..65535
//   out_lp  [n_starts][group][n_gen]      their log-probabilities (nats)
int pn_rollouts(void* mp, int n_starts, int group, int hop, int n_frames, const float* frames,
                int n_prime, const float* prime, int n_gen, float temperature, uint64_t seed,
                int n_threads, int32_t* out_u, float* out_lp) {
    const Model& m = *static_cast<Model*>(mp);
    const size_t fstride = static_cast<size_t>(n_frames) * m.n_cond;
    if ((n_prime + n_gen - 1) / hop >= n_frames) return -1;
    std::vector<Stream> primed;
    primed.reserve(n_starts);
    for (int s = 0; s < n_starts; ++s) primed.emplace_back(m);
    parallel_for(n_starts, n_threads, [&](int s) {
        const float* fr = frames + s * fstride;
        for (int t = 0; t < n_prime; ++t)
            primed[s].step(prime[static_cast<size_t>(s) * (n_prime + 1) + t], fr + static_cast<size_t>(t / hop) * m.n_cond);
    });
    parallel_for(n_starts * group, n_threads, [&](int k) {
        int s = k / group;
        const float* fr = frames + s * fstride;
        Stream st(m);
        st.copy_state_from(primed[s]);
        Rng rng(seed * 1000003ull + k + 1);
        float prev = prime[static_cast<size_t>(s) * (n_prime + 1) + n_prime];
        int32_t* u_out = out_u + static_cast<size_t>(k) * n_gen;
        float* lp_out = out_lp + static_cast<size_t>(k) * n_gen;
        for (int t = 0; t < n_gen; ++t) {
            st.step(prev, fr + static_cast<size_t>((n_prime + t) / hop) * m.n_cond);
            int u = st.sample(temperature, rng, lp_out + t);
            u_out[t] = u;
            prev = (u - 32768) / 32768.0f;
        }
    });
    return 0;
}

}  // extern "C"

#ifndef PIANO_LIB
int main(int argc, char** argv) {
    try {
        if (argc < 3) {
            std::fprintf(stderr, "usage: %s model.bin job.bin out.wav [--temperature T] [--seed S]\n"
                                 "       %s model.bin --check check.bin\n", argv[0], argv[0]);
            return 2;
        }
        Model m(argv[1]);
        std::printf("model: C=%d N=%d H=%d blocks=%d cond=%d, %.2fM weights (%.1f MB as float%d)\n",
                    m.C, m.N, m.H, m.n_blocks, m.n_cond, m.n_params() / 1e6,
                    m.n_params() * W_BYTES / 1e6, 8 * W_BYTES);
        if (std::string(argv[2]) == "--check") return run_check(m, argv[3]);
        if (argc < 4) throw std::runtime_error("need job.bin and out.wav");

        float temperature = 1.0f;
        uint64_t seed = 0;
        for (int i = 4; i + 1 < argc; i += 2) {
            std::string a = argv[i];
            if (a == "--temperature") temperature = std::stof(argv[i + 1]);
            else if (a == "--seed") seed = std::stoull(argv[i + 1]);
            else throw std::runtime_error("unknown option " + a);
        }

        Reader r(argv[2]);
        r.magic("PJB1");
        int hop = r.i32(), n_cond = r.i32(), n_frames = r.i32(), n_prime = r.i32(), n_gen = r.i32();
        if (n_cond != m.n_cond) throw std::runtime_error("job conditioning size does not match model");
        std::vector<float> frames = r.tensor(static_cast<size_t>(n_frames) * n_cond);
        std::vector<float> prev_in = r.tensor(n_prime + 1);
        auto cond_at = [&](int t) { return frames.data() + static_cast<size_t>(t / hop) * n_cond; };

        Stream st(m);
        Rng rng(seed);
        auto t0 = Clock::now();
        for (int t = 0; t < n_prime; ++t) st.step(prev_in[t], cond_at(t));   // teacher forcing
        auto t1 = Clock::now();
        std::vector<int16_t> out(n_gen);
        float prev = prev_in[n_prime];
        for (int t = 0; t < n_gen; ++t) {
            st.step(prev, cond_at(n_prime + t));
            int u = st.sample(temperature, rng);
            out[t] = static_cast<int16_t>(u - 32768);
            prev = (u - 32768) / 32768.0f;
        }
        auto t2 = Clock::now();
        write_wav(argv[3], out, m.sr);
        double us = std::chrono::duration<double, std::micro>(t2 - t1).count() / n_gen;
        double budget = 1e6 / m.sr;
        std::printf("primed %.2fs, generated %.2fs: %.1f us per sample (real time needs < %.1f us): "
                    "%.2fx real time\n", n_prime / double(m.sr), n_gen / double(m.sr), us, budget,
                    budget / us);
        std::printf("wrote %s\n", argv[3]);
        (void)t0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
#endif  // PIANO_LIB
