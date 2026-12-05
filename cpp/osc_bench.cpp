// Speed test for the oscillator bank (step 6 of design/oscillator_vocoder.md).
// Each oscillator is a unit phasor z rotated by w = e^{i omega} every sample;
// output_c += A_c(t) * Re(z), with A_c ramped linearly over each 96-sample
// block (2 ms frame), for 2 channels. 8 oscillators per AVX2 vector; the
// per-sample sums stay in 8-lane accumulators and are reduced once per block.
// Phasors are renormalized once per block.
//
//   g++ -O3 -march=native -o cpp/osc_bench cpp/osc_bench.cpp && cpp/osc_bench 3000
constexpr double tau = 6.283185307179586476925286766559;
#include <immintrin.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

constexpr int BLOCK = 96;

struct Bank {
    int n;                                   // multiple of 8
    std::vector<float> zr, zi, wr, wi, aL, aR, dL, dR;
    explicit Bank(int n_) : n((n_ + 7) / 8 * 8), zr(n), zi(n), wr(n), wi(n), aL(n), aR(n), dL(n), dR(n) {
        for (int j = 0; j < n; j++) {
            double f = 30.0 + 19000.0 * j / n, ph = 0.1 * j;
            zr[j] = cos(ph); zi[j] = sin(ph);
            wr[j] = cos(tau * f / 48000); wi[j] = sin(tau * f / 48000);
            aL[j] = aR[j] = 1e-3f; dL[j] = dR[j] = 1e-7f;
        }
    }
    // one 96-sample block into outL/outR (overwritten)
    void block(float* outL, float* outR) {
        alignas(32) float accL[BLOCK][8] = {}, accR[BLOCK][8] = {};
        for (int j = 0; j < n; j += 8) {
            __m256 zr8 = _mm256_loadu_ps(&zr[j]), zi8 = _mm256_loadu_ps(&zi[j]);
            __m256 wr8 = _mm256_loadu_ps(&wr[j]), wi8 = _mm256_loadu_ps(&wi[j]);
            __m256 al = _mm256_loadu_ps(&aL[j]), ar = _mm256_loadu_ps(&aR[j]);
            __m256 dl = _mm256_loadu_ps(&dL[j]), dr = _mm256_loadu_ps(&dR[j]);
            for (int t = 0; t < BLOCK; t++) {
                __m256 l = _mm256_load_ps(accL[t]), r = _mm256_load_ps(accR[t]);
                _mm256_store_ps(accL[t], _mm256_fmadd_ps(al, zr8, l));
                _mm256_store_ps(accR[t], _mm256_fmadd_ps(ar, zr8, r));
                __m256 nr = _mm256_fmsub_ps(zr8, wr8, _mm256_mul_ps(zi8, wi8));
                zi8 = _mm256_fmadd_ps(zr8, wi8, _mm256_mul_ps(zi8, wr8));
                zr8 = nr;
                al = _mm256_add_ps(al, dl); ar = _mm256_add_ps(ar, dr);
            }
            // renormalize: z *= 1.5 - 0.5 |z|^2
            __m256 m = _mm256_fmadd_ps(zr8, zr8, _mm256_mul_ps(zi8, zi8));
            __m256 g = _mm256_fnmadd_ps(_mm256_set1_ps(0.5f), m, _mm256_set1_ps(1.5f));
            _mm256_storeu_ps(&zr[j], _mm256_mul_ps(zr8, g)); _mm256_storeu_ps(&zi[j], _mm256_mul_ps(zi8, g));
            _mm256_storeu_ps(&aL[j], al); _mm256_storeu_ps(&aR[j], ar);
        }
        for (int t = 0; t < BLOCK; t++) {
            float sl = 0, sr = 0;
            for (int k = 0; k < 8; k++) { sl += accL[t][k]; sr += accR[t][k]; }
            outL[t] = sl; outR[t] = sr;
        }
    }
};

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 3000;
    Bank b(n);
    float L[BLOCK], R[BLOCK];
    int blocks = 500 * 10;                    // 10 s of audio
    for (int i = 0; i < 50; i++) b.block(L, R);   // warm-up
    auto t0 = std::chrono::steady_clock::now();
    double sink = 0;
    for (int i = 0; i < blocks; i++) { b.block(L, R); sink += L[0] + R[5]; }
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    // phase accuracy check: |z| after 10 s
    double maxdev = 0;
    for (int j = 0; j < b.n; j++) maxdev = fmax(maxdev, fabs(hypot(b.zr[j], b.zi[j]) - 1));
    printf("%6d oscillators, 2 channels: %.1f us per 2 ms block = %.1f%% of one core in real time "
           "(%.2f ns per oscillator-sample); |z| drift after 10 s: %.1e  (%g)\n",
           b.n, s / blocks * 1e6, s / 10 * 100, s / (10.0 * 48000 * b.n) * 1e9, maxdev, sink * 0);
}
