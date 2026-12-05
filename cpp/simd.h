// Vector instructions: native AVX2/FMA on x86-64; on other CPUs (Apple Silicon, ARM) the same
// _mm256_* calls are translated to NEON by SIMDe (third_party/simde, MIT licence).
// -DPIANO_FORCE_SIMDE on x86 uses SIMDe's portable code (for testing that path here).
#pragma once
#include <cmath>
#ifndef M_PI                      // not defined by Windows compilers' <cmath>
#define M_PI 3.14159265358979323846
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(PIANO_FORCE_SIMDE)
  #define PIANO_X86 1
  #include <immintrin.h>
#else
  #define PIANO_X86 0
  #ifdef PIANO_FORCE_SIMDE
    #define SIMDE_NO_NATIVE
  #endif
  #define SIMDE_ENABLE_NATIVE_ALIASES
  #include <simde/x86/avx2.h>
  #include <simde/x86/fma.h>
  #include <simde/x86/f16c.h>
#endif
#if !PIANO_X86
  #ifndef _MM_FROUND_TO_NEAREST_INT
    #define _MM_FROUND_TO_NEAREST_INT SIMDE_MM_FROUND_TO_NEAREST_INT
  #endif
  #ifndef _MM_FROUND_NO_EXC
    #define _MM_FROUND_NO_EXC SIMDE_MM_FROUND_NO_EXC
  #endif
#endif

// NEON: native on ARM; on x86 -DPIANO_TEST_NEON emulates it with SIMDe (to test the NEON kernels here)
#if defined(__ARM_NEON) || defined(__aarch64__)
  #define PIANO_NEON 1
  #include <arm_neon.h>
#elif defined(PIANO_TEST_NEON)
  #define PIANO_NEON 1
  #define SIMDE_ENABLE_NATIVE_ALIASES
  #include <simde/arm/neon.h>
#else
  #define PIANO_NEON 0
#endif
