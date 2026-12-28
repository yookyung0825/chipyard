#include <stdint.h>
#include <stdio.h>
#include <math.h>

#define NOINLINE __attribute__((noinline))
#define UNROLL 32
// #define UNROLL 1
#define HEAD_DIM 128

static inline uint64_t rdcycle64(void) {
  uint64_t x;
  asm volatile ("rdcycle %0" : "=r"(x));
  return x;
}

static inline uint64_t rdinstret64(void) {
  uint64_t x;
  asm volatile ("rdinstret %0" : "=r"(x));
  return x;
}

static inline void compiler_barrier(void) {
  asm volatile ("" ::: "memory");
}

typedef struct { uint64_t cycles; uint64_t insts; } meas_t;
volatile int16_t g_sink;

// SW LUT
static int16_t SW_COS_LUT[HEAD_DIM/2];
static int16_t SW_SIN_LUT[HEAD_DIM/2];

static void init_sw_lut(float m) {
  for (int i = 0; i < HEAD_DIM/2; i++) {
    float theta = powf(10000.0f, -2.0f * (float)i / (float)HEAD_DIM);
    float angle = m * theta;
    float c = cosf(angle);
    float s = sinf(angle);
    SW_COS_LUT[i] = (int16_t)(c * 32767.0f);
    SW_SIN_LUT[i] = (int16_t)(s * 32767.0f);
  }
}

// ============================================================
// 1. Scalar RoPE
// ============================================================
NOINLINE meas_t bench_scalar(int iters) {
  int16_t vector[HEAD_DIM];
  for (int j = 0; j < HEAD_DIM; j++) vector[j] = (j & 1) ? -1000 : 1000;

  for (int w = 0; w < 50; w++) {
    for (int u = 0; u < UNROLL; u++) {
      for (int i = 0; i < HEAD_DIM/2; i++) {
        int16_t c = SW_COS_LUT[i];
        int16_t s = SW_SIN_LUT[i];
        int16_t x0 = vector[2*i];
        int16_t x1 = vector[2*i+1];
        int32_t y0 = ((int32_t)x0 * c - (int32_t)x1 * s) >> 15;
        int32_t y1 = ((int32_t)x1 * c + (int32_t)x0 * s) >> 15;
        vector[2*i]   = (int16_t)y0;
        vector[2*i+1] = (int16_t)y1;
      }
      compiler_barrier();
    }
  }
  uint64_t c0 = rdcycle64();
  uint64_t i0 = rdinstret64();

  for (int k = 0; k < iters; k++) {
    for (int u = 0; u < UNROLL; u++) {
      for (int i = 0; i < HEAD_DIM/2; i++) {
        int16_t c = SW_COS_LUT[i];
        int16_t s = SW_SIN_LUT[i];
        int16_t x0 = vector[2*i];
        int16_t x1 = vector[2*i+1];
        int32_t y0 = ((int32_t)x0 * c - (int32_t)x1 * s) >> 15;
        int32_t y1 = ((int32_t)x1 * c + (int32_t)x0 * s) >> 15;
        vector[2*i]   = (int16_t)y0;
        vector[2*i+1] = (int16_t)y1;
      }
      compiler_barrier();
    }
  }
  g_sink += vector[0] + vector[HEAD_DIM-1];
  uint64_t c1 = rdcycle64();
  uint64_t i1 = rdinstret64();
  return (meas_t){c1 - c0, i1 - i0};
}

// ============================================================
// 2. Standard RVV
// ============================================================
NOINLINE meas_t bench_rvv_rope(int iters) {
#if !defined(__riscv_vector)
  return (meas_t){0, 0};
#else
  int16_t vector[HEAD_DIM];
  for (int j = 0; j < HEAD_DIM; j++) vector[j] = (j & 1) ? -1000 : 1000;

  for (int w = 0; w < 20; w++) {
    for (int u = 0; u < UNROLL; u++) {
      for (int base = 0; base < (HEAD_DIM / 2); base += 8) {
        int16_t* cur_v_ptr = vector + (base * 2);
        int16_t* cur_cos_ptr = SW_COS_LUT + base;
        int16_t* cur_sin_ptr = SW_SIN_LUT + base;

        asm volatile (
          "vsetivli zero, 8, e16, m1, ta, ma\n"
          "vlseg2e16.v v0, (%0)\n"
          "vle16.v     v2, (%1)\n"
          "vle16.v     v3, (%2)\n"

          "vwmul.vv    v4,  v0, v2\n"
          "vwmul.vv    v6,  v1, v3\n"
          "vwmul.vv    v8,  v1, v2\n"
          "vwmul.vv    v10, v0, v3\n"

          "vsetivli zero, 8, e32, m2, ta, ma\n"
          "vsub.vv     v4,  v4,  v6\n"
          "vadd.vv     v8,  v8,  v10\n"

          "li          t2, 16384\n"
          "vmv.v.x     v12, t2\n"
          "vadd.vv     v4,  v4,  v12\n"
          "vadd.vv     v8,  v8,  v12\n"

          "vsetivli zero, 8, e16, m1, ta, ma\n"
          "vnclip.wi   v0,  v4,  15\n"
          "vnclip.wi   v1,  v8,  15\n"
          "vsseg2e16.v v0, (%0)\n"
          :
          : "r"(cur_v_ptr), "r"(cur_cos_ptr), "r"(cur_sin_ptr)
          : "t2", "memory",
            "v0","v1","v2","v3","v4","v6","v8","v10","v12"
        );
      }
      compiler_barrier();
    }
  }

  uint64_t c0 = rdcycle64();
  uint64_t i0 = rdinstret64();

  for (int k = 0; k < iters; k++) {
    for (int u = 0; u < UNROLL; u++) {
      for (int base = 0; base < (HEAD_DIM / 2); base += 8) {
        int16_t* cur_v_ptr = vector + (base * 2);
        int16_t* cur_cos_ptr = SW_COS_LUT + base;
        int16_t* cur_sin_ptr = SW_SIN_LUT + base;

        asm volatile (
          "vsetivli zero, 8, e16, m1, ta, ma\n"
          "vlseg2e16.v v0, (%0)\n"
          "vle16.v     v2, (%1)\n"
          "vle16.v     v3, (%2)\n"

          "vwmul.vv    v4,  v0, v2\n"
          "vwmul.vv    v6,  v1, v3\n"
          "vwmul.vv    v8,  v1, v2\n"
          "vwmul.vv    v10, v0, v3\n"

          "vsetivli zero, 8, e32, m2, ta, ma\n"
          "vsub.vv     v4,  v4,  v6\n"
          "vadd.vv     v8,  v8,  v10\n"

          "li          t2, 16384\n"
          "vmv.v.x     v12, t2\n"
          "vadd.vv     v4,  v4,  v12\n"
          "vadd.vv     v8,  v8,  v12\n"

          "vsetivli zero, 8, e16, m1, ta, ma\n"
          "vnclip.wi   v0,  v4,  15\n"
          "vnclip.wi   v1,  v8,  15\n"
          "vsseg2e16.v v0, (%0)\n"
          :
          : "r"(cur_v_ptr), "r"(cur_cos_ptr), "r"(cur_sin_ptr)
          : "t2", "memory",
            "v0","v1","v2","v3","v4","v6","v8","v10","v12"
        );
      }
      compiler_barrier();
    }
  }
  g_sink += vector[0] + vector[HEAD_DIM-1];
  uint64_t c1 = rdcycle64();
  uint64_t i1 = rdinstret64();
  return (meas_t){c1 - c0, i1 - i0};
#endif
}

// ============================================================
// 2.5 RVV Normal Computation (without SinCos)
// ============================================================
NOINLINE meas_t bench_rvv_normal(int iters) {
#if !defined(__riscv_vector)
  return (meas_t){0, 0};
#else
  int16_t vector[HEAD_DIM];
  for (int j = 0; j < HEAD_DIM; j++) vector[j] = 1000;

  for (int w = 0; w < 20; w++) {
    for (int u = 0; u < UNROLL; u++) {
      for (int base = 0; base < (HEAD_DIM / 2); base += 8) {
        int16_t* cur_v_ptr = vector + (base * 2);
        asm volatile (
          "vsetivli zero, 8, e16, m1, ta, ma\n"
          "vle16.v     v0, (%0)\n"
          "vmv.v.i     v2, 10\n"
          "vmv.v.i     v3, 15\n"

          "vwmul.vv    v4,  v0, v2\n"
          "vwmul.vv    v6,  v0, v3\n"
          "vwmul.vv    v8,  v0, v2\n"
          "vwmul.vv    v10, v0, v3\n"

          "vsetivli zero, 8, e32, m2, ta, ma\n"
          "vadd.vv     v4,  v4, v6\n"
          "vadd.vv     v8,  v8, v10\n"

          "vsetivli zero, 8, e16, m1, ta, ma\n"
          "vnclip.wi   v0,  v4,  15\n"
          "vse16.v     v0, (%0)\n"
          :
          : "r"(cur_v_ptr)
          : "memory", "v0","v1","v2","v3","v4","v6","v8","v10"
        );
      }
      compiler_barrier();
    }
  }

  uint64_t c0 = rdcycle64();
  uint64_t i0 = rdinstret64();

  for (int k = 0; k < iters; k++) {
    for (int u = 0; u < UNROLL; u++) {
      for (int base = 0; base < (HEAD_DIM / 2); base += 8) {
        int16_t* cur_v_ptr = vector + (base * 2);

        asm volatile (
          "vsetivli zero, 8, e16, m1, ta, ma\n"
          "vle16.v     v0, (%0)\n"
          "vmv.v.i     v2, 10\n"
          "vmv.v.i     v3, 15\n"

          "vwmul.vv    v4,  v0, v2\n"
          "vwmul.vv    v6,  v0, v3\n"
          "vwmul.vv    v8,  v0, v2\n"
          "vwmul.vv    v10, v0, v3\n"

          "vsetivli zero, 8, e32, m2, ta, ma\n"
          "vadd.vv     v4,  v4, v6\n"
          "vadd.vv     v8,  v8, v10\n"

          "vsetivli zero, 8, e16, m1, ta, ma\n"
          "vnclip.wi   v0,  v4,  15\n"
          "vse16.v     v0, (%0)\n"
          :
          : "r"(cur_v_ptr)
          : "memory", "v0","v1","v2","v3","v4","v6","v8","v10"
        );
      }
      compiler_barrier();
    }
  }

  g_sink += vector[0] + vector[HEAD_DIM-1];
  uint64_t c1 = rdcycle64();
  uint64_t i1 = rdinstret64();

  return (meas_t){c1 - c0, i1 - i0};
#endif
}

// ============================================================
// 3. Custom RoPE
// ============================================================
NOINLINE meas_t bench_custom(int iters) {
  int16_t vector[HEAD_DIM];
  for (int j = 0; j < HEAD_DIM; j++) vector[j] = (j % 2 == 0) ? 1000 : -1000;

  const uint16_t m = 0x0040;
  const uint32_t m_hi = ((uint32_t)m) << 16;

  // ----------------------------
  // Warmup
  // ----------------------------
  for (int w = 0; w < 100; w++) {
    for (int u = 0; u < UNROLL; u++) {

      // Set VL/SEW once per UNROLL-iteration (not per base-chunk)
      asm volatile ("vsetivli zero, 8, e16, m1, ta, ma" ::: "memory");

      // Initialize t0 = (m<<16) | base, with base=0
      asm volatile ("mv t0, %0" :: "r"(m_hi) : "t0");

      for (int base = 0; base < HEAD_DIM; base += 8) {
        int16_t *addr = &vector[base];

        asm volatile (
          "vle16.v v2, (%0)\n\t"
          ".word 0x4A21C1D7\n\t"        // custom op: uses t0 + v2 -> v3
          "vse16.v v3, (%0)\n\t"
          "addi    t0, t0, 8\n\t"       // advance base in low bits
          :
          : "r"(addr)
          : "memory", "t0", "v2", "v3"
        );
      }

      compiler_barrier();
    }
  }

  uint64_t c0 = rdcycle64();
  uint64_t i0 = rdinstret64();

  // ----------------------------
  // Measured
  // ----------------------------
  for (int k = 0; k < iters; k++) {
    for (int u = 0; u < UNROLL; u++) {

      // Keep vsetivli inside measured region (you asked), but outside base-loop
      asm volatile ("vsetivli zero, 8, e16, m1, ta, ma" ::: "memory");

      // Reset base=0 each iteration: t0 = (m<<16) | 0
      asm volatile ("mv t0, %0" :: "r"(m_hi) : "t0");

      for (int base = 0; base < HEAD_DIM; base += 8) {
        int16_t *addr = &vector[base];

        asm volatile (
          "vle16.v v2, (%0)\n\t"
          ".word 0x4A21C1D7\n\t"
          "vse16.v v3, (%0)\n\t"
          "addi    t0, t0, 8\n\t"
          :
          : "r"(addr)
          : "memory", "t0", "v2", "v3"
        );
      }

      compiler_barrier();
    }
  }

  g_sink += vector[0] + vector[HEAD_DIM-1];
  uint64_t c1 = rdcycle64();
  uint64_t i1 = rdinstret64();
  return (meas_t){c1 - c0, i1 - i0};
}

int main(void) {
  const int iters = 200;
  init_sw_lut(15.0f);

  printf("iters=%d UNROLL=%d HEAD_DIM=%d\n", iters, UNROLL, HEAD_DIM);

  meas_t ms = bench_scalar(iters);
  meas_t mv = bench_rvv_rope(iters);
  meas_t mn = bench_rvv_normal(iters);

  const double pairs_per_iter = (double)(HEAD_DIM / 2);
  const double work_pairs = (double)iters * (double)UNROLL * pairs_per_iter;

  const double cps = (double)ms.cycles / work_pairs;
  const double cpv = (mv.cycles == 0) ? 0.0 : (double)mv.cycles / work_pairs;
  const double cpn = (mn.cycles == 0) ? 0.0 : (double)mn.cycles / work_pairs;

  printf("\n[Raw Performance: Execution Time in Cycles]\n");
  printf("Scalar RoPE       : %lu\n", ms.cycles);
  printf("RVV Normal        : %lu\n", mn.cycles);
  printf("RVV RoPE          : %lu\n", mv.cycles);

  printf("\n[Cycles per RoPE pair]\n");
  printf("Scalar RoPE       = %.6f\n", cps);
  printf("RVV Normal        = %.6f\n", cpn);
  printf("RVV RoPE          = %.6f\n", cpv);

  printf("\n[Table 1 Metrics for Introduction]\n");
  if (mv.cycles > 0 && mn.cycles > 0) {
    double overhead = ((double)(mv.cycles - mn.cycles) / mn.cycles) * 100.0;
    double relative_util = ((double)mn.cycles / mv.cycles) * 100.0;

    printf("1. RoPE Overhead vs Normal: %.2f%%\n", overhead);
    printf("2. Relative MAC Utilization: %.2f%% (Normal as 100%%)\n", relative_util);
    printf("3. Speedup (RVV vs Scalar): %.2fx\n", cps / cpv);
  }
  return 0;
}
