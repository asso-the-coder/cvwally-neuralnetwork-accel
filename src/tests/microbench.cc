#include <cstdio>
#include "src/kernels/xqmac.h"
#include "src/runtime/instret.h"
// Spike builds (the midterm microbenchmark) need the extension. Wally RTL builds also run without it,
// to time the scalar baseline on the hardware model; there every region also reports cycles.
#if !defined(CVW_XQMAC) && !defined(CVW_TARGET_WALLY)
#error "Microbenchmark requires CVW_XQMAC"
#endif
#if defined(CVW_RQNT) || defined(CVW_TARGET_WALLY)
#define CVW_SCALAR_REQUANT 1
#endif
#ifdef CVW_TARGET_WALLY
static inline uint64_t read_cycle() {
  uint64_t value;
  __asm__ volatile("rdcycle %0" : "=r"(value) : : "memory");
  return value;
}
#define CYCLE(v) const uint64_t v = read_cycle()
#else
#define CYCLE(v)
#endif
namespace {
alignas(16) int8_t weights[1280], input[1280];
__attribute__((noinline)) int32_t Scalar(const int8_t* wt, const int8_t* x, int depth) {
  int32_t acc = 0;
  for (int c = 0; c < depth; ++c) acc += static_cast<int32_t>(*wt++) * *x++;
  return acc;
}
#ifdef CVW_XQMAC
__attribute__((noinline)) int32_t Packed(const int8_t* wt, const int8_t* x, int depth) {
  int32_t acc = 0;
  int c = 0;
  for (; c + 8 <= depth; c += 8) {
    acc += cvw_qmac8(cvw_load8(wt), cvw_load8(x));
    wt += 8;
    x += 8;
  }
  for (; c < depth; ++c) acc += static_cast<int32_t>(*wt++) * *x++;
  return acc;
}
#endif
#ifdef CVW_SCALAR_REQUANT
int32_t accumulators[1280], multipliers[1280], shifts[1280];
uint64_t params[1280];
int8_t scalar_outputs[1280], rqnt_outputs[1280];
__attribute__((noinline)) void ScalarRequant(int count, int zp, int lo, int hi) {
  for (int i = 0; i < count; ++i) {
    int32_t value = tflite::MultiplyByQuantizedMultiplier(accumulators[i], multipliers[i], shifts[i]);
    value += zp;
    value = std::max(lo, std::min(hi, value));
    scalar_outputs[i] = static_cast<int8_t>(value);
  }
}
#ifdef CVW_RQNT
__attribute__((noinline)) void PackedRequant(int count) {
  for (int i = 0; i < count; ++i)
    rqnt_outputs[i] = static_cast<int8_t>(cvw_rqnt(accumulators[i], params[i]));
}
#endif
#endif

}
int main() {
  uint32_t seed = 0x514d4143;
  for (int i = 0; i < 1280; ++i) {
    seed = seed * 1664525u + 1013904223u;
    weights[i] = static_cast<int8_t>(static_cast<int>(seed >> 24) - 128);
    seed = seed * 1664525u + 1013904223u;
    input[i] = static_cast<int8_t>(static_cast<int>(seed >> 24) - 128);
  }
  CYCLE(ca);
  const uint64_t a = read_instret();
  const int32_t scalar = Scalar(weights, input, 1280);
  // Keep the returned value inside the measured region even under optimization.
  __asm__ volatile("" : : "r"(scalar) : "memory");
  const uint64_t b = read_instret();
  CYCLE(cb);
#ifdef CVW_XQMAC
  CYCLE(cc);
  const uint64_t c = read_instret();
  const int32_t packed = Packed(weights, input, 1280);
  __asm__ volatile("" : : "r"(packed) : "memory");
  const uint64_t d = read_instret();
  CYCLE(cd);
#ifdef CVW_XQMAC
  if (scalar != packed) { std::printf("FAIL: microbench results differ\n"); return 1; }
#endif
  std::printf("microbench,scalar,1280,%lu\nmicrobench,qmac8,1280,%lu\n",
              static_cast<unsigned long>(b-a), static_cast<unsigned long>(d-c));
#ifdef CVW_TARGET_WALLY
  std::printf("cycles,qmac8,1280,%lu\n", static_cast<unsigned long>(cd-cc));
#endif
#else
  std::printf("microbench,scalar,1280,%lu\n", static_cast<unsigned long>(b-a));
#endif
#ifdef CVW_TARGET_WALLY
  std::printf("cycles,scalar,1280,%lu\n", static_cast<unsigned long>(cb-ca));
  // Independent check of the scalar loop on the RTL: the pure-C model of qmac8, 8 lanes at a time.
  int32_t reference = 0;
  for (int i = 0; i < 1280; i += 8) {
    uint64_t w, x;
    __builtin_memcpy(&w, weights + i, sizeof(w));
    __builtin_memcpy(&x, input + i, sizeof(x));
    reference += static_cast<int32_t>(cvw_qmac8_c(w, x));
  }
  if (scalar != reference) { std::printf("FAIL: scalar microbench\n"); return 1; }
#endif
  std::printf("PASS: microbench result=%d\n", scalar);
#ifdef CVW_SCALAR_REQUANT
  for (int i = 0; i < 1280; ++i) {
    seed = seed * 1664525u + 1013904223u;
    accumulators[i] = static_cast<int32_t>(seed % 65537) - 32768;
    multipliers[i] = 0x40000000 + (seed & 0x3fffffff);
    shifts[i] = -2 - (i % 7);
    params[i] = cvw_rqnt_pack(multipliers[i], shifts[i], -7, -128, 127);
  }
  CYCLE(ce);
  const uint64_t e = read_instret();
  ScalarRequant(1280, -7, -128, 127);
  const uint64_t f = read_instret();
  CYCLE(cf);
#ifdef CVW_RQNT
  CYCLE(cg);
  const uint64_t g = read_instret();
  PackedRequant(1280);
  const uint64_t h = read_instret();
  CYCLE(ch);
  for (int i = 0; i < 1280; ++i) {
    if (scalar_outputs[i] != rqnt_outputs[i]) {
      std::printf("FAIL: requant microbench index=%d\n", i);
      return 1;
    }
  }
  std::printf("microbench,requant_scalar,1280,%lu\nmicrobench,rqnt,1280,%lu\n",
              static_cast<unsigned long>(f-e), static_cast<unsigned long>(h-g));
#ifdef CVW_TARGET_WALLY
  std::printf("cycles,rqnt,1280,%lu\n", static_cast<unsigned long>(ch-cg));
#endif
#else
  std::printf("microbench,requant_scalar,1280,%lu\n", static_cast<unsigned long>(f-e));
#endif
#ifdef CVW_TARGET_WALLY
  std::printf("cycles,requant_scalar,1280,%lu\n", static_cast<unsigned long>(cf-ce));
  for (int i = 0; i < 1280; ++i) {
    if (scalar_outputs[i] != cvw_rqnt_c(accumulators[i], params[i])) {
      std::printf("FAIL: scalar requant index=%d\n", i);
      return 1;
    }
  }
#endif
  std::printf("PASS: requant microbench\n");
#endif
  return 0;
}
