#ifndef CVW_XQMAC_H
#define CVW_XQMAC_H
#include <stdint.h>

static inline int64_t cvw_qmac8_c(uint64_t a, uint64_t b) {
  int64_t sum = 0;
  for (unsigned i = 0; i < 8; ++i) {
    const int av = (a >> (8 * i)) & 255;
    const int bv = (b >> (8 * i)) & 255;
    sum += (av < 128 ? av : av - 256) * (bv < 128 ? bv : bv - 256);
  }
  return sum;
}

static inline int64_t cvw_qmac8(uint64_t a, uint64_t b) {
#ifdef CVW_XQMAC
  int64_t result;
  __asm__ volatile(".insn r 0x0B, 0, 0, %0, %1, %2" : "=r"(result) : "r"(a), "r"(b));
  return result;
#else
  return cvw_qmac8_c(a, b);
#endif
}

#ifdef CVW_XQMAC
// Call only after checking the layer bases and strides. memcpy avoids aliasing UB.
static inline uint64_t cvw_load8(const int8_t* ptr) {
  uint64_t value;
  __builtin_memcpy(&value, __builtin_assume_aligned(ptr, 8), sizeof(value));
  return value;
}
#ifdef __cplusplus
namespace cvw {
extern unsigned qmac8_layers, scalar_layers;
}
#endif
#endif
#ifdef __cplusplus
#include "tensorflow/lite/micro/kernels/internal/common.h"

static inline uint64_t cvw_rqnt_pack(int32_t mult, int shift, int zp, int lo, int hi) {
  return static_cast<uint32_t>(mult) | (uint64_t(uint8_t(shift)) << 32) |
         (uint64_t(uint8_t(zp)) << 40) | (uint64_t(uint8_t(lo)) << 48) |
         (uint64_t(uint8_t(hi)) << 56);
}

static inline int64_t cvw_rqnt_c(int64_t acc, uint64_t params) {
  const int32_t q = tflite::MultiplyByQuantizedMultiplier(
      static_cast<int32_t>(acc), static_cast<int32_t>(params),
      static_cast<int8_t>(params >> 32));
  // Unsigned addition makes the specified int32 wrap explicit.
  const int32_t y = static_cast<int32_t>(static_cast<uint32_t>(q) +
      static_cast<uint32_t>(static_cast<int8_t>(params >> 40)));
  const int32_t lo = static_cast<int8_t>(params >> 48);
  const int32_t hi = static_cast<int8_t>(params >> 56);
  return std::min(std::max(y, lo), hi);
}

static inline int64_t cvw_rqnt(int64_t acc, uint64_t params) {
#ifdef CVW_RQNT
  int64_t result;
  __asm__ volatile(".insn r 0x0B, 1, 0, %0, %1, %2" : "=r"(result) : "r"(acc), "r"(params));
  return result;
#else
  return cvw_rqnt_c(acc, params);
#endif
}
#endif
// Xhwlp: lp.setup t0, body_len (custom-1, I-type, funct3 = 000, rd = x0, rs1 = t0 = iteration count).
// Use inside one asm block: CVW_LP_SETUP_T0(".Lb%=", ".Le%=") ".Lb%=:" body ".Le%=:". The body
// length is the distance between the two labels; it is emitted as a raw word because .insn cannot
// take a forward label difference, so the count register is fixed to t0 (x5). Wrap the block in
// .option norelax so the length is final at assembly time.
#define CVW_LP_SETUP_T0(begin, end) ".4byte 0x0002802b | ((" end " - " begin ") << 20)\n\t"

#ifdef CVW_HWLOOP
// Hardware-loop forms of the two hottest inner loops. Each is the compiled loop body without its
// branch: the C loops they replace stay in the kernels under #ifndef CVW_HWLOOP. n must be >= 1.

// 1x1 conv / FC: acc += qmac8(w[i], x[i]) over n 8-byte groups; advances w and x by 8n bytes.
static inline int32_t cvw_qmac8_hwloop(int32_t acc, const int8_t** w, const int8_t** x, int n) {
  register uint64_t count __asm__("t0") = (uint64_t)n;
  const int8_t* pw = *w;
  const int8_t* px = *x;
  int64_t a = acc, t, u;
  __asm__ volatile(".option push\n\t.option norelax\n\t" CVW_LP_SETUP_T0(".Lb%=", ".Le%=") ".Lb%=:\n\t"
                   "ld %[t], 0(%[w])\n\tld %[u], 0(%[x])\n\t.insn r 0x0B, 0, 0, %[t], %[t], %[u]\n\t"
                   "addw %[a], %[a], %[t]\n\taddi %[w], %[w], 8\n\taddi %[x], %[x], 8\n"
                   ".Le%=:\n\t.option pop"
                   : [a] "+r"(a), [w] "+r"(pw), [x] "+r"(px), [t] "=&r"(t), [u] "=&r"(u)
                   : "r"(count) : "memory");
  *w = pw;
  *x = px;
  return (int32_t)a;
}

// Depthwise taps along one filter row: acc += w[i*stride] * (x[i*stride] + offset) for i < n.
static inline int32_t cvw_dw_taps_hwloop(int32_t acc, const int8_t* w, const int8_t* x, long stride,
                                         int32_t offset, int n) {
  register uint64_t count __asm__("t0") = (uint64_t)n;
  int64_t a = acc, t, u;
  __asm__ volatile(".option push\n\t.option norelax\n\t" CVW_LP_SETUP_T0(".Lb%=", ".Le%=") ".Lb%=:\n\t"
                   "lb %[t], 0(%[x])\n\tlb %[u], 0(%[w])\n\taddw %[t], %[t], %[off]\n\t"
                   "mulw %[t], %[t], %[u]\n\taddw %[a], %[a], %[t]\n\tadd %[x], %[x], %[s]\n\t"
                   "add %[w], %[w], %[s]\n"
                   ".Le%=:\n\t.option pop"
                   : [a] "+r"(a), [w] "+r"(w), [x] "+r"(x), [t] "=&r"(t), [u] "=&r"(u)
                   : [off] "r"(offset), [s] "r"(stride), "r"(count) : "memory");
  return (int32_t)a;
}
#endif

#endif
