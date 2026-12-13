// Kernel benchmark: a slice of one real EfficientNet-Lite0 1x1 convolution (scripts/extract_layer.py),
// run through the production kernel (cvw::Conv1x1) exactly as the model calls it, timed around the
// kernel call only. Output bytes are compared to the layer's real output from LiteRT.
#include <cstdio>
#include "build/kernel_bench/layer.h"
#include "src/kernels/kernels.h"
#include "src/runtime/instret.h"
#ifdef CVW_RQNT
#include "src/kernels/xqmac.h"
#endif
#ifndef CVW_OFFSET_FOLD
#error "kernel_bench measures the folded-offset kernel (configs b1c and later)"
#endif

namespace {
alignas(8) int8_t output[kPixels * kChannels];
int32_t folded[kChannels];
#ifdef CVW_RQNT
uint64_t rqnt_table[kChannels];
#endif

#ifdef CVW_TARGET_WALLY
// Cycles only exist on the RTL; Spike runs use plain rv64imc (no Zicntr) and count instructions only.
inline uint64_t ReadCycle() {
  uint64_t v;
  __asm__ volatile("rdcycle %0" : "=r"(v) : : "memory");
  return v;
}
// Wally rv64imc_xqmac event counters: mhpmcounter3 = branches, mhpmcounter6 = branch mispredictions.
inline uint64_t ReadBranches() {
  uint64_t v;
  __asm__ volatile("csrr %0, mhpmcounter3" : "=r"(v) : : "memory");
  return v;
}
inline uint64_t ReadMispredicts() {
  uint64_t v;
  __asm__ volatile("csrr %0, mhpmcounter6" : "=r"(v) : : "memory");
  return v;
}
#endif
}  // namespace

int main() {
  // One-time setup, outside the measured region (the model does this in Prepare).
  if (!cvw::FoldBias(kChannels, kDepth, kInputOffset, kWeights, kBias, folded)) {
    std::printf("FAIL: bias fold out of range\n");
    return 1;
  }
#ifdef CVW_RQNT
  if (!cvw::RqntFieldsFit(kChannels, kMultiplier, kShift, kOutputOffset, kActMin, kActMax)) {
    std::printf("FAIL: rqnt fields out of range\n");
    return 1;
  }
  for (int k = 0; k < kChannels; ++k)
    rqnt_table[k] = cvw_rqnt_pack(kMultiplier[k], kShift[k], kOutputOffset, kActMin, kActMax);
#endif
  tflite::ConvParams p{};
  p.input_offset = kInputOffset;
  p.output_offset = kOutputOffset;
  p.quantized_activation_min = kActMin;
  p.quantized_activation_max = kActMax;
  const int32_t in_dims[] = {1, 1, kPixels, kDepth}, filter_dims[] = {kChannels, 1, 1, kDepth},
                out_dims[] = {1, 1, kPixels, kChannels};
  const tflite::RuntimeShape in(4, in_dims), filter(4, filter_dims), out(4, out_dims);

#ifdef CVW_TARGET_WALLY
  // Wally's event counters 3+ count only while their mhpmevent selector is nonzero.
  __asm__ volatile("csrw mhpmevent3, %0\n\tcsrw mhpmevent6, %0" : : "r"(1) : "memory");
  const uint64_t b0 = ReadBranches(), m0 = ReadMispredicts();
#endif
  // Counter reads hug the call: the cycle window is the instret window plus the two instret reads
  // (a few cycles out of hundreds of thousands).
#ifdef CVW_TARGET_WALLY
  const uint64_t c0 = ReadCycle();
#endif
  const uint64_t i0 = read_instret();
  cvw::Conv1x1(p, kMultiplier, kShift, in, kInput, filter, kWeights, folded, out, output
#ifdef CVW_RQNT
               , rqnt_table
#endif
               );
  const uint64_t i1 = read_instret();
#ifdef CVW_TARGET_WALLY
  const uint64_t c1 = ReadCycle(), b1 = ReadBranches(), m1 = ReadMispredicts();
#endif

  for (int i = 0; i < kPixels * kChannels; ++i) {
    if (output[i] != kExpected[i]) {
      std::printf("FAIL: conv1x1 op%d output index=%d actual=%d expected=%d\n", kOp, i, output[i],
                  kExpected[i]);
      return 1;
    }
  }
  // Same line format as the microbenchmark, so scripts/compare_spike_rtl.py checks this region too.
  std::printf("microbench,conv1x1_op%d,%ld,%lu\n", kOp, kMacs, static_cast<unsigned long>(i1 - i0));
#ifdef CVW_TARGET_WALLY
  std::printf("cycles,conv1x1_op%d,%ld,%lu\n", kOp, kMacs, static_cast<unsigned long>(c1 - c0));
  std::printf("events,conv1x1_op%d,branches=%lu,mispredicts=%lu\n", kOp,
              static_cast<unsigned long>(b1 - b0), static_cast<unsigned long>(m1 - m0));
#endif
  std::printf("PASS: conv1x1 op%d bit-exact (%d outputs)\n", kOp, kPixels * kChannels);
  return 0;
}
