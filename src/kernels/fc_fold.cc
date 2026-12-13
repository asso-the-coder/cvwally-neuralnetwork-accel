#include "src/kernels/kernels.h"
#include <algorithm>
#include <new>
#include "tensorflow/lite/micro/kernels/fully_connected.h"
#include "tensorflow/lite/micro/kernels/internal/common.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#ifdef CVW_XQMAC
#include "src/kernels/xqmac.h"
#endif
namespace cvw {
using namespace tflite;
void FullyConnected(const FullyConnectedParams& p, const RuntimeShape&,
                    const int8_t* input, const RuntimeShape& f, const int8_t* weights,
                    const int32_t* bias, const RuntimeShape& out, int8_t* output
#ifdef CVW_RQNT
             , const uint64_t* rqnt
#endif
             ) {
#ifdef CVW_RQNT
  if (rqnt) ++rqnt_layers; else ++rqnt_scalar_layers;
#endif
  const int depth = f.Dims(f.DimensionsCount() - 1);
  const int channels = out.Dims(out.DimensionsCount() - 1);
  const int batches = out.FlatSize() / channels;
#ifdef CVW_XQMAC
  const bool packed = ((reinterpret_cast<uintptr_t>(input) |
                        reinterpret_cast<uintptr_t>(weights) | static_cast<uintptr_t>(depth)) & 7) == 0;
  if (packed) ++qmac8_layers; else ++scalar_layers;
#endif
  for (int b = 0; b < batches; ++b) {
    const int8_t* wt = weights;
    for (int k = 0; k < channels; ++k) {
      const int8_t* x = input;
      int32_t acc = 0;
#ifdef CVW_XQMAC
      int c = 0;
      if (packed) {
#ifdef CVW_HWLOOP
        if (depth >= 8) {
          acc = cvw_qmac8_hwloop(acc, &wt, &x, depth / 8);
          c = depth & ~7;
        }
#else
        for (; c + 8 <= depth; c += 8) {
          acc += cvw_qmac8(cvw_load8(wt), cvw_load8(x));
          wt += 8;
          x += 8;
        }
#endif
      }
      for (; c < depth; ++c) acc += static_cast<int32_t>(*wt++) * *x++;
#else
      for (int c = 0; c < depth; ++c) acc += static_cast<int32_t>(*wt++) * *x++;
#endif
      acc += bias[k];
#ifdef CVW_RQNT
      if (rqnt) {
        acc = cvw_rqnt(acc, rqnt[0]);
      } else
#endif
      {
        acc = tflite::MultiplyByQuantizedMultiplier(acc, p.output_multiplier, p.output_shift);
        acc += p.output_offset;
        acc = std::max(p.quantized_activation_min, std::min(p.quantized_activation_max, acc));
      }
      *output++ = static_cast<int8_t>(acc);
    }
    input += depth;
  }
}
namespace {
struct Data { OpDataFullyConnected reference; int32_t* folded;
#ifdef CVW_RQNT
  uint64_t* rqnt;
#endif
};
void* Init(TfLiteContext* ctx, const char*, size_t) {
  void* memory = ctx->AllocatePersistentBuffer(ctx, sizeof(Data));
  return memory ? new (memory) Data{} : nullptr;
}
TfLiteStatus Prepare(TfLiteContext* ctx, TfLiteNode* node) {
  // This pinned TFLM revision exposes FC Prepare through its registration.
  TF_LITE_ENSURE_OK(ctx, micro::Register_FULLY_CONNECTED().prepare(ctx, node));
  auto& d = *static_cast<Data*>(node->user_data);
  d.folded = nullptr;
  const auto* input = micro::GetEvalInput(ctx, node, 0);
  const auto* filter = micro::GetEvalInput(ctx, node, 1);
  const auto* bias = node->inputs->size > 2 ? micro::GetEvalInput(ctx, node, 2) : nullptr;
  const auto* output = micro::GetEvalOutput(ctx, node, 0);
  if (input->type != kTfLiteInt8 || filter->type != kTfLiteInt8 || output->type != kTfLiteInt8 ||
      !bias || bias->type != kTfLiteInt32 || d.reference.filter_zero_point != 0 ||
      d.reference.is_per_channel || filter->dims->size != 2) return kTfLiteOk;
  const int channels = filter->dims->data[0], depth = filter->dims->data[1];
  auto* folded = static_cast<int32_t*>(ctx->AllocatePersistentBuffer(ctx, channels * sizeof(int32_t)));
  if (folded && FoldBias(channels, depth, -d.reference.input_zero_point,
                        micro::GetTensorData<int8_t>(filter), micro::GetTensorData<int32_t>(bias), folded)) {
    d.folded = folded;
  }
#ifdef CVW_RQNT
  if (d.folded) d.rqnt = PrepareRqnt(ctx, 1, &d.reference.output_multiplier, &d.reference.output_shift,
      d.reference.output_zero_point, d.reference.output_activation_min,
      d.reference.output_activation_max);
#endif
  return kTfLiteOk;
}
TfLiteStatus Eval(TfLiteContext* ctx, TfLiteNode* node) {
  const auto& d = *static_cast<Data*>(node->user_data);
  if (!d.folded) return micro::Register_FULLY_CONNECTED().invoke(ctx, node);
  const auto* input = micro::GetEvalInput(ctx, node, 0);
  const auto* filter = micro::GetEvalInput(ctx, node, 1);
  auto* output = micro::GetEvalOutput(ctx, node, 0);
  FullyConnected(micro::FullyConnectedParamsQuantized(d.reference), micro::GetTensorShape(input),
                 micro::GetTensorData<int8_t>(input), micro::GetTensorShape(filter),
                 micro::GetTensorData<int8_t>(filter), d.folded,
                 micro::GetTensorShape(output), micro::GetTensorData<int8_t>(output)
#ifdef CVW_RQNT
          , d.rqnt
#endif
          );
  return kTfLiteOk;
}
}
TFLMRegistration RegisterFC() { return micro::RegisterOp(Init, Prepare, Eval); }
}
