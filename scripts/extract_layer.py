#!/usr/bin/env python3
"""Extract a slice of one real 1x1 CONV_2D layer for the bare-metal kernel benchmark.

Runs the pinned model on the fixed photograph input with LiteRT reference kernels, keeps the
layer's real input activation, weights, bias and quantization, and writes them plus the layer's
real output (the expected result) as a C header. Requantization parameters are derived the way
TFLM does it (double-precision effective scale, QuantizeMultiplier), then checked: an independent
integer model of the kernel must reproduce LiteRT's output bytes exactly, or nothing is written.
"""
import argparse
import math
from pathlib import Path

import numpy as np
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter, OpResolverType

from get_model import ROOT
from rqnt_golden import pack, rqnt


def quantize_multiplier(scale):
    """TFLM QuantizeMultiplier: Q31 mantissa (round half away from zero) and exponent."""
    if scale == 0.0:
        return 0, 0
    q, shift = math.frexp(scale)
    q_fixed = int(math.copysign(math.floor(abs(q) * (1 << 31) + 0.5), q))
    if q_fixed == 1 << 31:
        q_fixed //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    return q_fixed, shift


def activation_range(fused, scale, zero_point):
    """TFLM CalculateActivationRangeQuantized for int8 outputs."""
    lo, hi = -128, 127
    def quantize(f):  # zero_point + TfLiteRound(f / scale), float division, half away from zero
        q = np.float32(f) / np.float32(scale)
        return zero_point + int(math.copysign(math.floor(abs(float(q)) + 0.5), float(q)))
    if fused == schema.ActivationFunctionType.RELU:
        lo = max(lo, quantize(0.0))
    elif fused == schema.ActivationFunctionType.RELU6:
        lo, hi = max(lo, quantize(0.0)), min(hi, quantize(6.0))
    elif fused == schema.ActivationFunctionType.RELU_N1_TO_1:
        lo, hi = max(lo, quantize(-1.0)), min(hi, quantize(1.0))
    elif fused != schema.ActivationFunctionType.NONE:
        raise ValueError(f'unsupported fused activation {fused}')
    return lo, hi


def c_array(ctype, name, values, align=8):
    body = ', '.join(str(int(v)) for v in values)
    return f'alignas({align}) static const {ctype} {name}[{len(values)}] = {{{body}}};\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--op', type=int, default=32, help='operator index of a 1x1 CONV_2D')
    parser.add_argument('--pixels', type=int, default=4, help='output pixels in the slice')
    parser.add_argument('--output', type=Path, default=ROOT / 'build/kernel_bench/layer.h')
    args = parser.parse_args()

    model_path = ROOT / 'build/model/efficientnet-lite0-int8.tflite'
    it = Interpreter(model_path=str(model_path), experimental_op_resolver_type=OpResolverType.BUILTIN_REF,
                     num_threads=1, experimental_preserve_all_tensors=True)
    it.allocate_tensors()
    source = it.get_input_details()[0]
    it.set_tensor(source['index'], np.load(ROOT / 'build/model/input_0.npy')[np.newaxis])
    it.invoke()

    op = it._get_ops_details()[args.op]
    model = schema.ModelT.InitFromObj(schema.Model.GetRootAsModel(model_path.read_bytes(), 0))
    options = model.subgraphs[0].operators[args.op].builtinOptions
    tensors = {t['index']: t for t in it.get_tensor_details()}
    t_in, t_w, t_b, t_out = (tensors[i] for i in (*op['inputs'][:3], op['outputs'][0]))
    w = it.get_tensor(t_w['index'])
    if op['op_name'] != 'CONV_2D' or w.shape[1:3] != (1, 1) or (options.strideH, options.strideW) != (1, 1):
        raise ValueError(f'op {args.op} is not a stride-1 1x1 CONV_2D')
    channels, depth = w.shape[0], w.shape[3]
    w = w.reshape(channels, depth).astype(np.int64)
    bias = it.get_tensor(t_b['index']).astype(np.int64)
    x = it.get_tensor(t_in['index']).reshape(-1, depth)[:args.pixels].astype(np.int64)
    expected = it.get_tensor(t_out['index']).reshape(-1, channels)[:args.pixels]

    in_scale = float(t_in['quantization_parameters']['scales'][0])
    in_zp = int(t_in['quantization_parameters']['zero_points'][0])
    out_scale = float(t_out['quantization_parameters']['scales'][0])
    out_zp = int(t_out['quantization_parameters']['zero_points'][0])
    w_scales = t_w['quantization_parameters']['scales'].astype(np.float32)
    mult, shift = zip(*(quantize_multiplier(float(np.float32(in_scale)) * float(s) / float(np.float32(out_scale)))
                        for s in w_scales))
    lo, hi = activation_range(options.fusedActivationFunction, np.float32(out_scale), out_zp)

    # Input offset folded into the bias, as the optimized kernels do at Prepare.
    folded = bias + (-in_zp) * w.sum(axis=1)
    assert np.all(np.abs(folded) < 2**31)
    params = [pack(m, s, out_zp, lo, hi) for m, s in zip(mult, shift)]
    acc = x @ w.T + folded
    model_out = np.array([[rqnt(int(a), p) for a, p in zip(row, params)] for row in acc], dtype=np.int8)
    if not np.array_equal(model_out, expected):
        raise SystemExit(f'integer model does not reproduce LiteRT output for op {args.op}')

    macs = args.pixels * channels * depth
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w') as h:
        h.write(f'// Generated by scripts/extract_layer.py: op {args.op} (1x1 CONV_2D), '
                f'{args.pixels} output pixels of {t_out["shape"].tolist()}, input_0 (photograph).\n')
        h.write('#pragma once\n#include <stdint.h>\n')
        h.write(f'static const int kOp = {args.op}, kPixels = {args.pixels}, kDepth = {depth}, '
                f'kChannels = {channels};\n')
        h.write(f'static const long kMacs = {macs};\n')
        h.write(f'static const int32_t kInputOffset = {-in_zp}, kOutputOffset = {out_zp}, '
                f'kActMin = {lo}, kActMax = {hi};\n')
        h.write(c_array('int8_t', 'kInput', x.flatten()))
        h.write(c_array('int8_t', 'kWeights', w.flatten()))
        h.write(c_array('int32_t', 'kBias', bias))
        h.write(c_array('int32_t', 'kMultiplier', mult))
        h.write(c_array('int32_t', 'kShift', shift))
        h.write(c_array('int8_t', 'kExpected', expected.flatten()))
    print(f'op={args.op} depth={depth} channels={channels} pixels={args.pixels} macs={macs} '
          f'act=[{lo},{hi}] verified against LiteRT -> {args.output.resolve().relative_to(ROOT)}')


if __name__ == '__main__':
    main()
