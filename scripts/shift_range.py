#!/usr/bin/env python3
"""Count the requantization shifts the model needs, per layer type, into results/shift_range.csv.

Each output channel is scaled by s_in * s_w / s_out = M * 2^shift with 0.5 <= M < 1 (TFLM's decomposition).
A positive shift is a left shift, which rqnt reserves.
"""
import csv
import math
from collections import defaultdict

from ai_edge_litert.interpreter import Interpreter
from get_model import ROOT

OPS = ('CONV_2D', 'DEPTHWISE_CONV_2D', 'FULLY_CONNECTED')


def shift(scale):
    mantissa, exponent = math.frexp(scale)
    return exponent + (math.floor(mantissa * 2**31 + 0.5) == 2**31)  # TFLM: a mantissa that rounds to 1 becomes 0.5


def main():
    model = next((ROOT / 'build/model').glob('*.tflite'))
    interpreter = Interpreter(model_path=str(model))
    scales = {t['index']: t['quantization_parameters']['scales'] for t in interpreter.get_tensor_details()}
    shifts = defaultdict(list)
    for op in interpreter._get_ops_details():
        if op['op_name'] in OPS:
            data, weights = (scales[i] for i in op['inputs'][:2])
            out = scales[op['outputs'][0]]
            shifts[op['op_name']] += [shift(float(data[0]) * float(w) / float(out[0])) for w in weights]
    with (ROOT / 'results/shift_range.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['op', 'scales', 'min_shift', 'max_shift', 'left_shifts'])
        for op in OPS:
            writer.writerow([op, len(shifts[op]), min(shifts[op]), max(shifts[op]), sum(s > 0 for s in shifts[op])])
    print((ROOT / 'results/shift_range.csv').read_text())


if __name__ == '__main__':
    main()
