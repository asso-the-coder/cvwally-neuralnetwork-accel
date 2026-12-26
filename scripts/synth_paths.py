#!/usr/bin/env python3
"""Break down the critical path of every synthesis run (timing.rep) into results/synth_paths.csv.

Input: the same synth_reports_*.tar.gz archives as scripts/parse_synth.py. One row per run (core x target):
critical-path length, whether the path touches the hardware-loop unit or the rqnt operand logic in front of the
multiplier, the time spent in that logic (cells of the MDU outside its multiplier and divider), and the largest
single delay step with its cell and output load. Design Compiler's per-cell increment includes the estimated
delay of the wire that feeds the cell, so an implausibly large step on a lightly loaded cell is a wire estimate.

  scripts/synth_paths.py build/synth/synth_reports_*.tar.gz [--output results/synth_paths.csv]
"""
import argparse
import csv
import re
import statistics
import tarfile
from pathlib import Path

RUN = re.compile(r'_syn_rv64imc_([a-z0-9]+)_orig_\w+?nm_(\d+)_MHz_.*/reports/timing\.rep$')
CELL = re.compile(r'^\s+(\S+)/(\w+) \((\w+_RVT)\)\s+(.*)$')
NET = re.compile(r'^\s+\S+ \(net\)\s+(\d+)\s+([\d.]+)')
BIG_STEP_NS = 0.25


def parse(text):
    path = text.split('Startpoint:')[1]
    cells = []  # [instance, cell type, increment, output load]
    for line in path.splitlines():
        cell, net = CELL.match(line), NET.match(line)
        if cell and cell[2] not in ('CLK', 'D'):
            cells.append([cell[1], cell[3], float(re.findall(r'-?\d+\.\d+', cell[4])[-2]), ''])
        elif net and cells and cells[-1][3] == '':
            cells[-1][3] = float(net[2])
    worst = max(cells, key=lambda c: c[2])
    pre = [c[2] for c in cells if c[0].startswith('mdu.mdu/') and '/mul/' not in c[0] and '/div' not in c[0]]
    through = 'MulSrc' in path
    return {
        'critical_path_ns': round(float(re.search(r'data arrival time\s+([\d.]+)', path)[1]), 3),
        'cells_on_path': len(cells),
        'hwloop_on_path': 'hwloop' in path,
        'rqnt_operand_logic_on_path': through,
        'pre_multiplier_ns': round(sum(pre), 3) if through else 0.0,
        'largest_step_ns': round(worst[2], 3),
        'largest_step_cell': worst[1],
        'largest_step_load_ff': worst[3],
        'steps_over_250ps': sum(c[2] > BIG_STEP_NS for c in cells),
        'time_in_steps_over_250ps_ns': round(sum(c[2] for c in cells if c[2] > BIG_STEP_NS), 3),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('archives', nargs='+', type=Path)
    ap.add_argument('--output', type=Path, default=Path('results/synth_paths.csv'))
    args = ap.parse_args()
    rows = {}
    for archive in args.archives:
        with tarfile.open(archive) as tar:
            manifest = tar.extractfile('MANIFEST').read().decode()
            commit = re.search(r'^repo_commit=(\S+)', manifest, re.M)[1]
            for member in tar:
                run = RUN.search(member.name)
                if not run:
                    continue
                key = (run[1], int(run[2]))
                if key in rows:
                    raise SystemExit(f'duplicate run {key}')
                rows[key] = {'core': key[0], 'target_mhz': key[1],
                             **parse(tar.extractfile(member).read().decode()), 'repo_commit': commit}
    ordered = [rows[k] for k in sorted(rows)]
    if len({r['repo_commit'] for r in ordered}) != 1:
        raise SystemExit('archives come from different bundles')
    with args.output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(ordered[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(ordered)
    for core in sorted({k[0] for k in rows}):
        sel = [r for r in ordered if r['core'] == core]
        print(f"{core}: {len(sel)} runs, hwloop on {sum(r['hwloop_on_path'] for r in sel)}, "
              f"rqnt operand logic on {sum(r['rqnt_operand_logic_on_path'] for r in sel)}, "
              f"largest step {max(r['largest_step_ns'] for r in sel)} ns")
    if {'x2', 'x3'} <= {k[0] for k in rows}:
        diff = [rows['x3', m]['critical_path_ns'] - rows['x2', m]['critical_path_ns']
                for c, m in sorted(rows) if c == 'x2' and ('x3', m) in rows]
        print(f'x3 - x2 at equal targets: slower in {sum(d > 0 for d in diff)}/{len(diff)}, '
              f'median {statistics.median(diff):+.2f} ns')


if __name__ == '__main__':
    main()
