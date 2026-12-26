#!/usr/bin/env python3
"""Summarize a scripts/synth_retime.sh archive into results/synth_retime.csv.

One row per re-timed netlist: the critical path with Design Compiler's estimated wires, the critical path of the
same netlist with zero wire delay, and the slowest path through the hardware-loop unit in both cases. The
re-timed critical path must equal the one from the original synthesis run (results/synth_paths.csv).

  scripts/parse_retime.py build/synth/retime_*.tar.gz [--output results/synth_retime.csv]
"""
import argparse
import csv
import re
import tarfile
from pathlib import Path


def arrivals(text):
    """Arrival times of the critical path and, if the core has one, the slowest path through hwloop."""
    if 'SKIPPED' in text:
        raise SystemExit('a report was skipped')
    parts = text.split('==== worst path through hwloop ====')
    return [float(re.search(r'data arrival time\s+([\d.]+)', p)[1]) for p in parts] + [''] * (2 - len(parts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('archive', type=Path)
    ap.add_argument('--paths', type=Path, default=Path('results/synth_paths.csv'))
    ap.add_argument('--output', type=Path, default=Path('results/synth_retime.csv'))
    args = ap.parse_args()
    with args.paths.open(newline='') as f:
        original = {(r['core'], int(r['target_mhz'])): r for r in csv.DictReader(f)}
    with tarfile.open(args.archive) as tar:
        files = {Path(m.name).name: tar.extractfile(m).read().decode() for m in tar if m.isfile()}
    rows = []
    for name in sorted(n for n in files if n.endswith('.with_wires.rep')):
        tag = name.split('.')[0]
        core, target = tag.split('_')[0], int(tag.split('_')[1])
        wires, loop_wires = arrivals(files[name])
        none, loop_none = arrivals(files[f'{tag}.no_wires.rep'])
        run = original[core, target]
        if abs(wires - float(run['critical_path_ns'])) > 0.006:
            raise SystemExit(f'{tag}: re-timed path {wires} differs from the original {run["critical_path_ns"]}')
        rows.append({'core': core, 'target_mhz': target, 'critical_path_ns': wires,
                     'critical_path_zero_wire_ns': none, 'hwloop_path_ns': loop_wires,
                     'hwloop_path_zero_wire_ns': loop_none,
                     'largest_step_ns': round(float(re.search(r'largest step: ([\d.]+)', files[f'{tag}.step.rep'])[1]), 3),
                     'repo_commit': run['repo_commit']})
    with args.output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
