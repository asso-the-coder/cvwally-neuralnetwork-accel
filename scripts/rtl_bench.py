#!/usr/bin/env python3
"""Measure the kernel benchmark and microbenchmarks on CV-Wally RTL for each configuration.

Every row comes from an ELF that ran on both Spike and the RTL in this invocation, reported PASS on
both (kernel output bit-exact with the layer's real LiteRT output), and retired the same number of
instructions on both; otherwise the script fails and writes nothing.
Writes results/rtl_kernels.csv, results/rtl_microbench.csv and results/plots/rtl_kernel_cycles.png.
"""
import argparse
import csv
import re
import subprocess
import tempfile

from compare_spike_rtl import compare_elf
from configs import git_state, spike_args
from get_model import ROOT, pins

EVENTS = re.compile(r'^events,(\w+),branches=(\d+),mispredicts=(\d+)$', re.M)


def rtl_spike_args(config):
    # Wally builds read the cycle/event counters, which Spike exposes only with Zicntr.
    return ['--isa=rv64imc_zicntr' if a == '--isa=rv64imc' else a for a in spike_args(config)]


def provenance(config):
    commit, dirty = git_state()
    p = pins()
    config_vh = ROOT / 'src/rtl/config/rv64imc_xqmac/config.vh'
    patch = ROOT / 'src/rtl/cvw.patch'
    import hashlib
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ''
    return dict(git_commit=commit, git_dirty=dirty, gcc_pin=p['XPACK_VERSION'], spike_pin=p['SPIKE_COMMIT'],
                cvw_pin=p['CVW_COMMIT'], verilator_pin=p['VERILATOR_COMMIT'], wally_config='rv64imc_xqmac',
                config_vh_sha256=digest(config_vh), cvw_patch_sha256=digest(patch),
                spike_args=' '.join(rtl_spike_args(config)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--configs', nargs='+', default=['b1c', 'x1', 'x2', 'x3'])
    args = parser.parse_args()
    kernel_rows, micro_rows = [], []
    with tempfile.TemporaryDirectory() as workdir:
        for config in args.configs:
            subprocess.run(['make', f'CONFIG={config}', 'TARGET=wally', 'kernel-bench', 'microbench'],
                           cwd=ROOT, check=True)
            meta = provenance(config)
            for target, rows in [('kernel_bench', kernel_rows), ('microbench', micro_rows)]:
                elf = ROOT / f'build/{config}/wally/{target}.elf'
                good, regions, rtl_log = compare_elf(str(elf), rtl_spike_args(config), workdir, require_regions=True)
                (ROOT / f'build/{config}/wally/{target}_rtl.log').write_text(rtl_log)
                if not good:
                    raise SystemExit(f'{config} {target}: Spike/RTL check failed (see build/{config}/wally/)')
                events = {m[0]: (int(m[1]), int(m[2])) for m in EVENTS.findall(rtl_log)}
                for r in regions:
                    row = dict(config=config, region=r['region'], n=r['n'], instret=r['rtl_instret'],
                               cycles=r['rtl_cycles'], cpi=r['cpi'])
                    if target == 'kernel_bench':
                        branches, mispredicts = events.get(r['region'], ('', ''))
                        row.update(macs=r['n'], mac_per_cycle=f'{r["n"] / r["rtl_cycles"]:.4f}',
                                   instr_per_mac=f'{r["rtl_instret"] / r["n"]:.4f}',
                                   branches=branches, mispredicts=mispredicts)
                        del row['n']
                    rows.append({**row, **meta})
    base = {r['region']: r['cycles'] for r in kernel_rows if r['config'] == args.configs[0]}
    for r in kernel_rows:
        r['speedup_vs_' + args.configs[0]] = f'{base[r["region"]] / r["cycles"]:.3f}'
    for name, rows in [('rtl_kernels', kernel_rows), ('rtl_microbench', micro_rows)]:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with (ROOT / f'results/{name}.csv').open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    plot(kernel_rows, args.configs[0])
    for r in kernel_rows:
        print(f'{r["config"]:4} {r["region"]}: cycles={r["cycles"]} instret={r["instret"]} cpi={r["cpi"]} '
              f'speedup={r["speedup_vs_" + args.configs[0]]} mispredicts={r["mispredicts"]}')


def plot(rows, base):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5), layout='constrained')
    configs = [r['config'].upper() for r in rows]
    cycles = [r['cycles'] / 1e6 for r in rows]
    bars = ax.bar(configs, cycles, color='#4C72B0')
    for bar, r in zip(bars, rows):
        ax.annotate(f'{r["speedup_vs_" + base]}x\nCPI {float(r["cpi"]):.2f}',
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    ha='center', va='bottom', fontsize=9)
    ax.set_ylabel('cycles (millions)')
    ax.set_title(f'{rows[0]["region"]} slice on CV-Wally RTL ({rows[0]["macs"]:,} MACs)')
    ax.margins(y=0.2)
    out = ROOT / 'results/plots/rtl_kernel_cycles.png'
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
