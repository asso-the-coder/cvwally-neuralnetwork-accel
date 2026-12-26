#!/usr/bin/env python3
"""Run the same Wally-target ELF on Spike and on the CV-Wally RTL and check they agree.

For each ELF: both runs must succeed, report PASS and no FAIL, and every measured region
(`microbench,<region>,<n>,<instret>` and `counters,<region>,instret=N,cycles=M` lines) must retire the same number of instructions on both.
Wally builds do not wait for the host to clear tohost, so Spike's console is decoded from its
commit log (HTIF putchar stores to tohost) instead of its stdout.
Prints one CSV row per region: elf,region,n,spike_instret,rtl_instret,rtl_cycles,cpi.
"""
import argparse
import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGION = re.compile(r'^microbench,(\w+),(\d+),(\d+)$', re.M)
CYCLES = re.compile(r'^cycles,(\w+),(\d+),(\d+)$', re.M)
# counters.c reports its loop as counters,<region>,instret=N,cycles=M.
COUNTERS = re.compile(r'^counters,(\w+),instret=(\d+),cycles=(\d+)$', re.M)


def spike_console(elf, spike_args, workdir):
    trace = Path(workdir) / (Path(elf).stem + '.commits')
    run = subprocess.run(['spike', *spike_args, '-l', '--log-commits', f'--log={trace}', elf],
                         capture_output=True, text=True, timeout=600)
    nm = subprocess.check_output(['riscv-none-elf-nm', elf], text=True)
    tohost = re.search(r'^([0-9a-f]+) \w tohost$', nm, re.M)[1].lstrip('0')
    store = re.compile(r'mem 0x0*' + tohost + r' 0x([0-9a-f]+)')
    chars = []
    with trace.open() as log:
        for line in log:
            match = store.search(line)
            if match and int(match[1], 16) >> 48 == 0x101:
                chars.append(chr(int(match[1], 16) & 255))
    return run.returncode, ''.join(chars)


def regions(console):
    """Measured regions as {name: (n, instret)}; a repeated region name is an error (None)."""
    entries = [(m[0], (int(m[1]), int(m[2]))) for m in REGION.findall(console)]
    entries += [(f'counters_{m[0]}', (0, int(m[1]))) for m in COUNTERS.findall(console)]
    found = dict(entries)
    return found if len(found) == len(entries) else None


def cycle_counts(rtl_console):
    found = {m[0]: int(m[2]) for m in CYCLES.findall(rtl_console)}
    found.update({f'counters_{m[0]}': int(m[2]) for m in COUNTERS.findall(rtl_console)})
    return found


def compare_elf(elf, spike_args, workdir, require_regions=False):
    """Run one ELF on both simulators. Returns (good, rows, rtl_log); rows are per measured region."""
    spike_rc, spike = spike_console(elf, spike_args, workdir)
    rtl_run = subprocess.run([str(ROOT / 'scripts/run_rtl.sh'), elf], capture_output=True, text=True)
    rtl = rtl_run.stdout + rtl_run.stderr
    # run_rtl.sh is nonzero when the test reports failure through tohost or hangs.
    good = (spike_rc == 0 and rtl_run.returncode == 0 and 'PASS' in spike and 'PASS' in rtl
            and 'FAIL' not in spike)
    spike_regions, rtl_regions, cycles = regions(spike), regions(rtl), cycle_counts(rtl)
    if spike_regions is None or rtl_regions is None:  # a region reported twice
        good = False
        spike_regions, rtl_regions = spike_regions or {}, rtl_regions or {}
    if spike_regions.keys() != rtl_regions.keys() or (require_regions and not spike_regions):
        good = False
    rows = []
    for region, (n, instret) in spike_regions.items():
        rtl_n, rtl_instret = rtl_regions.get(region, (None, None))
        if (rtl_n, rtl_instret) != (n, instret):  # same workload size and same retired instructions
            good = False
        c = cycles.get(region)
        rows.append(dict(elf=Path(elf).as_posix(), region=region, n=n, spike_instret=instret,
                         rtl_instret=rtl_instret, rtl_cycles=c,
                         cpi=f'{c / rtl_instret:.4f}' if c and rtl_instret else ''))
    print(f'{"PASS" if good else "FAIL"}: {elf} spike_rc={spike_rc} rtl_rc={rtl_run.returncode}', flush=True)
    return good, rows, rtl


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--spike-args', default='--isa=rv64imc_zicntr',
                        help='Spike arguments (add the extension library for X configs)')
    parser.add_argument('--csv', type=Path, help='also write the rows to this CSV file')
    parser.add_argument('--require-regions', action='store_true',
                        help='fail an ELF that reports no measured region')
    parser.add_argument('elfs', nargs='+')
    args = parser.parse_args()
    rows, ok = [], True
    with tempfile.TemporaryDirectory() as workdir:
        for elf in args.elfs:
            good, elf_rows, _ = compare_elf(elf, args.spike_args.split(), workdir, args.require_regions)
            rows += elf_rows
            ok &= good
    header = ['elf', 'region', 'n', 'spike_instret', 'rtl_instret', 'rtl_cycles', 'cpi']
    writer = csv.DictWriter(sys.stdout, fieldnames=header)
    writer.writeheader()
    writer.writerows(rows)
    if args.csv:
        with args.csv.open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=header)
            writer.writeheader()
            writer.writerows(rows)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
