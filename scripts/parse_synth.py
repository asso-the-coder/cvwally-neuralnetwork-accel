#!/usr/bin/env python3
"""Parse the workstation synthesis reports (scripts/synth_run.sh) into results/synth*.csv and a plot.

Input: one or more synth_reports_*.tar.gz from the workstation (or their unpacked directories), all built
from the same bundle (same repo and cvw commits) and covering different target frequencies. The workstation
runner also calls `parse_synth.py --check-run RUN_DIR` on each finished run, so a run is only marked OK
there if it parses here (that mode must stay Python 3.6 compatible: no matplotlib, no newer syntax). For every run
(core x target frequency) it reads Design Compiler's qor.rep, area.rep and power.rep:
  - timing: clock period, worst slack, critical-path length and its start/end registers;
    Fmax estimate = 1000 / (period - slack)
  - area: total cell area and the area of the added units (qmac8, rqntpost, hwloop) and the main blocks
  - power: dynamic and leakage (DC estimate, default switching activity), converted to mW / uW;
    informational only, left empty if the report format is not recognized
Writes results/synth.csv (one row per run) and results/synth_summary.csv (one row per core):
  area compared at the lowest (most relaxed) target that every core meets, where no core is upsized to
  chase timing; area at the highest common met target is reported alongside. Fmax is the best estimate
  over all of a core's runs: Design Compiler's achieved critical path varies a lot from one target to
  the next once timing is not met, so a single run is a poor estimate and the shortest path it reached
  is the one the core can run at. A failed, incomplete or duplicated run stops the script unless
  --allow-partial is given.
"""
import argparse
import csv
import re
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = re.compile(r'_syn_rv64imc_(?P<core>[a-z0-9]+)_orig_saed32psynnm_(?P<mhz>\d+)_MHz_')
UNITS = {'qmac8': 'qmac8', 'rqntpost': 'rqntpost', 'hwloop': 'hwloop',
         'ifu': 'ifu', 'ieu': 'ieu', 'mdu': 'mdu', 'lsu': 'lsu', 'priv': 'priv'}
CORES = ['base', 'x2', 'x3']


def number(pattern, text, required=True):
    m = re.search(pattern, text, re.M)
    if not m:
        if required:
            raise ValueError(f'missing {pattern!r}')
        return None
    return float(m.group(1))


POWER_UNITS = {'pW': 1e-12, 'nW': 1e-9, 'uW': 1e-6, 'mW': 1e-3, 'W': 1.0}


def power(pattern, text, unit):
    """A DC power total in the requested unit, whatever unit the report uses."""
    m = re.search(pattern + r'\s*=\s*([0-9.eE+-]+)\s*(pW|nW|uW|mW|W)\b', text, re.M)
    if not m:
        raise ValueError(f'missing or unrecognized {pattern!r} in power.rep')
    return float(m.group(1)) * POWER_UNITS[m.group(2)] / POWER_UNITS[unit]


def power_totals(text):
    """(dynamic mW, leakage uW) of the top design, or ('', '') if the report has neither known form.

    Older DC prints summary lines (Total Dynamic Power = ..., Cell Leakage Power = ...); newer DC
    (report_power -hierarchy) prints a table whose first row is the top design, in the units it states
    (Dynamic Power Units = 1uW, Leakage Power Units = 1pW). Power is informational here (default
    switching activity, no SAIF), so an unrecognized report does not fail a run."""
    try:
        return (round(power(r'Total Dynamic Power', text, 'mW'), 6),
                round(power(r'Cell Leakage Power', text, 'uW'), 6))
    except ValueError:
        pass
    dyn_unit = re.search(r'Dynamic Power Units\s*=\s*([0-9.]+)\s*(pW|nW|uW|mW|W)\b', text)
    leak_unit = re.search(r'Leakage Power Units\s*=\s*([0-9.]+)\s*(pW|nW|uW|mW|W)\b', text)
    header = re.search(r'^Hierarchy\s+Power\s+Power\s+Power\s+Power\s+%\s*$\n-+\n(.*)$', text, re.M)
    if not (dyn_unit and leak_unit and header):
        return '', ''
    fields = header.group(1).split()
    try:
        switch, internal, leak = (float(v) for v in fields[-5:-2])
    except ValueError:
        return '', ''
    dyn_scale = float(dyn_unit.group(1)) * POWER_UNITS[dyn_unit.group(2)]
    leak_scale = float(leak_unit.group(1)) * POWER_UNITS[leak_unit.group(2)]
    return (round((switch + internal) * dyn_scale / POWER_UNITS['mW'], 6),
            round(leak * leak_scale / POWER_UNITS['uW'], 6))


def clock_group(qor):
    """The report_qor block of the 'clk' path group (the core clock)."""
    blocks = re.split(r"^\s*Timing Path Group '", qor, flags=re.M)[1:]
    for block in blocks:
        if block.startswith("clk'"):
            return block
    raise ValueError("no Timing Path Group 'clk' in qor.rep")


def unit_areas(area_rep):
    """Absolute total area of each kept hierarchy cell, by its instance name.

    DC prefixes instances inside generate blocks with the block names (ifu/bpred.hwlp.hwloop,
    mdu.mdu), so the name is the last dot-separated part of the last path component."""
    areas = {}
    for line in area_rep.splitlines():
        m = re.match(r'^(\S+)\s+([0-9]+\.?[0-9]*)\s+([0-9]+\.?[0-9]*)\s', line)
        if not m:
            continue
        leaf = m.group(1).split('/')[-1].split('.')[-1]
        if leaf in UNITS and leaf not in areas:  # the outermost instance with that name
            areas[leaf] = float(m.group(2))
    return areas


def capture_fraction(timing_rep, period):
    """Fraction of the clock period the reported critical path has: 1 for rise-to-rise, 0.5 when it is
    captured on the falling edge (Wally's register file writes on negedge clk). 1 if not recognized."""
    edges = re.findall(r'^\s*clock clk \((rise|fall) edge\)\s+(-?[0-9.]+)', timing_rep, re.M)
    if len(edges) < 2 or period <= 0:
        return 1.0, ''
    window = float(edges[1][1]) - float(edges[0][1])
    return (round(window / period, 3) if window > 0 else 1.0), '{}-{}'.format(edges[0][0], edges[1][0])


MIN_NONCOMB_UM2 = 10000.0  # the 31 x 64-bit register file alone is ~13,000 um2 of flops in SAED32


def sanity(row):
    """Reasons this run cannot be a complete core (a stripped datapath once synthesized to ~8,000 um2)."""
    problems = []
    if row['noncombinational_area_um2'] < MIN_NONCOMB_UM2:
        problems.append('only {:.0f} um2 of sequential cells: datapath optimized away'.format(
            row['noncombinational_area_um2']))
    wanted = {'base': (), 'x2': ('qmac8', 'rqntpost'), 'x3': ('qmac8', 'rqntpost', 'hwloop')}[row['core']]
    for unit in wanted:
        if not row[unit + '_area_um2']:
            problems.append('{} area is zero in {}'.format(unit, row['core']))
    return problems


def path_ends(timing_rep):
    """Start and end register of the reported critical path ('' if timing.rep has none)."""
    start = re.search(r'^\s*Startpoint:\s+(\S+)', timing_rep, re.M)
    end = re.search(r'^\s*Endpoint:\s+(\S+)', timing_rep, re.M)
    return (start.group(1) if start else ''), (end.group(1) if end else '')


def parse_run(run, manifest):
    m = RUN_DIR.search(run.name)
    if not m:
        raise ValueError('not a synthesis run directory: {}'.format(run.name))
    reports = run / 'reports'
    qor = (reports / 'qor.rep').read_text()
    area = (reports / 'area.rep').read_text()
    power_rep = (reports / 'power.rep').read_text()
    dyn_mw, leak_uw = power_totals(power_rep)
    timing_file = reports / 'timing.rep'
    timing_rep = timing_file.read_text() if timing_file.exists() else ''
    clk = clock_group(qor)
    period = number(r'Critical Path Clk Period:\s+(-?[0-9.]+)', clk)
    slack = number(r'Critical Path Slack:\s+(-?[0-9.]+)', clk)
    fraction, edges = capture_fraction(timing_rep, period)
    start, end = path_ends(timing_rep)
    # The critical path has fraction * period; it needs (fraction * period - slack), so the period at
    # which it just closes is period - slack / fraction (half-cycle paths count their slack twice).
    row = dict(core=m['core'], target_mhz=int(m['mhz']), period_ns=period, wns_ns=min(slack, 0.0),
               slack_ns=slack, critical_path_ns=number(r'Critical Path Length:\s+(-?[0-9.]+)', clk),
               critical_path_edges=edges, critical_path_start=start, critical_path_end=end, met=slack >= 0,
               fmax_est_mhz=round(1000.0 / (period - slack / fraction), 1),
               cell_area_um2=number(r'^\s*Total cell area:\s+([0-9.]+)', area),
               combinational_area_um2=number(r'^\s*Combinational area:\s+([0-9.]+)', area),
               noncombinational_area_um2=number(r'^\s*Noncombinational area:\s+([0-9.]+)', area),
               dynamic_power_mw=dyn_mw, leakage_power_uw=leak_uw)
    units = unit_areas(area)
    for unit in UNITS:
        row[f'{unit}_area_um2'] = units.get(unit, 0.0 if unit in ('qmac8', 'rqntpost', 'hwloop') else '')
    row.update(run_dir=run.name, **manifest)
    return row


def summarize(rows):
    common = [f for f in sorted({r['target_mhz'] for r in rows})
              if all(any(r['core'] == c and r['target_mhz'] == f and r['met'] for r in rows) for c in CORES)]
    targets = sorted({r['target_mhz'] for r in rows})
    if not common:
        print('WARNING: no target is met by every core; area compared at the lowest target, '
              'which some cores miss (area_ref_met = False)')
        # the lowest target every core has a run at (with --allow-partial a core may lack some)
        present = [f for f in targets if all(any(r['core'] == c and r['target_mhz'] == f for r in rows)
                                             for c in CORES)]
        if not present:
            raise ValueError('no target frequency has a run for every core')
        common = [present[0]]
    ref_mhz, tight_mhz = common[0], common[-1]
    summary, base = [], None
    for core in CORES:
        runs = [r for r in rows if r['core'] == core]
        at_ref = next(r for r in runs if r['target_mhz'] == ref_mhz)
        best = max(runs, key=lambda r: r['fmax_est_mhz'])
        at_tight = next(r for r in runs if r['target_mhz'] == tight_mhz)
        s = dict(core=core, area_ref_mhz=ref_mhz, area_ref_met=at_ref['met'],
                 cell_area_um2=at_ref['cell_area_um2'],
                 area_tight_mhz=tight_mhz, cell_area_tight_um2=at_tight['cell_area_um2'],
                 qmac8_area_um2=at_ref['qmac8_area_um2'], rqntpost_area_um2=at_ref['rqntpost_area_um2'],
                 hwloop_area_um2=at_ref['hwloop_area_um2'],
                 max_met_mhz=max((r['target_mhz'] for r in runs if r['met']), default=''),
                 fmax_est_mhz=best['fmax_est_mhz'], fmax_from_target_mhz=best['target_mhz'],
                 cell_area_at_fmax_um2=best['cell_area_um2'],
                 critical_path_ns=best['critical_path_ns'], critical_path_start=best['critical_path_start'],
                 critical_path_end=best['critical_path_end'],
                 dynamic_power_mw_at_ref=at_ref['dynamic_power_mw'],
                 leakage_power_uw_at_ref=at_ref['leakage_power_uw'])
        if base is None:
            base = s
        s['area_vs_base_pct'] = round(100.0 * (s['cell_area_um2'] / base['cell_area_um2'] - 1), 2)
        s['fmax_vs_base_pct'] = round(100.0 * (s['fmax_est_mhz'] / base['fmax_est_mhz'] - 1), 2)
        summary.append(s)
    return summary


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = {'base': 'Baseline', 'x2': '+ qmac8, rqnt', 'x3': '+ hw loops'}
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    names = [labels[s['core']] for s in summary]
    for ax, key, unit, title in [
            (left, 'cell_area_um2', 'cell area (um$^2$)', f'Area at {summary[0]["area_ref_mhz"]} MHz'),
            (right, 'fmax_est_mhz', 'MHz', 'Fmax estimate (best run)')]:
        bars = ax.bar(names, [s[key] for s in summary], color='#4C72B0')
        for bar, s in zip(bars, summary):
            pct = s['area_vs_base_pct' if key == 'cell_area_um2' else 'fmax_vs_base_pct']
            ax.annotate(f'{pct:+.1f}%' if s['core'] != 'base' else '', (bar.get_x() + bar.get_width() / 2,
                        bar.get_height()), ha='center', va='bottom', fontsize=9)
        ax.set_ylabel(unit)
        ax.set_title(title)
        ax.margins(y=0.15)
    fig.suptitle('CV-Wally rv64imc cores, Design Compiler, SAED32 (RVT, TT)')
    fig.savefig(out, dpi=150)
    plt.close(fig)


def safe_extract(tar, dest):
    """Extract regular files and directories only, all inside dest (Python 3.10+, no tar filters)."""
    root = dest.resolve()
    for member in tar.getmembers():
        target = (dest / member.name).resolve()
        if root != target and root not in target.parents:
            raise SystemExit(f'unsafe path in archive: {member.name}')
        if not (member.isfile() or member.isdir()):
            raise SystemExit(f'unexpected member type in archive: {member.name}')
    tar.extractall(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('reports', type=Path, nargs='*',
                        help='synth_reports_*.tar.gz archives or their unpacked directories (same bundle)')
    parser.add_argument('--check-run', type=Path, metavar='RUN_DIR',
                        help='only check that one DC run directory parses (used on the workstation)')
    parser.add_argument('--allow-partial', action='store_true', help='parse what exists despite failed runs')
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    if args.check_run:
        try:
            row = parse_run(args.check_run, {})
        except (OSError, ValueError, TypeError) as e:
            raise SystemExit('report check failed: {}'.format(e))
        problems = sanity(row)
        if problems:
            raise SystemExit('report check failed: ' + '; '.join(problems))
        print('report check OK: {core} {target_mhz} MHz slack={slack_ns} ns area={cell_area_um2}'.format(**row))
        return
    if not args.reports:
        parser.error('reports is required')
    rows, design = [], None
    with tempfile.TemporaryDirectory() as tmp:
        for index, top in enumerate(args.reports):
            if top.is_file():
                with tarfile.open(top) as tar:
                    dest = Path(tmp) / str(index)
                    dest.mkdir()
                    safe_extract(tar, dest)
                top = dest
            full = dict(line.split('=', 1) for line in (top / 'MANIFEST').read_text().splitlines() if '=' in line)
            manifest = {k: full[k] for k in ('repo_commit', 'repo_dirty', 'cvw_commit', 'cvw_patch_sha256')}
            # Runs from different bundles are different designs or flows (configs, course scripts);
            # only the target frequencies may differ between archives.
            bundle = {k: v for k, v in full.items() if k != 'created'}
            if design is None:
                design = bundle
            elif bundle != design:
                changed = sorted(k for k in set(bundle) | set(design) if bundle.get(k) != design.get(k))
                raise SystemExit(f'{args.reports[index]} was built from another bundle (differs in {changed})')
            statuses = list(top.glob('logs_*/status.txt'))
            if len(statuses) != 1:
                raise SystemExit(f'expected one logs_*/status.txt in {args.reports[index]}, found {len(statuses)}')
            status = statuses[0].read_text()
            if 'FAIL' in status and not args.allow_partial:
                raise SystemExit(f'workstation reported failed runs in {args.reports[index]}:\n' + status)
            runs = sorted(p.parent for p in top.glob('cvw/synthDC/runs/*/reports')
                          if RUN_DIR.search(p.parent.name))
            if not runs:
                raise SystemExit(f'no synthesis runs in {args.reports[index]}')
            # Every run the workstation reported OK must be in the archive, or a whole target could
            # vanish without a missing-run error (expected targets come from the parsed runs).
            reported = {(m.group(1), int(m.group(2))) for m in
                        re.finditer(r'^OK\s+syn_rv64imc_([a-z0-9]+)_(\d+)MHz\s*$', status, re.M)}
            archived = {(m['core'], int(m['mhz'])) for m in (RUN_DIR.search(r.name) for r in runs)}
            if reported - archived and not args.allow_partial:
                raise SystemExit(f'runs reported OK but missing from {args.reports[index]}: '
                                 f'{sorted(reported - archived)}')
            for run in runs:
                try:
                    row = parse_run(run, manifest)
                    problems = sanity(row)
                    if problems:
                        raise ValueError('; '.join(problems))
                    rows.append(row)
                except (OSError, ValueError) as e:
                    if not args.allow_partial:
                        raise SystemExit(f'{run.name}: {e}')
                    print(f'skipped {run.name}: {e}')
    if not rows:
        raise SystemExit('no synthesis runs found')
    pairs = [(r['core'], r['target_mhz']) for r in rows]
    duplicates = sorted({p for p in pairs if pairs.count(p) > 1})
    if duplicates:
        raise SystemExit(f'more than one run for {duplicates}; the archives overlap or mix attempts')
    rows.sort(key=lambda r: (CORES.index(r['core']), r['target_mhz']))
    expected = {(c, f) for c in CORES for f in {r['target_mhz'] for r in rows}}
    missing = expected - {(r['core'], r['target_mhz']) for r in rows}
    if missing and not args.allow_partial:
        raise SystemExit(f'missing runs: {sorted(missing)}')
    summary = summarize(rows)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / 'plots').mkdir(exist_ok=True)
    write_csv(args.results / 'synth.csv', rows)
    write_csv(args.results / 'synth_summary.csv', summary)
    plot(summary, args.results / 'plots/synth_area_fmax.png')
    for s in summary:
        print(f"{s['core']:5} area@{s['area_ref_mhz']}MHz={s['cell_area_um2']:.0f}um2 ({s['area_vs_base_pct']:+.2f}%) "
              f"fmax~{s['fmax_est_mhz']}MHz@{s['fmax_from_target_mhz']} ({s['fmax_vs_base_pct']:+.2f}%) "
              f"qmac8={s['qmac8_area_um2']} "
              f"rqntpost={s['rqntpost_area_um2']} hwloop={s['hwloop_area_um2']}")


if __name__ == '__main__':
    main()
