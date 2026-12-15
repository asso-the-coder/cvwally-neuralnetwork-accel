#!/usr/bin/env bash
# Run on the school workstation, from the unpacked synthesis bundle (see scripts/synth_bundle.sh).
# Synthesizes the three cores with Design Compiler + SAED32 at each target frequency and packs the
# reports into one tarball to copy back and parse with scripts/parse_synth.py.
#
#   ./run_synth.sh --site ee|nthucad [--freqs "150 250 400 600 900"] [--jobs 3] [--cores "base x2 x3"]
#
# Prerequisites (course setup): SAED32 set and dc_shell-xg-t on PATH (source your ~/.tcshrc settings,
# then start bash). Python 3.6+. Safe to rerun: each run gets its own directory under cvw/synthDC/runs
# (named by core, frequency and start time).
set -euo pipefail

usage() { sed -n '2,8p' "$0"; exit 2; }
site='' freqs='150 250 400 600 900' jobs=3 cores='base x2 x3'
while (( $# )); do
    case $1 in
        --site) site=$2; shift 2 ;;
        --freqs) freqs=$2; shift 2 ;;
        --jobs) jobs=$2; shift 2 ;;
        --cores) cores=$2; shift 2 ;;
        *) usage ;;
    esac
done
[[ $site == ee || $site == nthucad ]] || usage
here=$(cd "$(dirname "$0")" && pwd)
export WALLY="$here/cvw"
[[ -n ${SAED32:-} && -d $SAED32 ]] || { echo 'SAED32 is not set (course setup step 3)'; exit 1; }
command -v dc_shell-xg-t > /dev/null || { echo 'dc_shell-xg-t is not on PATH (course setup step 3)'; exit 1; }

# Course flow adjustments (tutorial section 4), applied idempotently to the bundled copies.
python3 - "$WALLY/synthDC" "$site" <<'PY'
import sys
from pathlib import Path
synth, site = Path(sys.argv[1]), sys.argv[2]

# 1. .synopsys_dc.setup: exactly one of the EE / NTHUCAD library blocks is active.
setup = synth / '.synopsys_dc.setup'
out, block = [], None
for line in setup.read_text().splitlines():
    if 'following is for EE Workstation' in line:
        block = 'ee'
    elif 'NTHUCAD uncomment these' in line:
        block = 'nthucad'
    elif line.strip().startswith('# ----'):
        block = None
    elif block and line.strip():
        body = line.lstrip()
        if body.startswith('# '):  # (no str.removeprefix: workstation Python may be 3.6)
            body = body[2:].lstrip()
        if body.startswith('set '):
            indent = line[:len(line) - len(line.lstrip())]
            line = indent + (body if block == site else '# ' + body)
    out.append(line)
setup.write_text('\n'.join(out) + '\n')

# 2. Makefile: topographical mode for saed32psyn as well as tsmc28psyn.
make = synth / 'Makefile'
text = make.read_text()
# Idempotent: undo a previous run's pipefail prefix first, then apply both edits from the stock form.
text = text.replace('\tset -o pipefail; dc_shell-xg-t', '\tdc_shell-xg-t')
old = 'ifeq ($(TECH), tsmc28psyn)\n\tdc_shell-xg-t -64bit -topographical_mode'
new = 'ifneq ($(filter $(TECH),tsmc28psyn saed32psyn),)\n\tdc_shell-xg-t -64bit -topographical_mode'
if old in text:
    text = text.replace(old, new)
elif new not in text:
    sys.exit('synthDC/Makefile: rundc target not recognized')
# rundc pipes dc_shell through tee; pipefail (rundc only: other targets rely on "| true") keeps DC's
# exit status. make is run with SHELL=/bin/bash below.
text = text.replace('\tdc_shell-xg-t -64bit', '\tset -o pipefail; dc_shell-xg-t -64bit')
if text.count('\tset -o pipefail; dc_shell-xg-t -64bit') != 2:
    sys.exit('synthDC/Makefile: rundc recipe lines not recognized')
make.write_text(text)

# 3. wrapperGen.py: read and write the HDL as UTF-8 regardless of the workstation locale.
gen = synth / 'scripts/wrapperGen.py'
text = gen.read_text(encoding='utf-8')
text = text.replace('with open(fin_path) as fin:', 'with open(fin_path, encoding="utf-8") as fin:')
text = text.replace('with open(wrapperPath, "w") as fout:', 'with open(wrapperPath, "w", encoding="utf-8") as fout:')
gen.write_text(text, encoding='utf-8')

# 4. synth.tcl: keep the added units as their own blocks so area.rep lists their area. They are a
# few hundred cells each, so keeping their boundary costs essentially nothing in QoR.
tcl = synth / 'scripts/synth.tcl'
lines = tcl.read_text().splitlines()
hook = '# cvw-accel: keep qmac8 / rqntpost / hwloop hierarchy for per-unit area'
# Drop a hook left by an earlier version of this script (rerun in an already unpacked bundle), then
# insert the current one: the hook lines are exactly the marker line and lines mentioning keep_cells.
lines = [l for l in lines if l != hook and 'keep_cells' not in l]
if True:
    anchors = [i for i, l in enumerate(lines) if l.strip() == 'if { $maxopt == 1 } {']
    compile_at = [i for i, l in enumerate(lines) if 'compile_ultra' in l and not l.lstrip().startswith('#')]
    at = max(i for i in anchors if i < compile_at[0])
    lines[at:at] = [hook,
                    # by design name: instance names carry generate-block prefixes (bpred.hwlp.hwloop)
                    'set keep_cells [get_cells -hierarchical -quiet -filter '
                    '{ref_name =~ qmac8* || ref_name =~ rqntpost* || ref_name =~ hwloop*}]',
                    'if {[sizeof_collection $keep_cells] > 0} { set_ungroup $keep_cells false }',
                    'echo "cvw-accel: kept hierarchy of [sizeof_collection $keep_cells] unit cells"']
    tcl.write_text('\n'.join(lines) + '\n')
PY

cd "$WALLY/synthDC"
# Every invocation gets its own id: it names this invocation's log directory, its DC run directories
# (through TITLE) and its archive, so a rerun never mixes with or picks up an earlier attempt.
inv=$(date +%Y%m%d%H%M%S)_$$
title="accel${inv}"
logs="$here/logs_$inv"
mkdir -p "$logs"
status="$logs/status.txt"
: > "$status"
pids=() names=()
finish() {
    local i
    for i in "${!pids[@]}"; do
        if wait "${pids[$i]}"; then echo "OK   ${names[$i]}" | tee -a "$status"
        else echo "FAIL ${names[$i]} ($(tail -n 1 "$logs/${names[$i]}.log"))" | tee -a "$status"; fi
    done
    pids=() names=()
}
# One synthesis. A run is OK only if make (and through pipefail, DC) succeeded, DC printed no Error:/Fatal:
# line, and this run's reports parse with the same code that will parse them at home
# (parse_synth.py --check-run: clk timing group, total cell area, both power totals with units).
run_one() { # <core> <freq> <log>
    local rc=0 dirs dir problem=''
    make SHELL=/bin/bash synth DESIGN=wallypipelinedcore CONFIG="syn_rv64imc_$1" TECH=saed32psyn FREQ="$2" \
        MAXOPT=0 USESRAM=0 SAIFPOWER=0 TITLE="$title" > "$3" 2>&1 || rc=$?
    dirs=$(find runs -maxdepth 1 -type d -name "wallypipelinedcore_syn_rv64imc_$1_orig_*_$2_MHz_*_${title}_*")
    dir=$dirs
    if (( rc )); then problem="make exited $rc"
    elif [[ -z $dirs || $(wc -l <<< "$dirs") != 1 ]]; then problem='run directory not found (or not unique)'
    elif grep -qE '^(Error|Fatal)' "$3"; then problem="DC reported: $(grep -m1 -E '^(Error|Fatal)' "$3")"
    elif ! python3 "$here/parse_synth.py" --check-run "$dir" >> "$3" 2>&1; then
        problem="reports do not parse ($(tail -n 1 "$3"))"
    fi
    if [[ -n $problem ]]; then echo "RUN CHECK FAILED: $problem" >> "$3"; return 1; fi
    echo "RUN CHECK OK: $dir" >> "$3"
}
for freq in $freqs; do
    for core in $cores; do
        name="syn_rv64imc_${core}_${freq}MHz"
        run_one "$core" "$freq" "$logs/$name.log" &
        pids+=("$!") names+=("$name")
        echo "started $name"
        if (( ${#pids[@]} >= jobs )); then finish; fi
    done
done
finish

# Only this invocation's runs (reports and DC transcript) go into the archive.
archive="$here/synth_reports_${site}_${inv}.tar.gz"
tar -czf "$archive" -C "$here" MANIFEST "logs_$inv" \
    $(cd "$here" && find cvw/synthDC/runs -maxdepth 2 \( -name reports -o -name '*.out' \) -path "*_${title}_*")
echo "Reports: $archive"
echo "Copy it back and run: python3 scripts/parse_synth.py $(basename "$archive")"
if grep -q FAIL "$status"; then
    echo 'Some runs failed (see the status above and their logs). The archive still holds every report.'
    exit 1
fi
