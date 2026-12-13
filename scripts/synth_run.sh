#!/usr/bin/env bash
# Run on the school workstation, from the unpacked synthesis bundle (see scripts/synth_bundle.sh).
# Synthesizes the three cores with Design Compiler + SAED32 at each target frequency and packs the
# reports into one tarball to copy back and parse with scripts/parse_synth.py.
#
#   ./run_synth.sh --site ee|nthucad [--freqs "400 700 1000 1300"] [--jobs 3] [--cores "base x2 x3"]
#
# Prerequisites (course setup): SAED32 set and dc_shell-xg-t on PATH (source your ~/.tcshrc settings,
# then start bash). Python 3.6+. Safe to rerun: each run gets its own directory under cvw/synthDC/runs
# (named by core, frequency and start time).
set -euo pipefail

usage() { sed -n '2,8p' "$0"; exit 2; }
site='' freqs='400 700 1000 1300' jobs=3 cores='base x2 x3'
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
old = 'ifeq ($(TECH), tsmc28psyn)\n\tdc_shell-xg-t -64bit -topographical_mode'
new = 'ifneq ($(filter $(TECH),tsmc28psyn saed32psyn),)\n\tdc_shell-xg-t -64bit -topographical_mode'
if old in text:
    make.write_text(text.replace(old, new))
elif new not in text:
    sys.exit('synthDC/Makefile: rundc target not recognized')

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
if hook not in lines:
    anchors = [i for i, l in enumerate(lines) if l.strip() == 'if { $maxopt == 1 } {']
    compile_at = [i for i, l in enumerate(lines) if 'compile_ultra' in l and not l.lstrip().startswith('#')]
    at = max(i for i in anchors if i < compile_at[0])
    lines[at:at] = [hook,
                    'set keep_cells [get_cells -hierarchical -quiet {qmac8 rqntpost hwloop}]',
                    'if {[sizeof_collection $keep_cells] > 0} { set_ungroup $keep_cells false }']
    tcl.write_text('\n'.join(lines) + '\n')
PY

cd "$WALLY/synthDC"
mkdir -p "$here/logs"
status="$here/logs/status.txt"
: > "$status"
pids=() names=()
finish() {
    local i
    for i in "${!pids[@]}"; do
        if wait "${pids[$i]}"; then echo "OK   ${names[$i]}" | tee -a "$status"
        else echo "FAIL ${names[$i]} (logs/${names[$i]}.log)" | tee -a "$status"; fi
    done
    pids=() names=()
}
# One synthesis. The Makefile pipes dc_shell through tee and DC can exit 0 after errors, so success is
# judged by the reports: this run's directory must hold qor.rep and an area.rep with a total cell area.
run_one() { # <core> <freq> <log>
    local marker dir
    marker=$(mktemp "$here/logs/.start.XXXXXX")
    make synth DESIGN=wallypipelinedcore CONFIG="syn_rv64imc_$1" TECH=saed32psyn FREQ="$2" \
        MAXOPT=0 USESRAM=0 SAIFPOWER=0 TITLE=accel > "$3" 2>&1 || true
    dir=$(find runs -maxdepth 1 -type d -newer "$marker" \
        -name "wallypipelinedcore_syn_rv64imc_$1_orig_*_$2_MHz_*_accel_*" | sort | tail -n 1)
    rm -f "$marker"
    [[ -n $dir && -s $dir/reports/qor.rep ]] && grep -q 'Total cell area' "$dir/reports/area.rep" 2>/dev/null
}
for freq in $freqs; do
    for core in $cores; do
        name="syn_rv64imc_${core}_${freq}MHz"
        run_one "$core" "$freq" "$here/logs/$name.log" &
        pids+=("$!") names+=("$name")
        echo "started $name"
        if (( ${#pids[@]} >= jobs )); then finish; fi
    done
done
finish

archive="$here/synth_reports_${site}_$(date +%Y%m%d-%H%M).tar.gz"
tar -czf "$archive" -C "$here" MANIFEST logs \
    $(cd "$here" && find cvw/synthDC/runs -maxdepth 2 \( -name reports -o -name '*.out' \) -path '*_accel_*')
echo "Reports: $archive"
echo "Copy it back and run: python3 scripts/parse_synth.py $(basename "$archive")"
grep -q FAIL "$status" && { echo 'Some runs failed (see logs/status.txt).'; exit 1; } || true
