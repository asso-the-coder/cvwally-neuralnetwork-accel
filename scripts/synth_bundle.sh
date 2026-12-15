#!/usr/bin/env bash
# Build the self-contained synthesis bundle for the school workstation (one trip).
#
#   scripts/synth_bundle.sh COURSE_DIR
#
# COURSE_DIR holds the course-provided synth.tcl and .synopsys_dc.setup (SAED32 flow); they are copied
# into the bundle, not into this repository. Output: build/synth/cvw-synth-<commit>.tar.gz containing
# the pinned CV-Wally commit with src/rtl/cvw.patch applied, three synthesis configurations, the course
# files, scripts/synth_run.sh (as run_synth.sh), scripts/parse_synth.py and a MANIFEST. The
# configurations are linted here.
#
# Memory system for synthesis: the simulation config keeps code and data in core-internal IROM/DTIM with no
# bus, but an IROM has no contents at synthesis time, so the instruction stream is constant and Design
# Compiler removes the whole datapath (nothing reaches an output port). The synthesis cores therefore use
# Wally's bus-only form (as its rv32e config): no IROM/DTIM/caches, instructions and data over the AHB
# port, memory outside the synthesized core. The pipeline and our units are unchanged; only where fetches
# and loads/stores go differs.
#
# Cores (identical except for the feature flags):
#   syn_rv64imc_base  XQMAC_SUPPORTED = 0, HWLOOP_SUPPORTED = 0   baseline (B1c runs here)
#   syn_rv64imc_x2    XQMAC_SUPPORTED = 1, HWLOOP_SUPPORTED = 0   qmac8 + rqnt (X1, X2)
#   syn_rv64imc_x3    XQMAC_SUPPORTED = 1, HWLOOP_SUPPORTED = 1   + hardware loops (X3)
set -euo pipefail

course=${1:?usage: scripts/synth_bundle.sh COURSE_DIR}
for f in synth.tcl .synopsys_dc.setup; do
    [[ -f $course/$f ]] || { echo "missing $course/$f"; exit 1; }
done
root=$(cd "$(dirname "$0")/.." && pwd)
source "$root/scripts/env.sh"
source "$root/scripts/versions.env"
repo="$TOOLS_DIR/cvw"  # the pinned clone made by scripts/setup_wally.sh (holds the pinned commit)
git -C "$repo" cat-file -e "$CVW_COMMIT^{commit}" ||
    { echo "run scripts/setup_wally.sh first (needs the pinned CV-Wally commit)"; exit 1; }

commit=$(git -C "$root" rev-parse --short HEAD)
dirty=$([[ -n $(git -C "$root" status --porcelain -- src scripts) ]] && echo true || echo false)
out="$root/build/synth"
stage="$out/stage"
rm -rf "$stage"
mkdir -p "$stage/cvw"
git -C "$repo" archive "$CVW_COMMIT" src config synthDC bin testbench | tar -x -C "$stage/cvw"
# patch, not git apply: the stage lies inside this repository's work tree.
patch -s -p1 --forward -d "$stage/cvw" < "$root/src/rtl/cvw.patch"

src_config="$root/src/rtl/config/rv64imc_xqmac/config.vh"
make_config() { # <name> <xqmac 0|1> <hwloop 0|1>
    local dir="$stage/cvw/config/$1"
    mkdir -p "$dir"
    sed -e "s/^localparam logic XQMAC_SUPPORTED = 1;/localparam logic XQMAC_SUPPORTED = $2;/" \
        -e "s/^localparam logic HWLOOP_SUPPORTED = 1;/localparam logic HWLOOP_SUPPORTED = $3;/" \
        -e "s/^localparam logic BUS_SUPPORTED = 0;/localparam logic BUS_SUPPORTED = 1;/" \
        -e "s/^localparam logic DTIM_SUPPORTED = 1;/localparam logic DTIM_SUPPORTED = 0;/" \
        -e "s/^localparam logic IROM_SUPPORTED = 1;/localparam logic IROM_SUPPORTED = 0;/" \
        -e "s/^localparam logic UNCORE_RAM_SUPPORTED = 0;/localparam logic UNCORE_RAM_SUPPORTED = 1;/" \
        "$src_config" > "$dir/config.vh"
    # Every edit must have landed, or the cores would differ in more than their flags.
    local want
    for want in "XQMAC_SUPPORTED = $2" "HWLOOP_SUPPORTED = $3" 'BUS_SUPPORTED = 1' 'DTIM_SUPPORTED = 0' \
        'IROM_SUPPORTED = 0' 'UNCORE_RAM_SUPPORTED = 1' 'ICACHE_SUPPORTED = 0' 'DCACHE_SUPPORTED = 0'; do
        grep -q "^localparam logic $want;" "$dir/config.vh" || { echo "config edit failed: $want"; exit 1; }
    done
}
make_config syn_rv64imc_base 0 0
make_config syn_rv64imc_x2 1 0
make_config syn_rv64imc_x3 1 1

cp "$course/synth.tcl" "$stage/cvw/synthDC/scripts/synth.tcl"
cp "$course/.synopsys_dc.setup" "$stage/cvw/synthDC/.synopsys_dc.setup"
cp "$root/scripts/synth_run.sh" "$stage/run_synth.sh"
cp "$root/scripts/parse_synth.py" "$stage/parse_synth.py"  # the runner checks each run's reports with it
chmod +x "$stage/run_synth.sh"
cat > "$stage/MANIFEST" <<EOF
cvw-neuralnetwork-accel synthesis bundle
repo_commit=$commit
repo_dirty=$dirty
cvw_commit=$CVW_COMMIT
cvw_patch_sha256=$(sha256sum "$root/src/rtl/cvw.patch" | cut -d' ' -f1)
config_vh_sha256=$(sha256sum "$src_config" | cut -d' ' -f1)
course_synth_tcl_sha256=$(sha256sum "$course/synth.tcl" | cut -d' ' -f1)
course_dc_setup_sha256=$(sha256sum "$course/.synopsys_dc.setup" | cut -d' ' -f1)
cores=syn_rv64imc_base syn_rv64imc_x2 syn_rv64imc_x3
created=$(date -u +%Y-%m-%dT%H:%MZ)
EOF

# Lint the three cores exactly as they will be synthesized.
for config in syn_rv64imc_base syn_rv64imc_x2 syn_rv64imc_x3; do
    python3 -c 'import sys; from pathlib import Path; from importlib.machinery import SourceFileLoader
lint = SourceFileLoader("lint_wally", sys.argv[1]).load_module()
sys.exit(0 if lint.lint_config(Path(sys.argv[2]), sys.argv[3]) else 1)' \
        "$stage/cvw/bin/lint-wally" "$stage/cvw" "$config" || { echo "lint failed: $config"; exit 1; }
    echo "lint OK: $config"
done

bundle="$out/cvw-synth-$commit.tar.gz"
tar -czf "$bundle" -C "$stage" .
echo "Bundle: $bundle ($(du -h "$bundle" | cut -f1)); repo_dirty=$dirty"
echo "On the workstation: tar xzf $(basename "$bundle") && bash run_synth.sh --site ee   (or nthucad)"
