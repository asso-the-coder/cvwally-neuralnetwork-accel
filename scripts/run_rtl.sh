#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/env.sh"
export CCACHE_DIR="$TOOLS_DIR/cache/ccache"
if (( $# == 0 )); then
    echo 'Usage: [RTL_CONFIG=rv64imc_xqmac|rv64imc_base] scripts/run_rtl.sh <elf> [more elfs]' >&2
    exit 2
fi
export JOBS=${JOBS:-4}
# wsim and elf2hex use only Python's standard library; do not require uv.
# The timeout includes compilation on the first run. Subsequent runs reuse it.
status=0
for elf in "$@"; do
    [[ -f "$elf" ]] || { echo "Missing ELF: $elf" >&2; exit 2; }
    # The upstream testbench constructs shell commands without path quoting.
    elf=$(realpath "$elf")
    if [[ ! "$elf" =~ ^[a-zA-Z0-9_./+-]+$ || ! "$WALLY" =~ ^[a-zA-Z0-9_./+-]+$ ]]; then
        echo 'Wally testbench requires paths without spaces or shell metacharacters.' >&2
        exit 2
    fi
    start=$SECONDS
    result=0
    timeout -k 5s "${RTL_TIMEOUT:-1800}s" python3 "$WALLY/bin/wsim" \
        "${RTL_CONFIG:-rv64imc_xqmac}" "$elf" -s verilator -p PrintHPMCounters=1 || result=$?
    printf 'RTL wall time: %s seconds; status: %s; ELF: %s\n' "$((SECONDS-start))" "$result" "$elf"
    if (( result != 0 )); then status=$result; fi
done
exit "$status"
