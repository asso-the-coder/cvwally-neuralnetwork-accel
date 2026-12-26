#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
failed=0
pass() { printf 'PASS: %s\n' "$1"; }
fail() { printf 'FAIL: %s\n' "$1"; failed=1; }
config_list=$(python3 -c 'import sys; sys.path.insert(0, "scripts"); from configs import config_order; print("\n".join(config_order()))')
mapfile -t configs <<< "$config_list"
[[ ${#configs[@]} -gt 0 ]] || exit 1
for config in "${configs[@]}"; do
    if ! make CONFIG="$config"; then
        echo "FAIL: build $config"
        exit 1
    fi
done
SPIKE=${SPIKE:-spike}
CROSS=${CROSS:-riscv-none-elf-}
args_text=$(python3 scripts/configs.py --spike-args b0)
mapfile -t plain_args <<< "$args_text"
args_text=$(python3 scripts/configs.py --spike-args x1)
mapfile -t x1_args <<< "$args_text"
run() {
    status=0
    timeout -k 2s 30s "$SPIKE" "${plain_args[@]}" "build/b0/baremetal/$1.elf" > "build/b0/baremetal/$1.log" 2>&1 || status=$?
    cat "build/b0/baremetal/$1.log"
}
run hello
if [[ $status == 0 ]] && grep -Fxq 'hello from rv64imc' build/b0/baremetal/hello.log &&
    grep -Fxq 'int = 42' build/b0/baremetal/hello.log; then
    pass 'hello (exit 0, printf string and integer)'
else
    fail "hello (exit $status)"
fi
run exitcode
if [[ $status == 3 ]]; then pass 'exitcode (exit 3)'; else fail "exitcode (exit $status)"; fi
run illegal_fp
if [[ $status -gt 0 && $status -lt 124 ]] &&
    grep -Eq '^trap: mcause=0x0*2 mepc=0x[0-9a-f]+ mtval=0x[0-9a-f]+$' build/b0/baremetal/illegal_fp.log; then
    pass 'illegal_fp (illegal-instruction trap, nonzero exit)'
else
    fail "illegal_fp (exit $status)"
fi
for config in b1c x1 x2 x3; do
    args_text=$(python3 scripts/configs.py --spike-args "$config")
    mapfile -t kernel_args <<< "$args_text"
    if make CONFIG="$config" kernel-tests &&
        timeout -k 2s 600s "$SPIKE" "${kernel_args[@]}" "build/$config/kernel_tests.elf" > "build/$config/kernel_tests.log" 2>&1; then
        cat "build/$config/kernel_tests.log"
        pass "$config optimized kernels against TFLM reference"
    else
        cat "build/$config/kernel_tests.log" 2>/dev/null || true
        fail "$config optimized kernels against TFLM reference"
    fi
done
if python3 scripts/xqmac_golden.py && make CONFIG=x1 xqmac-tests &&
    timeout -k 2s 60s "$SPIKE" "${x1_args[@]}" build/x1/xqmac_tests.elf > build/x1/xqmac_tests.log 2>&1; then
    cat build/x1/xqmac_tests.log
    pass 'qmac8 instruction and C fallback'
else
    cat build/x1/xqmac_tests.log 2>/dev/null || true
    fail 'qmac8 instruction and C fallback'
fi
status=0
timeout -k 2s 30s "$SPIKE" "${plain_args[@]}" build/x1/xqmac_tests.elf > build/x1/xqmac_negative.log 2>&1 || status=$?
if [[ $status -gt 0 && $status -lt 124 ]] &&
    grep -Eq '^trap: mcause=0x0*2 mepc=0x[0-9a-f]+ mtval=0x[0-9a-f]+$' build/x1/xqmac_negative.log; then
    pass 'qmac8 illegal on plain RV64IMC'
else
    fail "qmac8 negative test (exit $status)"
fi
args_text=$(python3 scripts/configs.py --spike-args x2)
mapfile -t x2_args <<< "$args_text"
if python3 scripts/rqnt_golden.py && make CONFIG=x2 rqnt-tests &&
    timeout -k 2s 60s "$SPIKE" "${x2_args[@]}" build/x2/rqnt_tests.elf > build/x2/rqnt_tests.log 2>&1; then
    cat build/x2/rqnt_tests.log
    pass 'rqnt instruction and C fallback'
else
    cat build/x2/rqnt_tests.log 2>/dev/null || true
    fail 'rqnt instruction and C fallback'
fi
status=0
timeout -k 2s 30s "$SPIKE" "${plain_args[@]}" build/x2/rqnt_tests.elf > build/x2/rqnt_negative.log 2>&1 || status=$?
if [[ $status -gt 0 && $status -lt 124 ]] &&
    grep -Eq '^trap: mcause=0x0*2 mepc=0x[0-9a-f]+ mtval=0x[0-9a-f]+$' build/x2/rqnt_negative.log; then
    pass 'rqnt illegal on plain RV64IMC'
else
    fail "rqnt negative test (exit $status)"
fi
args_text=$(python3 scripts/configs.py --spike-args x3)
mapfile -t x3_args <<< "$args_text"
if make CONFIG=x3 hwloop-tests &&
    timeout -k 2s 60s "$SPIKE" "${x3_args[@]}" build/x3/hwloop_tests.elf > build/x3/hwloop_tests.log 2>&1; then
    cat build/x3/hwloop_tests.log
    pass 'lp.setup hardware loop (directed)'
else
    cat build/x3/hwloop_tests.log 2>/dev/null || true
    fail 'lp.setup hardware loop (directed)'
fi
# lp.setup must trap without Xhwlp (X2 Spike), and its reserved encodings must trap with it.
hwloop_negative=("x2:build/x3/hwloop_tests.elf")
for case in rd funct3 odd short; do
    hwloop_negative+=("x3:build/x3/baremetal/lp_setup_$case.elf")
done
make CONFIG=x3 build/x3/baremetal/lp_setup_{rd,funct3,odd,short}.elf > /dev/null
for entry in "${hwloop_negative[@]}"; do
    config=${entry%%:*} elf=${entry#*:}
    args_text=$(python3 scripts/configs.py --spike-args "$config")
    mapfile -t neg_args <<< "$args_text"
    status=0
    log=$(timeout -k 2s 30s "$SPIKE" "${neg_args[@]}" "$elf" 2>&1) || status=$?
    if [[ $status -gt 0 && $status -lt 124 ]] &&
        grep -Eq '^trap: mcause=0x0*2 mepc=0x[0-9a-f]+ mtval=0x[0-9a-f]+$' <<< "$log"; then
        pass "lp.setup illegal: $(basename "$elf") on $config"
    else
        fail "lp.setup negative test $(basename "$elf") on $config (exit $status)"
    fi
done
elfs=(build/x2/kernel_tests.elf build/x2/rqnt_tests.elf build/b0/baremetal/hello.elf build/b1c/kernel_tests.elf build/x1/kernel_tests.elf build/x1/xqmac_tests.elf)
for config in "${configs[@]}"; do
    elfs+=(build/"$config"/model_{0,1,2}.elf build/"$config"/model_prof_0.elf)
done
for elf in "${elfs[@]}"; do
    if "${CROSS}objdump" -d -M max --no-show-raw-insn "$elf" > "${elf%.elf}.dis"; then
        if python3 - "${elf%.elf}.dis" <<'PYSCAN'
import re
import sys
from pathlib import Path
instruction = re.compile(r'^\s*[0-9a-f]+:\s+(\S+)', re.MULTILINE)
forbidden = re.compile(r'^(?:f(?!ence(?:\.|$))|lr\.|sc\.|amo|v|c\.(?:fl|fs))')
mnemonics = instruction.findall(Path(sys.argv[1]).read_text())
bad = sorted({m for m in mnemonics if forbidden.match(m)})
if not mnemonics or bad:
    print('Missing instructions or forbidden mnemonics:', ', '.join(bad))
    raise SystemExit(1)
PYSCAN
        then
            pass "$elf instruction scan (no F/D/A/V/C-float)"
        else
            fail "$elf instruction scan"
        fi
    else
        fail "$elf objdump"
    fi
done
if python3 scripts/count_macs.py --check; then
    pass 'analytical model MAC count'
else
    fail 'analytical model MAC count'
fi
if python3 scripts/profile_mix.py; then
    pass 'instruction classifier'
else
    fail 'instruction classifier'
fi
for config in "${configs[@]}"; do
    model_args=()
    if [[ $config == x* ]]; then model_args+=(--all); fi
    if python3 scripts/check_model.py --config "$config" "${model_args[@]}" --output "build/$config/test_results.csv"; then
        pass "$config full model (real image, bit-exact BUILTIN_REF)"
    else
        fail "$config full model (real image)"
    fi
done
# CV-Wally RTL (Verilator): the same instruction tests, run on the hardware model. Optional: skipped when
# scripts/setup_wally.sh has not been run.
source scripts/env.sh
if [[ -x "$TOOLS_DIR/verilator/bin/verilator" && -f "$WALLY/config/rv64imc_xqmac/config.vh" ]]; then
    x2_spike_args=$(python3 scripts/configs.py --spike-args x2 | tr '\n' ' ')
    if make CONFIG=x2 TARGET=wally xqmac-tests rqnt-tests xqmac-hazards microbench \
            build/x2/wally/baremetal/custom0_funct3.elf build/x2/wally/baremetal/custom0_funct7.elf &&
        make CONFIG=b0 TARGET=wally microbench counters; then
        # Same ELF on Spike and RTL: PASS on both and identical retired instructions per measured region.
        if python3 scripts/compare_spike_rtl.py --spike-args "--isa=rv64imc_zicntr ${x2_spike_args/--isa=rv64imc /}" \
                build/x2/wally/xqmac_tests.elf build/x2/wally/rqnt_tests.elf build/x2/wally/xqmac_hazards.elf &&
            python3 scripts/compare_spike_rtl.py --require-regions \
                --spike-args "--isa=rv64imc_zicntr ${x2_spike_args/--isa=rv64imc /}" build/x2/wally/microbench.elf; then
            pass 'RTL: qmac8/rqnt vectors, hazards, microbench (Spike = RTL instret)'
        else
            fail 'RTL: qmac8/rqnt vectors, hazards, microbench'
        fi
        x3_spike_args=$(python3 scripts/configs.py --spike-args x3 | tr '\n' ' ')
        if make CONFIG=x3 TARGET=wally hwloop-tests build/x3/wally/baremetal/lp_setup_{rd,funct3,odd,short}.elf &&
            python3 scripts/compare_spike_rtl.py --require-regions \
                --spike-args "--isa=rv64imc_zicntr ${x3_spike_args/--isa=rv64imc /}" build/x3/wally/hwloop_tests.elf; then
            pass 'RTL: lp.setup hardware loop directed tests (Spike = RTL instret)'
        else
            fail 'RTL: lp.setup hardware loop directed tests'
        fi
        if python3 scripts/compare_spike_rtl.py --require-regions build/b0/wally/microbench.elf \
                build/b0/wally/baremetal/counters.elf; then
            pass 'RTL: scalar baseline (Spike = RTL instret)'
        else
            fail 'RTL: scalar baseline'
        fi
        # Verilator lint: the custom config, its base, and a stock config (defaults must stay intact).
        for lint_cfg in rv64imc_xqmac rv64imc_base rv64gc; do
            if python3 -c 'import sys; from pathlib import Path; from importlib.machinery import SourceFileLoader
lint = SourceFileLoader("lint_wally", sys.argv[1]).load_module()
sys.exit(0 if lint.lint_config(Path(sys.argv[2]), sys.argv[3]) else 1)' "$WALLY/bin/lint-wally" "$WALLY" "$lint_cfg"; then
                pass "RTL: Verilator lint ($lint_cfg)"
            else
                fail "RTL: Verilator lint ($lint_cfg)"
            fi
        done
        # Reserved custom-0 and lp.setup encodings trap; on rv64imc_base qmac8, rqnt and lp.setup trap.
        rtl_traps() { # <config> <elf>
            local log status=0
            log=$(RTL_CONFIG=$1 scripts/run_rtl.sh "$2" 2>&1) || status=$?
            [[ $status != 0 ]] && grep -Eq '^trap: mcause=0x0*2 ' <<< "$log"
        }
        for case in rv64imc_xqmac:build/x2/wally/baremetal/custom0_funct3.elf \
                    rv64imc_xqmac:build/x2/wally/baremetal/custom0_funct7.elf \
                    rv64imc_base:build/x2/wally/xqmac_tests.elf rv64imc_base:build/x2/wally/rqnt_tests.elf \
                    rv64imc_xqmac:build/x3/wally/baremetal/lp_setup_rd.elf \
                    rv64imc_xqmac:build/x3/wally/baremetal/lp_setup_funct3.elf \
                    rv64imc_xqmac:build/x3/wally/baremetal/lp_setup_odd.elf \
                    rv64imc_xqmac:build/x3/wally/baremetal/lp_setup_short.elf \
                    rv64imc_base:build/x3/wally/hwloop_tests.elf; do
            if rtl_traps "${case%%:*}" "${case#*:}"; then
                pass "RTL: illegal-instruction trap (${case%%:*}, $(basename "${case#*:}"))"
            else
                fail "RTL: illegal-instruction trap (${case%%:*}, $(basename "${case#*:}"))"
            fi
        done
    else
        fail 'RTL: build Wally-target programs'
    fi
else
    echo 'SKIP: RTL tests (run scripts/setup_wally.sh to install CV-Wally and Verilator)'
fi
exit "$failed"
