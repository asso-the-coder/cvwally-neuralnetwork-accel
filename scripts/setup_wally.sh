#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/versions.env"
source "$SCRIPT_DIR/env.sh"
export CCACHE_DIR="$TOOLS_DIR/cache/ccache"
missing=0
for command in gcc g++ make git python3 autoconf flex bison help2man ccache; do
    command -v "$command" >/dev/null 2>&1 || missing=1
done
if ! printf '#include <zlib.h>\nint main(void) { return zlibVersion() == 0; }\n' |
    gcc -x c - -lz -o /tmp/cvw-zlib-check-$$; then missing=1; fi
rm -f /tmp/cvw-zlib-check-$$
if (( missing )); then
    echo 'Missing host dependencies. Install with:' >&2
    echo 'sudo apt-get install build-essential help2man flex bison libfl-dev ccache autoconf zlib1g-dev' >&2
    exit 1
fi
mkdir -p "$TOOLS_DIR/src" "$TOOLS_DIR/bin"
match_stamp() { [[ -f "$1" && "$(cat "$1")" == "$2" ]]; }
checkout_pin() {
    local directory=$1 url=$2 pin=$3
    if [[ ! -d "$directory/.git" ]]; then
        git clone --no-checkout "$url" "$directory"
    fi
    if ! git -C "$directory" cat-file -e "$pin^{commit}" 2>/dev/null; then
        git -C "$directory" fetch origin "$pin"
    fi
    git -C "$directory" checkout --detach "$pin"
    git -C "$directory" reset --hard "$pin"
}
# Remove the files our patch adds (listed as new files in it), so it re-applies cleanly after the reset.
# Nothing else is touched: other untracked files, generated configs and Verilator builds are kept.
clean_patched() { # <checkout> <patch>
    local file
    awk '/^diff --git /{f = $4; sub(/^b\//, "", f)} /^new file mode/{print f}' "$2" |
        while read -r file; do rm -f -- "$1/$file"; done
}
if ! match_stamp "$TOOLS_DIR/.verilator-stamp" "$VERILATOR_COMMIT" ||
    [[ ! -x "$TOOLS_DIR/verilator/bin/verilator" ]]; then
    checkout_pin "$TOOLS_DIR/src/verilator" https://github.com/verilator/verilator.git "$VERILATOR_COMMIT"
    start=$SECONDS
    (
        unset VERILATOR_ROOT
        cd "$TOOLS_DIR/src/verilator"
        autoconf
        ./configure --prefix="$TOOLS_DIR/verilator"
        make -j"${JOBS:-4}"
        make install
    )
    printf '%s\n' "$VERILATOR_COMMIT" > "$TOOLS_DIR/.verilator-stamp"
    printf 'Verilator build/install: %s seconds\n' "$((SECONDS-start))"
fi
checkout_pin "$WALLY" https://github.com/openhwgroup/cvw.git "$CVW_COMMIT"
clean_patched "$WALLY" "$SCRIPT_DIR/../src/rtl/cvw.patch"
config_dir="$WALLY/config/rv64imc_xqmac"
mkdir -p "$config_dir"
# Preserve mtime on an unchanged config so wsim can reuse the simulator.
if ! cmp -s "$SCRIPT_DIR/../src/rtl/config/rv64imc_xqmac/config.vh" "$config_dir/config.vh"; then
    cp "$SCRIPT_DIR/../src/rtl/config/rv64imc_xqmac/config.vh" "$config_dir/config.vh"
fi
# rv64imc_base: the same core without the custom instructions or hardware loops (illegal-instruction tests, synthesis baseline).
base_dir="$WALLY/config/rv64imc_base"
mkdir -p "$base_dir"
sed -e 's/^localparam logic XQMAC_SUPPORTED = 1;/localparam logic XQMAC_SUPPORTED = 0;/' \
    -e 's/^localparam logic HWLOOP_SUPPORTED = 1;/localparam logic HWLOOP_SUPPORTED = 0;/' \
    "$config_dir/config.vh" > "$base_dir/config.vh.new"
grep -q '^localparam logic XQMAC_SUPPORTED = 0;' "$base_dir/config.vh.new"
grep -q '^localparam logic HWLOOP_SUPPORTED = 0;' "$base_dir/config.vh.new"
if cmp -s "$base_dir/config.vh.new" "$base_dir/config.vh"; then rm "$base_dir/config.vh.new"
else mv "$base_dir/config.vh.new" "$base_dir/config.vh"; fi
if [[ -s "$SCRIPT_DIR/../src/rtl/cvw.patch" ]]; then
    git -C "$WALLY" apply "$SCRIPT_DIR/../src/rtl/cvw.patch"
fi
# Wally's testbench uses these tool names. Reuse the pinned xPack tools, and
# invoke its standard-library-only elf2hex with Python directly (no uv needed).
for tool in objcopy readelf nm; do
    target="$TOOLS_DIR/xpack-riscv-none-elf-gcc/bin/riscv-none-elf-$tool"
    [[ -x "$target" ]] || { echo "Missing $target; run scripts/setup_toolchain.sh" >&2; exit 1; }
    ln -sfn "$target" "$TOOLS_DIR/bin/riscv64-unknown-elf-$tool"
done
cat > "$TOOLS_DIR/bin/elf2hex" <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
exec python3 "${WALLY:?Source scripts/env.sh}/bin/elf2hex" "$@"
WRAPPER
chmod +x "$TOOLS_DIR/bin/elf2hex"
printf 'CV-Wally: %s\nVerilator: %s\n' "$CVW_COMMIT" "$VERILATOR_COMMIT"
"$TOOLS_DIR/verilator/bin/verilator" --version
