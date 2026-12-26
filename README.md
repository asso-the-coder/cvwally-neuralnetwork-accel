# Quantized Neural-Network Acceleration on RV64IMC (CV-Wally)

Architectural extensions for accelerating INT8 (W8A8) neural-network inference on a bare-metal
RV64IMC RISC-V processor. They are evaluated at the ISA level on Spike (full model), implemented in the
CV-Wally RTL (cycles on a real layer), and synthesized with Design Compiler and SAED32 (area, Fmax).

**Workload:** EfficientNet-Lite0 INT8 (unmodified), TFLite Micro, bare-metal, no OS, no FP.
**Extensions:**
- `qmac8`: 8-lane INT8 dot product (Xqmac)
- `rqnt`: one-instruction requantization (Xqmac)
- `lp.setup`: zero-overhead hardware loop (Xhwlp)

**Headlines:**
- **Spike, full model.** Retired instructions go from 23.76 G to 1.035 G with `qmac8` + `rqnt` (**22.95× fewer**)
  and to 0.940 G with hardware loops (**25.29×**), bit-exact with the LiteRT reference interpreter.
- **CV-Wally RTL, real 1×1 conv layer.** **7.06× fewer cycles** with `qmac8` + `rqnt` and **9.17×** with hardware
  loops, against the best scalar RV64IMC code.
- **Synthesis (SAED32).** Execution time (cycles / Fmax) improves **6.29×** (`qmac8` + `rqnt`) and **8.24×** (with
  hardware loops), for **+9.0%** and **+13.2%** core area, i.e. **5.77×** and **7.28× speedup per area** (area of
  the netlist that reached that Fmax). A first version with a left shifter in `rqnt` reached only 6.22× and 6.28×.

| Document | Contents |
|---|---|
| [Slides](#slides) | Final and midterm presentations |
| [DESIGN.md](DESIGN.md) | Design decisions, alternatives considered, and why |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Methodology, bottleneck analysis, results |
| [docs/isa_xqmac.md](docs/isa_xqmac.md) | `qmac8` / `rqnt` encodings and exact semantics |
| [AI_USAGE.md](AI_USAGE.md) | Use of AI tools in this project |

## Repository layout

| Path | Contents |
|---|---|
| `src/runtime/` | Bare-metal runtime: `crt0.S`, linker script, HTIF console/exit, `rdinstret` helpers |
| `src/app/` | TFLite Micro application (op resolver, static arena, per-operator profiler) |
| `src/kernels/` | Optimized kernels (1×1 conv, FC, depthwise) and `xqmac.h` (instruction wrappers + C fallbacks) |
| `src/spike_ext/` | Spike extension libraries: Xqmac (`qmac8`, `rqnt`) and Xhwlp (`lp.setup`), plus a Spike core patch for hardware loops |
| `src/rtl/` | CV-Wally changes: `cvw.patch` (new units `qmac8.sv`, `rqntpost.sv`, `hwloop.sv` and their pipeline hooks) and the `rv64imc_xqmac` configuration |
| `src/tests/` | Bare-metal runtime tests, instruction tests, kernel tests, microbenchmarks |
| `scripts/` | Toolchain setup, model download/re-pack, golden models, test and benchmark drivers, analysis |
| `experiments/` | Build configurations B0, B1a, B1b, B1c, X1, X2, X3 (`order.txt` = run order) |
| `results/` | Generated CSVs, summaries and plots (never edited by hand) |

## Quick start

Linux x86_64. Everything is pinned in `scripts/versions.env` (GCC, Spike commit, TFLM commit,
model URL + SHA256).

1. **Toolchain.** Pinned xPack RISC-V GCC, Spike built from a pinned commit, the Xqmac extension
   library (`libxqmac.so`) and the Python packages. Installed under `$HOME/opt/cvwally` (override with `TOOLS_DIR`):

   ```bash
   sudo apt-get install build-essential device-tree-compiler curl git python3 python3-venv
   scripts/setup_toolchain.sh
   source scripts/env.sh
   python3 -m pip install -r scripts/requirements.txt
   ```

2. **Model and runtime.** Download the EfficientNet-Lite0 INT8 model (checked by SHA256), re-pack it so every
   weight buffer is 16-byte aligned (tensor bytes unchanged; the interpreter output is verified identical), and
   fetch the pinned TFLite Micro tree:

   ```bash
   scripts/get_model.py
   scripts/get_tflm.sh
   ```

3. **Short tests** (about 7 minutes). These check:
   - bare-metal runtime tests
   - `qmac8` and `rqnt` against their Python golden models (directed edge cases + 10,000 fixed-seed random vectors
     each), and the C fallbacks
   - `qmac8`/`rqnt` trap as illegal instructions on plain `--isa=rv64imc`
   - optimized kernels bit-exact against the TFLM reference kernels on every real layer shape
   - an objdump scan proving that no F/D/A/V instructions exist in the model, kernel, microbenchmark and
     instruction-test ELFs
   - the full model for every config, bit-exact against LiteRT `BUILTIN_REF`

   ```bash
   scripts/run_tests.sh        # prints PASS/FAIL per check, non-zero exit on any failure
   ```

   Two runtime tests exit with a non-zero code on purpose (`exitcode` and `illegal_fp`), so Spike prints
   `*** FAILED *** (tohost = …)` just before their `PASS` line. This is expected.

4. **Full benchmark** (about 30 minutes with `JOBS=4`). Builds every config in `experiments/order.txt`, then runs:
   - the full model on three fixed inputs (photograph + two seeded random images), each bit-exact checked
   - the profile of each config (per-operator `rdinstret`, instruction mix from the Spike PC histogram, memory
     instructions, MAC/instr, code size, custom-instruction counts)
   - the microbenchmarks
   - the config comparison

   ```bash
   scripts/run_all.sh          # → results/*.csv, results/*_profile_summary.md, results/plots/*.png
   ```

   Single config: `make -j8 CONFIG=x2 && scripts/check_model.py --config x2 --all && scripts/profile.py --config x2`.

5. **CV-Wally RTL** (optional; about 1 hour the first time). Clones CV-Wally at a pinned commit, applies
   `src/rtl/cvw.patch`, adds the `rv64imc_xqmac` configuration and builds the pinned Verilator:

   ```bash
   scripts/setup_wally.sh
   ```

   After this, `scripts/run_tests.sh` also runs the RTL checks. The instruction and hazard tests, the hardware-loop
   tests and the microbenchmarks run on both Spike and the RTL and must pass on both. Where a program measures a
   region, the retired-instruction counts must also be identical. It also runs Verilator lint on our configuration, its base and a stock one. `scripts/run_all.sh`
   then also runs `scripts/rtl_bench.py`: a real 1×1 conv layer slice (bit-exact with LiteRT) and the
   microbenchmarks on the RTL, for B1c, X1, X2 and X3, giving cycles, CPI and speedup. `scripts/ppa.py` combines
   those cycles with the synthesis results into execution time and speedup per area.

6. **Synthesis** (Synopsys Design Compiler + SAED32; needs the course workstation). Three cores that differ only
   in their feature flags (base, + `qmac8`/`rqnt`, + hardware loops) are built into one bundle, synthesized at a
   sweep of target frequencies on the workstation, and the reports are parsed locally:

   ```bash
   scripts/synth_bundle.sh COURSE_DIR             # COURSE_DIR: the course synth.tcl and .synopsys_dc.setup
   # on the workstation, in the unpacked bundle:  ./run_synth.sh --site ee --freqs "60 80 100 120 140"
   scripts/parse_synth.py synth_reports_*.tar.gz  # one or more archives of the same bundle
   ```

   The course files are passed by path and never copied into this repository. The parsed results are committed
   in `results/synth*.csv`.

Every program runs bare-metal on `spike --isa=rv64imc` (no proxy kernel). The X configs add
`--extlib=libxqmac.so --extension=xqmac`, and X3 also the hardware-loop extension (`xhwlp`). Retired instructions are measured with `rdinstret` around
`Invoke()` only. They are ISA-level counts, not cycle estimates. A config's numbers are written only if
its bit-exact check passed in the same run. The result files record the git commit and dirty flag, and the
detailed ones also the tool pins.

## Expected results

Full-model inference, photograph input (`results/configs.csv`, commit `02b1f4f`).
Total MACs = 385,187,552 (computed from the model graph). The two random inputs differ by less than
0.001% in instruction count.

| Config | Change | Dyn. instructions (`Invoke`) | Instr/MAC | × vs B0 | × vs previous |
|---|---|--:|--:|--:|--:|
| B0 | TFLM reference kernels, default build | 23,764,202,246 | 61.70 | 1.00 | – |
| B1a | B0 + release build (`-DNDEBUG`) | 4,873,990,558 | 12.65 | 4.88 | 4.88 |
| B1b | B1a + depthwise without per-tap checks | 4,065,900,906 | 10.56 | 5.84 | 1.20 |
| B1c | B1b + input offset folded into bias (1×1 conv, FC) | 3,393,991,551 | 8.81 | 7.00 | 1.20 |
| X1 | B1c + `qmac8` in 1×1 conv and FC | 1,333,373,407 | 3.46 | 17.82 | 2.55 |
| X2 | X1 + `rqnt` in 1×1 conv, FC and depthwise | 1,035,349,510 | 2.69 | 22.95 | 1.29 |
| X3 | X2 + hardware loops in 1×1 conv, FC and depthwise | 939,570,926 | 2.44 | 25.29 | 1.10 |

Per-operator instructions per MAC, memory traffic and code size:

| Config | CONV 1×1 | DEPTHWISE | CONV k×k | FC | ld+st / MAC | custom-instr share | linked `.text` (B) |
|---|--:|--:|--:|--:|--:|--:|--:|
| B0 | 60.85 | 68.08 | 71.50 | 9.05 | 11.10 | 0.0% | 92,168 |
| B1a | 9.73 | 37.57 | 22.79 | 9.05 | 3.25 | 0.0% | 84,512 |
| B1b | 9.73 | 14.17 | 22.79 | 9.05 | 2.65 | 0.0% | 85,628 |
| B1c | 7.75 | 14.17 | 22.79 | 7.05 | 2.28 | 0.0% | 87,460 |
| X1 | 1.69 | 14.17 | 22.79 | 0.93 | 0.74 | 3.1% | 87,820 |
| X2 | 1.13 | 11.02 | 22.79 | 0.89 | 0.65 | 4.5% | 88,696 |
| X3 | 0.99 | 9.59 | 22.79 | 0.76 | 0.68 | 6.2% | 88,772 |

Microbenchmarks (`results/microbench.csv`, 1,280 elements):

| Kernel | Scalar RV64IMC | With custom instruction |
|---|--:|--:|
| INT8 dot product | 7.01 instr/MAC | 0.88 instr/MAC (`qmac8`) |
| Requantization | 52.19 instr/output | 8.01 instr/output (`rqnt`) |

![Retired instructions per config](results/plots/configs_instret.png)

### CV-Wally RTL and synthesis

Real 1×1 conv layer slice (4 output pixels, 301,056 MACs, real weights and requantization parameters, output
bit-exact with LiteRT) on the CV-Wally RTL (`results/rtl_kernels.csv`). Each config runs on the smallest
synthesized core that has its instructions (`results/no_shifter/ppa.csv`):

| Config | Core | Cycles | CPI | Cycle speedup | Fmax (MHz) | Time (µs) | Time speedup | Area vs base | Speedup / area |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| B1c | base | 3,206,926 | 1.41 | 1.00 | 107.9 | 29,721 | 1.00 | 1.000 | 1.00 |
| X1 | + `qmac8`/`rqnt` | 602,320 | 1.35 | 5.32 | 96.2 | 6,261 | 4.75 | 1.090 | 4.36 |
| X2 | + `qmac8`/`rqnt` | 454,485 | 1.42 | 7.06 | 96.2 | 4,724 | 6.29 | 1.090 | 5.77 |
| X3 | + hardware loops | 349,651 | 1.25 | 9.17 | 96.9 | 3,608 | 8.24 | 1.132 | 7.28 |

This is the current RTL. The first version of `rqnt` also accepted left shifts, with a shifter in front of the
multiplier. No scale of this model needs one (`results/shift_range.csv`), so it was removed. The first version
(`results/ppa.csv`) has the same cycles, but reached 95.1 MHz (X2) and 73.9 MHz (X3): 6.22× and 6.28× in time,
5.51× and 5.52× per area.
Area vs base is the area of the netlist that reached the Fmax, so time and area describe the same design. The
logic cost alone, compared at a relaxed 60 MHz target, is +7.3% and +12.2% (below, first version).

Synthesis of the first version (`results/synth_summary.csv`; Design Compiler 2025.06, SAED32 RVT, 15 target
frequencies per core; the current RTL was synthesized at five of them, `results/no_shifter/synth.csv`):

| Core | Cell area (µm², at 60 MHz) | Added units (µm²) | Fmax (MHz, best run) |
|---|--:|---|--:|
| base | 106,245 | – | 107.9 |
| + `qmac8`, `rqnt` | 114,049 (+7.35%) | `qmac8` 3,659; `rqnt` post-processing 2,124 | 95.1 |
| + hardware loops | 119,177 (+12.17%) | + `hwloop` 4,638 | 73.9 |

No core met timing at any target, so Fmax is taken from each core's fastest run. The X cores' critical path is a
baseline path, operand forwarding into the 64-bit multiplier, which `rqnt`'s left shifter lengthened
(see [EXPERIMENTS.md](EXPERIMENTS.md#9-synthesis-area-and-fmax)).

![RTL kernel cycles](results/plots/rtl_kernel_cycles.png)
![Synthesis area and Fmax](results/plots/synth_area_fmax.png)

## Slides

Final presentation (PDF, 2026-12-24): [docs/slides/final_presentation.pdf](docs/slides/final_presentation.pdf).
It shows the first synthesis results, from before the `rqnt` left shifter was removed; the current numbers are in the
tables above.

Midterm slides (Google Slides): <https://docs.google.com/presentation/d/1a2orA436e6KbGcMx3z-kwz_k1dRrnbY0U_nI7RNMzNo/edit?usp=sharing>
