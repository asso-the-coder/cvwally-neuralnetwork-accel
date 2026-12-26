# Design

This document explains the main design decisions, the alternatives considered, and why each choice was made.
The exact instruction encodings and semantics are in [docs/isa_xqmac.md](docs/isa_xqmac.md); measurements are in
[EXPERIMENTS.md](EXPERIMENTS.md).

## 1. Workload and runtime

**Model: EfficientNet-Lite0 INT8, used unmodified.** It has 4.7 M parameters and 385 M MACs per inference.
Alternatives were MobileNetV2/V3, ResNet-18 and a small Transformer (DeiT-Tiny). The Lite variants were designed
for INT8 (ReLU6, no squeeze-and-excitation), so every operator is a stock TFLite Micro operator:
- 33 CONV_2D
- 16 DEPTHWISE_CONV_2D
- 9 ADD
- 1 FULLY_CONNECTED
- plus pooling, softmax, quantize and reshape

The model is dominated by 1×1 convolutions (88% of MACs), which are dot products over channels, and its channel
counts are multiples of 8. That maps directly onto an 8-lane packed MAC. A Transformer would add INT8
softmax/LayerNorm/GELU porting risk without changing what the project measures.

**Source and pinning.** The official Google tarball is pinned by URL and SHA256. No quantization or retraining
(per course FAQ).

**Runtime: TFLite Micro, bare-metal.** Only the used operators are registered, the tensor arena is static, there is
no `malloc` during inference and no OS. The board support is minimal: `crt0`, linker script, HTIF console and exit.

**Correctness reference: LiteRT with `BUILTIN_REF` kernels.** We measured that LiteRT's default and XNNPACK kernels
round differently from the reference kernels by 1–5 LSB on 6–14 of the 1,000 output bytes. They therefore cannot
serve as a bit-exact reference. With `BUILTIN_REF`, our Spike output matches all 1,000 bytes on every input.

**No floating point.** Spike runs with `--isa=rv64imc`, so any FP instruction would trap, and an objdump scan of
every ELF confirms that none exist. The compiler's soft-float routines run only in one-time setup
(TFLM computing requantization multipliers), never during inference.

## 2. Methodology: one change per configuration

B0 is TFLite Micro exactly as shipped. Every later optimization is its own configuration, measured with the same
scripts, model and inputs, so each speedup can be traced to a single change:

```
B0 ─► B1a ─► B1b ─► B1c ─► X1 ─► X2 ─► X3
      (software only)      (+qmac8) (+rqnt) (+hardware loops)
```

The software steps (B1) come first, on purpose. A custom instruction should be justified against the best plain
RV64IMC code, not against an unoptimized baseline.

## 3. Software optimizations (B1)

| Config | Change | Why | Alternative rejected |
|---|---|---|---|
| B1a | Release build (`-DNDEBUG`) | In B0's conv inner loop, 37 of 59 instructions per MAC were debug-only index checks (`TFLITE_DCHECK`) | Calling B0 "the release build", which would hide a 4.9× factor inside the baseline |
| B1b | Depthwise: precompute interior/border ranges; the interior loop has no padding checks | Whether a filter window crosses the image edge is known before the loop starts | im2col (copy each window into a contiguous buffer): in depthwise every input byte feeds only one MAC per channel, so the copy costs as much as it saves, plus 9–25× memory |
| B1c | Fold the input zero-point term into the bias (1×1 conv, FC) | Σw·(x+o) = Σw·x + o·Σw, and o·Σw is constant per output channel, so it is precomputed once at setup | Forcing zero point −128 everywhere: needs re-quantizing the model (out of scope) and breaks bit-exactness |

B1c also prepares for `qmac8`. Without the folding, (x + o) spans 0…255 and does not fit a signed byte lane.

## 4. Custom instructions (Xqmac)

### Design constraint
The professor's guidance for this project: leave the register file and the rest of the core as-is. So both
instructions are **standard R-type: two source registers, one destination, no new architectural state, no CSRs.**
To the pipeline they behave like ordinary register-to-register instructions: decode only needs to recognize
the new encodings, and forwarding, hazards and writeback work as for `add` (`qmac8`) or `mul` (`rqnt`). This
also keeps the final-phase RTL small (section 7). Both use the custom-0 opcode (`0x0B`):
`qmac8` funct3 = 0, `rqnt` funct3 = 1. They are emitted from C with `.insn r` inline assembly. Every wrapper has a
pure-C fallback with identical semantics, and the fallbacks are tested against the same golden vectors.

### `qmac8`: 8-lane INT8 dot product (targets bottleneck 1)
`rd = sext( Σ_{i=0..7} int8(rs1.byte[i]) × int8(rs2.byte[i]) )`

One 64-bit load fetches 8 weights, one fetches 8 activations, and one instruction does 8 MACs. The sum is at most
8 × 16,384 in magnitude, so it is exact with no saturation.

- **Accumulating vs non-accumulating.** An accumulating form (`rd += dot8`) saves one `add` per 8 MACs, but it reads
  `rd` as a third source register, which the register file does not support. We chose the non-accumulating form;
  its cost is 1 instruction per 8 MACs.
- **Alignment.** 16 of the 32 1×1-conv weight buffers sat at a 4-byte offset inside the model file. 64-bit loads
  need 8-byte alignment (misaligned loads may not be supported by CV-Wally). We re-pack the `.tflite` file offline
  so every buffer is 16-byte aligned:
  - the weights are byte-identical
  - the interpreter output is verified identical
  - all configurations use the re-packed file
  - it costs nothing at runtime, unlike runtime copies (+1.66 MB) or two loads plus shifts per word

  B0–B1c instruction counts were unchanged by the re-pack.

### `rqnt`: one-instruction requantization (targets bottleneck 2)
Every output value must be scaled from the int32 accumulator back to int8 with TFLM's fixed-point
`MultiplyByQuantizedMultiplier`, then the output zero point is added and the result clamped (ReLU6 is folded into
the clamp). In scalar RV64IMC this takes about 52 instructions per output. `rqnt` does it in one:

- `rs1` = int32 accumulator (bias already added)
- `rs2` = all parameters packed into 64 bits: multiplier [31:0], shift [39:32], output zero point [47:40],
  clamp min [55:48], clamp max [63:56]
- `rd` = int8 result, bit-exact with TFLM's double rounding

Decisions:
- **Parameters in rs2 vs alternatives.** Splitting the work into two instructions (scale, then zero point + clamp)
  doubles the count. Keeping the parameters in CSRs would add architectural state. Packing everything into one
  64-bit word per output channel (built once at setup, 168 KB in total for the model) costs one load per output.
- **Bias add stays a separate `add`.** Adding the bias inside `rqnt` would need a third source register. The cost is
  one instruction per output.
- **Where it is used.** 1×1 conv, FC and depthwise. After `qmac8`, depthwise is 37% of instructions (1×1 conv
  43%), and it requantizes after only 9 or 25 MACs per output, so it saves the most per MAC (14.2 → 11.0 instr/MAC).
- **Reserved encodings.** Only right shifts (−31…0) are defined; left shifts are reserved. The first version
  accepted them like TFLM does, which put a 32-bit shifter in front of the multiplier in the same cycle. The
  critical path of most synthesis runs goes through that operand logic. All 21,009 scales of this model need right shifts of 2 to 29
  (`scripts/shift_range.py`). The kernels check every layer's shift at setup and fall back to the
  scalar path if one does not.

### Ideas not used for the midterm
The course allows at most two instructions at midterm. The following were considered and deferred, because each
needs new state or a new datapath: fused load-MAC, post-increment loads, hardware loops, and an accumulator
register/CSR. Hardware loops became the final-phase extension (section 6).

## 5. Verification strategy

| Level | Check |
|---|---|
| Instruction | Python golden model per instruction; directed edge cases (−128×−128, sum extremes, rounding ties, shift limits, saturation) plus 10,000 fixed-seed random vectors, run on Spike; the C fallback runs on the same vectors |
| ISA isolation | Each custom instruction traps as illegal on plain `--isa=rv64imc` |
| Kernel | Each optimized kernel is bit-exact against the TFLM reference kernel on every real layer shape of the model |
| Full model | All 1,000 output bytes are bit-exact against LiteRT `BUILTIN_REF` on three fixed inputs, for every configuration |
| No FP | An objdump scan of the model, kernel, microbenchmark and instruction-test ELFs finds no F/D/A/V instructions |

## 6. Extension: hardware loops (`lp.setup`, config X3)

**Why this extension.** After X2, the time is spread over 1×1 conv (37%), depthwise (37%) and the stem conv
(24%). Branches are 14.6% of instructions, and much of the ALU share is loop counters. Of the course's extension
options, hardware loops remove the counter update and the branch from every inner loop, change mostly the fetch
stage (not the register file or the memory system), and help most where loops are short, as in depthwise. On the
RTL there is a second reason. The configuration has no branch predictor (Wally's rv64i base, and the hardware loop
requires none), so every taken branch redirects fetch from Execute and flushes two instructions. In the B1c
layer slice, 314,503 of 322,566 branches (97.5%) caused such a redirect (hardware performance counters).

**Semantics** ([docs/isa_xqmac.md](docs/isa_xqmac.md#lpsetup-hardware-loop-xhwlp)): `lp.setup rs1, body_len`
repeats the next `body_len` bytes `rs1` times. One loop level, no architectural state visible to software.

| Choice | Alternatives | Why |
|---|---|---|
| One setup instruction | Setup through 3–4 CSR writes | Depthwise loops run only 3 or 5 iterations, so setup cost matters |
| One loop level | Two nested levels | Only the innermost loops matter; two levels double the state and the verification |
| Body must not contain branches, jumps or traps (reserved) | Precise handling of traps inside the body | Bare-metal with interrupts off; no loop state needs saving or restoring, and no state is speculative |
| Redirect in the fetch stage | Redirect from Execute through the branch-mispredict path | The Execute version keeps a 2-cycle bubble on every iteration; the fetch version jumps back with no bubble |

**RTL (`hwloop.sv` in the IFU).** `lp.setup` is decoded like any instruction. When it reaches Execute it writes
the loop start, end and count, and redirects fetch once through the existing Execute redirect path (flushing
Decode and Execute), so the body is fetched with the loop armed. From then on the IFU compares each fetched instruction's end address
with the loop end. When they match and the count is above one, the next fetch address is the loop start and the
count decrements, only when fetch actually advances (not during stalls). The cost is one refetch per loop entry,
not per iteration.

**Software.** The 1×1 conv, FC and depthwise inner loops use `lp.setup` through one wrapper
(`CVW_LP_SETUP_T0` in `src/kernels/xqmac.h`). Without Xhwlp, the same source compiles to the plain C loop.
On Spike, hardware loops are a patch to Spike's fetch loop plus an extension library (`src/spike_ext/`).

## 7. CV-Wally RTL implementation

**Base configuration (`src/rtl/config/rv64imc_xqmac`).** Wally's 64-bit configuration with tightly integrated
memories (instruction ROM and data memory inside the core, no caches), as the course recommends, with the M and
C extensions and the cycle/instret/performance counters switched on. The memory system is Wally's own, and
like Wally's rv64i base the configuration has no branch predictor (branches resolve in Execute); only the feature flags `XQMAC_SUPPORTED` and `HWLOOP_SUPPORTED` add our logic. CV-Wally and
Verilator are cloned at pinned commits by `scripts/setup_wally.sh`, and our changes are one patch
(`src/rtl/cvw.patch`), never a copy of Wally.

| Unit | Where | Design | Alternative rejected |
|---|---|---|---|
| `qmac8` | Execute stage, next to the ALU | Eight 8×8 signed multipliers and an adder tree; result in one cycle, so the dependent accumulate `add` never stalls | A two-stage unit: shorter Execute path, but the accumulate would stall on every iteration |
| `rqnt` | Wally's multiplier (MDU) | Operands are muxed into the existing two-stage multiplier in Execute; rounding, shift, zero point and clamp (`rqntpost.sv`) run after the product in Memory. Same latency as `mul`, so hazard handling is unchanged | A dedicated 64-bit multiplier (about the size of Wally's) or a single-cycle unit in the ALU (long path) |
| `lp.setup` | Fetch stage (IFU) | See section 6 | – |

The patch adds decode for the new encodings and the control signals that steer them (the `qmac8` result into the
Execute result mux, the `rqnt` operands into the multiplier, the `rqntpost` result into the Memory-stage result).
Forwarding and writeback treat both like any R-type result, and the register file and the hazard unit are
untouched.

**Verification on the RTL.** The same bare-metal test programs run on Spike and on the RTL (Verilator) and must
pass on both. Where a program measures a region (hardware-loop tests, microbenchmarks, the scalar counter test, the
kernel benchmark), the retired-instruction counts must also be identical:
- the `qmac8`/`rqnt` directed and 10,000-vector random tests;
- hazard tests: back-to-back dependent `qmac8`/`rqnt` in every order, a load followed by a dependent `qmac8`,
  `rqnt` sharing the multiplier with `mul`, and an `rqnt` squashed behind a taken branch;
- the hardware-loop directed tests: trip counts 1, 2, 3 and large; the minimum 8-byte body; compressed
  instructions at the loop end; 4-byte instructions at 2-byte-aligned addresses; load and multiply hazards in the
  body; fetch stalls while the loop end is fetched; two loops back to back; a trap that squashes `lp.setup`; and
  illegal encodings;
- the microbenchmarks and a scalar-only program on the baseline core.

The kernel benchmark output is bit-exact with the layer's LiteRT output. Verilator lint is clean for our
configuration, its base and a stock Wally configuration (defaults unchanged).

## 8. Synthesis methodology

- **Three cores, identical except for the feature flags:** base (B1c runs on it), + `qmac8`/`rqnt` (X1, X2),
  + hardware loops (X3). Differences in area and timing are therefore only our logic.
- **Bus-only cores.** The simulation configuration keeps code in an internal instruction ROM. At synthesis time
  that ROM is empty, so the instruction stream is constant and Design Compiler removed the whole datapath (the
  first run gave ~8,000 µm² cores). The synthesis cores use Wally's bus-only form instead (instructions and data
  over the AHB port, memory outside the core), as Wally's own small configurations do. The pipeline and our units
  are unchanged. The parser rejects any run with less than 10,000 µm² of flip-flops or a missing unit.
- **Flow.** The course's Design Compiler script (topographical mode, SAED32 RVT, typical corner), unchanged,
  except that the hierarchy of `qmac8`, `rqntpost` and `hwloop` is kept so each unit's area can be read.
- **Area** of the added logic is compared at the most relaxed target (60 MHz), where no core is upsized to chase
  timing. For speedup per area, the area is that of the netlist that reached the Fmax, so time and area describe
  one design.
- **Fmax.** No core met timing at any of the 15 targets (60–900 MHz), and the critical path Design Compiler reached
  varied by up to 2× from one target to the next. A single run is therefore a poor estimate. Fmax is the fastest
  clock each core reached over all its runs: 1 / (period − slack), with the slack counted twice for half-cycle
  paths (Wally writes its register file on the falling edge).
- **Without the left shifter.** The RTL with the shifter removed was synthesized at five of the 15 targets (140, 175,
  200, 250, 400 MHz), which include every core's best target in the first sweep. Its results are kept apart in
  `results/no_shifter/`, and the two versions are compared at equal targets.
- **Execution time** = RTL cycles / Fmax, and speedup per area = time speedup / (core area / base area), both
  taken from the same netlist (`scripts/ppa.py`). `ppa.py` also checks that the simulated and the synthesized RTL
  are the same CV-Wally commit and patch.

## 9. Next bottlenecks and future work

- **The multiplier path limits the clock.** In the X cores, and in most base runs, the critical path runs from
  operand forwarding into the first (partial-product) stage of Wally's 64×64 multiplier. `rqnt` adds an operand
  mux in front of it. Moving the `rqnt` operand
  selection one stage earlier, or splitting the partial products over two stages, would address this.
- **Loads per MAC.** X3's 1×1 conv loop is `ld, ld, qmac8, addw, addi, addi`: two loads and two pointer updates
  per 8 MACs. Post-increment loads would remove the pointer updates. Register blocking (reusing one activation word for several output channels) would
  remove loads.
- **Dual issue.** With CPI ≈ 1.25 on the layer slice, a second issue slot for the loads next to `qmac8` is the
  next step for cycles per MAC.
- **The stem convolution** (about a quarter of X3's instructions) still runs the TFLM reference kernel. An optimized 3×3 kernel
  using `qmac8` is software work.
- **Accuracy trade-offs** (for example skipping requantization rounding) were allowed but not used: every result
  here is bit-exact.
