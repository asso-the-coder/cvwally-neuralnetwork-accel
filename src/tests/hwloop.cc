// Directed tests for the Xhwlp hardware loop (lp.setup). Each case runs a loop body under lp.setup
// and compares the registers it leaves with the same loop written in plain C. The cases cover trip
// counts 1, 2, 3 and large, the minimum 8-byte body, compressed instructions at the loop end, 4-byte
// instructions at 2-byte-aligned addresses, multiply and load hazards inside the body, a count
// produced by the instruction right before lp.setup, two loops back to back, and a dependent use
// right after the loop, a Fetch stall while the loop end is fetched, and an older trap that squashes
// lp.setup.
#include <cstdio>
#include "src/kernels/xqmac.h"
#include "src/runtime/instret.h"
#ifndef CVW_HWLOOP
#error "hwloop tests require CVW_HWLOOP (config x3)"
#endif

// Body helpers: W() forces a 4-byte encoding; LOOP opens a norelax region and the lp.setup, END
// closes both. Everything between LOOP and END is the loop body.
#define W(insn) ".option push\n\t.option norvc\n\t" insn "\n\t.option pop\n\t"
#define LOOP ".option push\n\t.option norelax\n\t" CVW_LP_SETUP_T0(".Lb%=", ".Le%=") ".Lb%=:\n\t"
#define END ".Le%=:\n\t.option pop\n\t"

namespace {
unsigned failures = 0, checks = 0;
void Check(const char* name, uint64_t n, uint64_t actual, uint64_t expected) {
  ++checks;
  if (actual != expected) {
    std::printf("FAIL: %s n=%lu actual=0x%lx expected=0x%lx\n", name, static_cast<unsigned long>(n),
                static_cast<unsigned long>(actual), static_cast<unsigned long>(expected));
    ++failures;
  }
}

alignas(8) uint64_t va[64], vb[64];
alignas(8) uint64_t loaded_count = 3;

void Body8(uint64_t count) {  // minimum body: two 4-byte instructions
  register uint64_t n asm("t0") = count;
  uint64_t x = 1, y = 2;
  __asm__ volatile(LOOP W("addi %0, %0, 3") W("add %1, %1, %0") END : "+r"(x), "+r"(y), "+r"(n));
  uint64_t ex = 1, ey = 2;
  for (uint64_t i = 0; i < count; ++i) { ex += 3; ey += ex; }
  Check("body8.x", count, x, ex);
  Check("body8.y", count, y, ey);
}

void EndsCompressed(uint64_t count) {  // 2 + 4 + 2 bytes, last instruction is compressed
  register uint64_t n asm("t0") = count;
  uint64_t x = 5, y = 7;
  __asm__ volatile(LOOP "c.addi %0, 1\n\t" W("xor %1, %1, %0") "c.add %1, %0\n\t" END
                   : "+r"(x), "+r"(y), "+r"(n));
  uint64_t ex = 5, ey = 7;
  for (uint64_t i = 0; i < count; ++i) { ex += 1; ey = (ey ^ ex) + ex; }
  Check("ends_compressed.x", count, x, ex);
  Check("ends_compressed.y", count, y, ey);
}

void EndsMisaligned(uint64_t count) {  // 2 + 4 + 4 bytes: the last 4-byte instruction is 2-byte aligned
  register uint64_t n asm("t0") = count;
  uint64_t x = 9, y = 1;
  __asm__ volatile(".balign 4\n\t" LOOP "c.addi %0, 2\n\t" W("slli %1, %1, 1") W("add %1, %1, %0") END
                   : "+r"(x), "+r"(y), "+r"(n));
  uint64_t ex = 9, ey = 1;
  for (uint64_t i = 0; i < count; ++i) { ex += 2; ey = 2 * ey + ex; }
  Check("ends_misaligned.x", count, x, ex);
  Check("ends_misaligned.y", count, y, ey);
}

void SetupMisaligned(uint64_t count) {  // lp.setup and every body instruction at 2 mod 4
  register uint64_t n asm("t0") = count;
  uint64_t x = 4, y = 0;
  __asm__ volatile(".balign 4\n\tc.nop\n\t" LOOP W("addi %0, %0, -1") W("sub %1, %1, %0") END
                   : "+r"(x), "+r"(y), "+r"(n));
  uint64_t ex = 4, ey = 0;
  for (uint64_t i = 0; i < count; ++i) { ex -= 1; ey -= ex; }
  Check("setup_misaligned.x", count, x, ex);
  Check("setup_misaligned.y", count, y, ey);
}

void MulBody(uint64_t count) {  // multiplier result used by the next iteration's first instruction
  register uint64_t n asm("t0") = count;
  uint64_t x = 1, y = 0;
  const uint64_t k = 0x9e3779b97f4a7c15ULL;
  __asm__ volatile(LOOP W("mul %0, %0, %3") W("add %1, %1, %0") END : "+r"(x), "+r"(y), "+r"(n) : "r"(k));
  uint64_t ex = 1, ey = 0;
  for (uint64_t i = 0; i < count; ++i) { ex *= k; ey += ex; }
  Check("mul_body.x", count, x, ex);
  Check("mul_body.y", count, y, ey);
}

void Qmac8Kernel(uint64_t count) {  // the 1x1 conv inner loop: ld, ld, qmac8, add, addi, addi
  register uint64_t n asm("t0") = count;
  const uint64_t* pa = va;
  const uint64_t* pb = vb;
  int64_t acc = 17, t, u;
  __asm__ volatile(LOOP "ld %[t], 0(%[pa])\n\tld %[u], 0(%[pb])\n\t"
                   ".insn r 0x0B, 0, 0, %[t], %[t], %[u]\n\tadd %[acc], %[acc], %[t]\n\t"
                   "addi %[pa], %[pa], 8\n\taddi %[pb], %[pb], 8\n\t" END
                   : [acc] "+r"(acc), [pa] "+r"(pa), [pb] "+r"(pb), [t] "=&r"(t), [u] "=&r"(u), "+r"(n)
                   : : "memory");
  int64_t expected = 17;
  for (uint64_t i = 0; i < count; ++i) expected += cvw_qmac8_c(va[i], vb[i]);
  Check("qmac8_kernel.acc", count, acc, expected);
  Check("qmac8_kernel.pa", count, reinterpret_cast<uint64_t>(pa), reinterpret_cast<uint64_t>(va + count));
}

void StallAtEnd(uint64_t count) {  // the loop-end instruction waits in Fetch behind a stalled Decode
  register uint64_t n asm("t0") = count;
  uint64_t acc = 0, y = 0, t;
  const uint64_t* p = va + 5;
  // ld then a dependent add: the add stalls in Decode (load-use) while the loop end (addi) is in Fetch.
  __asm__ volatile(LOOP W("ld %[t], 0(%[p])") W("add %[acc], %[acc], %[t]") W("addi %[y], %[y], 1") END
                   : [acc] "+r"(acc), [y] "+r"(y), [t] "=&r"(t), "+r"(n) : [p] "r"(p) : "memory");
  Check("stall_at_end_load.acc", count, acc, count * va[5]);
  Check("stall_at_end_load.y", count, y, count);
  // Same with the multiplier: the add waits for mul's result while the loop end is in Fetch.
  register uint64_t m asm("t0") = count;
  uint64_t acc2 = 0, y2 = 0, u;
  const uint64_t k = 0x1234567;
  __asm__ volatile(LOOP W("mul %[u], %[k], %[k]") W("add %[acc], %[acc], %[u]") W("addi %[y], %[y], 1") END
                   : [acc] "+r"(acc2), [y] "+r"(y2), [u] "=&r"(u), "+r"(m) : [k] "r"(k));
  Check("stall_at_end_mul.acc", count, acc2, count * (k * k));
  Check("stall_at_end_mul.y", count, y2, count);
}

void TrapSquashesSetup() {  // an older trap squashes lp.setup in Execute: no loop state may survive
  uint64_t x = 0;
  // ecall traps while lp.setup is one stage behind it. The temporary handler resumes exactly at the
  // would-be loop start, so the body runs once; if the squashed lp.setup had armed the loop (count 5),
  // the body would run five times.
  __asm__ volatile(".option push\n\t.option norelax\n\t.option norvc\n\t"
                   "la t1, .Lr%=\n\tla t2, .Lh%=\n\tcsrrw t2, mtvec, t2\n\tli t0, 5\n\t"
                   "ecall\n\t" CVW_LP_SETUP_T0(".Lr%=", ".Le%=")
                   ".Lr%=:\n\taddi %0, %0, 1\n\taddi %0, %0, 1\n"
                   ".Le%=:\n\tcsrw mtvec, t2\n\tj .Ld%=\n\t.balign 4\n"
                   ".Lh%=:\n\tcsrw mepc, t1\n\tmret\n"
                   ".Ld%=:\n\t.option pop"
                   : "+r"(x) : : "t0", "t1", "t2", "memory");
  Check("trap_squashes_setup.x", 5, x, 2);
}

void CountFromLoad() {  // lp.setup reads t0 right after a load writes it (load-use)
  uint64_t x = 0, y = 0;
  __asm__ volatile("ld t0, 0(%2)\n\t" LOOP W("addi %0, %0, 1") W("add %1, %1, %0") END
                   : "+r"(x), "+r"(y) : "r"(&loaded_count) : "t0", "memory");
  Check("count_from_load.x", loaded_count, x, 3);
  Check("count_from_load.y", loaded_count, y, 6);
}

void CountFromAlu() {  // lp.setup reads t0 right after an ALU instruction writes it (forwarding)
  uint64_t x = 0, y = 0;
  __asm__ volatile("addi t0, zero, 5\n\t" LOOP W("addi %0, %0, 2") W("add %1, %1, %0") END
                   : "+r"(x), "+r"(y) : : "t0");
  Check("count_from_alu.x", 5, x, 10);
  Check("count_from_alu.y", 5, y, 30);
}

void BackToBack(uint64_t count) {  // second lp.setup is the fall-through of the first loop end
  register uint64_t n asm("t0") = count;
  uint64_t x = 0, y = 100;
  __asm__ volatile(LOOP W("addi %0, %0, 1") W("addi %0, %0, 1") END
                   ".option push\n\t.option norelax\n\t" CVW_LP_SETUP_T0(".Lc%=", ".Ld%=") ".Lc%=:\n\t"
                   W("addi %1, %1, -1") "c.add %1, %0\n\t" "c.nop\n\t" ".Ld%=:\n\t.option pop\n\t"
                   : "+r"(x), "+r"(y), "+r"(n));
  uint64_t ex = 2 * count, ey = 100;
  for (uint64_t i = 0; i < count; ++i) ey = ey - 1 + ex;
  Check("back_to_back.x", count, x, ex);
  Check("back_to_back.y", count, y, ey);
}

void DependentUse(uint64_t count) {  // the first instruction after the loop uses the body's results
  register uint64_t n asm("t0") = count;
  uint64_t x = 3, y = 11, z;
  __asm__ volatile(LOOP W("addi %0, %0, 7") W("xor %1, %1, %0") END "add %2, %0, %1"
                   : "+r"(x), "+r"(y), "=r"(z), "+r"(n));
  uint64_t ex = 3, ey = 11;
  for (uint64_t i = 0; i < count; ++i) { ex += 7; ey ^= ex; }
  Check("dependent_use.z", count, z, ex + ey);
}
}  // namespace

int main() {
  for (int i = 0; i < 64; ++i) {  // fixed pseudo-random int8 lanes, including -128 and 127
    va[i] = 0x9e3779b97f4a7c15ULL * (i + 1) ^ (i == 0 ? 0x8080808080808080ULL : 0);
    vb[i] = 0xc2b2ae3d27d4eb4fULL * (i + 7) ^ (i == 0 ? 0x807f807f807f807fULL : 0);
  }
  const uint64_t i0 = read_instret();
  const uint64_t counts[] = {1, 2, 3, 7, 1000};
  for (uint64_t c : counts) {
    Body8(c);
    EndsCompressed(c);
    EndsMisaligned(c);
    SetupMisaligned(c);
    MulBody(c);
    BackToBack(c);
    DependentUse(c);
    StallAtEnd(c);
  }
  for (uint64_t c : {1, 2, 3, 64}) Qmac8Kernel(c);
  CountFromLoad();
  CountFromAlu();
  TrapSquashesSetup();
  const uint64_t i1 = read_instret();
  if (failures) {
    std::printf("FAIL: hwloop %u of %u checks failed\n", failures, checks);
    return 1;
  }
  // Region line so scripts/compare_spike_rtl.py checks Spike and RTL retire the same instructions.
  std::printf("microbench,hwloop,%u,%lu\n", checks, static_cast<unsigned long>(i1 - i0));
  std::printf("PASS: hwloop directed=%u\n", checks);
  return 0;
}
