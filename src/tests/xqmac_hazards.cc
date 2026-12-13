// Pipeline-hazard tests for qmac8 and rqnt: each case is a back-to-back instruction sequence whose
// result depends on forwarding or stalling being right. Expected values come from the pure-C models.
#include <cstdio>
#include "src/kernels/xqmac.h"
#ifndef CVW_RQNT
#error "Hazard tests require CVW_XQMAC and CVW_RQNT"
#endif

namespace {
unsigned failures = 0;
void Check(const char* name, int64_t actual, int64_t expected) {
  if (actual != expected) {
    std::printf("FAIL: %s actual=%ld expected=%ld\n", name, static_cast<long>(actual),
                static_cast<long>(expected));
    ++failures;
  }
}
alignas(8) uint64_t memory_a = 0x80ff7f01c3a5e2b4ULL, memory_b = 0x7f80ff017f80ff01ULL;
}  // namespace

int main() {
  const uint64_t a = 0x0102030405060708ULL, b = 0xf0e1d2c3b4a59687ULL;
  const uint64_t params = cvw_rqnt_pack(0x5a5a5a5a, -5, 3, -100, 90);
  int64_t r, s, t;

  // qmac8 result consumed by the very next instruction (Execute -> Execute forwarding).
  __asm__ volatile(".insn r 0x0B, 0, 0, %0, %1, %2\n\tadd %0, %0, %3"
                   : "=&r"(r) : "r"(a), "r"(b), "r"(1000));
  Check("qmac8->add", r, cvw_qmac8_c(a, b) + 1000);

  // qmac8 consuming the result of the previous qmac8 in both operands.
  __asm__ volatile(".insn r 0x0B, 0, 0, %0, %1, %2\n\t.insn r 0x0B, 0, 0, %0, %0, %0"
                   : "=&r"(r) : "r"(a), "r"(b));
  Check("qmac8->qmac8", r, cvw_qmac8_c(cvw_qmac8_c(a, b), cvw_qmac8_c(a, b)));

  // Load directly followed by a qmac8 that uses it (load-use stall).
  __asm__ volatile("ld %0, 0(%2)\n\tld %1, 0(%3)\n\t.insn r 0x0B, 0, 0, %0, %0, %1"
                   : "=&r"(r), "=&r"(s) : "r"(&memory_a), "r"(&memory_b) : "memory");
  Check("ld->qmac8", r, cvw_qmac8_c(memory_a, memory_b));

  // rqnt result consumed by the next instruction (multiplier latency stall).
  __asm__ volatile(".insn r 0x0B, 1, 0, %0, %1, %2\n\taddi %0, %0, 7"
                   : "=&r"(r) : "r"(int64_t{123456789}), "r"(params));
  Check("rqnt->addi", r, cvw_rqnt_c(123456789, params) + 7);

  // rqnt sandwiched between multiplies sharing the multiplier, all results kept.
  __asm__ volatile("mul %0, %3, %4\n\t.insn r 0x0B, 1, 0, %1, %5, %6\n\tmulh %2, %3, %4"
                   : "=&r"(r), "=&r"(s), "=&r"(t)
                   : "r"(int64_t{-987654321987}), "r"(int64_t{123456789123}),
                     "r"(int64_t{-55555555}), "r"(params));
  // mul keeps the low 64 bits: compute the expected value with unsigned (wrapping) arithmetic.
  Check("mul before rqnt", r, static_cast<int64_t>(static_cast<uint64_t>(int64_t{-987654321987}) *
                                                   static_cast<uint64_t>(int64_t{123456789123})));
  Check("rqnt between mul", s, cvw_rqnt_c(-55555555, params));
  Check("mulh after rqnt", t, static_cast<int64_t>((__int128)int64_t{-987654321987} *
                                                   int64_t{123456789123} >> 64));

  // rqnt whose accumulator comes from the qmac8 just before it.
  __asm__ volatile(".insn r 0x0B, 0, 0, %0, %1, %2\n\t.insn r 0x0B, 1, 0, %0, %0, %3"
                   : "=&r"(r) : "r"(a), "r"(b), "r"(params));
  Check("qmac8->rqnt", r, cvw_rqnt_c(cvw_qmac8_c(a, b), params));

  // qmac8 whose operand is the rqnt result just before it (MDU result forwarded into the ALU path).
  __asm__ volatile(".insn r 0x0B, 1, 0, %0, %1, %2\n\t.insn r 0x0B, 0, 0, %0, %0, %3"
                   : "=&r"(r) : "r"(int64_t{-1234567}), "r"(params), "r"(b));
  Check("rqnt->qmac8", r, cvw_qmac8_c(static_cast<uint64_t>(cvw_rqnt_c(-1234567, params)), b));

  // rqnt in the shadow of a taken branch is squashed: its destination keeps the old value, and the
  // multiplier result that follows is not corrupted by it.
  r = 77;
  __asm__ volatile("beq zero, zero, 1f\n\t.insn r 0x0B, 1, 0, %0, %2, %3\n1:\n\tmul %1, %4, %4"
                   : "+r"(r), "=&r"(s) : "r"(int64_t{2000000000}), "r"(params), "r"(int64_t{-3}));
  Check("squashed rqnt", r, 77);
  Check("mul after squashed rqnt", s, 9);

  // rqnt -> rqnt dependency through rs1.
  __asm__ volatile(".insn r 0x0B, 1, 0, %0, %1, %2\n\t.insn r 0x0B, 1, 0, %0, %0, %2"
                   : "=&r"(r) : "r"(int64_t{2000000000}), "r"(params));
  Check("rqnt->rqnt", r, cvw_rqnt_c(cvw_rqnt_c(2000000000, params), params));

  if (failures) return 1;
  std::printf("PASS: xqmac hazards (12 checks)\n");
  return 0;
}
