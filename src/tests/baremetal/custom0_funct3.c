// Negative test: a reserved custom-0 encoding (funct3=2, funct7=0) must raise an illegal-instruction
// trap even when Xqmac is implemented. Expected result: the runtime trap handler reports mcause=2.
#include <stdint.h>
#include <stdio.h>

int main(void) {
    uint64_t x = 5;
    __asm__ volatile(".insn r 0x0B, 2, 0, %0, %0, %0" : "+r"(x));
    printf("FAIL: reserved custom-0 encoding executed, x=%lu\n", (unsigned long)x);
    return 0;
}
