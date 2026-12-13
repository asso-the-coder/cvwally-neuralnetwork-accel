// Negative test: lp.setup with rd != x0 is an illegal encoding and must trap even when Xhwlp is
// implemented. Expected result: the runtime trap handler reports mcause=2.
#include <stdio.h>

int main(void) {
    __asm__ volatile("li t0, 2\n\t.4byte 0x0002802b | (1 << 7) | (8 << 20)\n\tnop\n\tnop\n\tnop\n\tnop"
                     : : : "t0");
    printf("FAIL: reserved lp.setup encoding executed\n");
    return 0;
}
