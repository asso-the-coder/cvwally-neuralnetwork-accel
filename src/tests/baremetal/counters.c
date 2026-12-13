#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

int main(void) {
    uint64_t cycles_start, cycles_end, instret_start, instret_end;
    uint64_t sum = 0;
    /* Both deltas span the loop plus one counter read. */
    __asm__ volatile("rdcycle %0\nrdinstret %1"
                     : "=r"(cycles_start), "=r"(instret_start) : : "memory");
    for (uint64_t i = 0; i < 1000; ++i) {
        sum += i;
        __asm__ volatile("" : "+r"(sum) : : "memory");
    }
    __asm__ volatile("rdcycle %0\nrdinstret %1"
                     : "=r"(cycles_end), "=r"(instret_end) : : "memory");
    printf("counters,loop,instret=%" PRIu64 ",cycles=%" PRIu64 "\n",
           instret_end - instret_start, cycles_end - cycles_start);
    if (sum != UINT64_C(499500)) {
        puts("FAIL: counters checksum");
        return 1;
    }
    puts("PASS: counters");
    return 0;
}
