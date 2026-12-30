// Project physical rows and count overlap with one-row probes over each store.
#include "VReceiver.h"
#include <iostream>

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    VReceiver u;
    unsigned base, count, end, k, j;
    while (std::cin >> base >> count >> end >> k >> j) {
        u.rawK = k;
        u.rawJ = j;
        u.rawB = end;
        u.probe = 0;
        for (unsigned row = base; row < base + count; ++row) {
            u.rawAddr = row;
            u.eval();
            std::cout << u.r_0_mv << ' ' << unsigned(u.r_0_bank) << ' ' << u.r_0_offset
                      << ' ' << u.r_1_mv << ' ' << unsigned(u.r_1_bank) << ' ' << u.r_1_offset << '\n';
        }
        if (count)
            continue;
        unsigned small = 0, large = 0;
        for (unsigned row = 0; row < 16384; ++row) {
            u.probe = row;
            u.eval();
            if (row < 8192)
                small += u.r_0_hit;
            large += u.r_1_hit;
        }
        std::cout << u.r_0_end << ' ' << u.r_0_exFirst << ' ' << small << ' '
                  << u.r_1_end << ' ' << u.r_1_exFirst << ' ' << large << '\n';
    }
}
