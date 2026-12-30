// Drive accepted split and join events. Each response describes the post-edge
// stack, including a deferred path if this is the first of two joins.
#include "VWarpScheduler.h"
#include <iostream>
#include <sys/resource.h>

int main(int argc, char **argv) {
    const rlimit noCore = {0, 0};
    if (setrlimit(RLIMIT_CORE, &noCore))
        return 1;
    Verilated::commandArgs(argc, argv);
    VWarpScheduler u;
    auto tick = [&]() {
        u.clock = 0;
        u.eval();
        u.clock = 1;
        u.eval();
        u.clock = 0;
        u.eval();
    };
    u.reset = 1;
    u.split = u.pop = u.wid = u.invertFlag = u.mask = u.rs1Mask = u.pc = 0;
    tick();
    u.reset = 0;
    unsigned warp, pc, mask, predicate, invert, pop;
    while (std::cin >> warp >> pc >> mask >> predicate >> invert >> pop) {
        u.wid = warp;
        u.pc = pc;
        u.mask = mask;
        u.rs1Mask = predicate;
        u.invertFlag = invert;
        u.pop = pop;
        u.split = !pop;
        std::cout << pc << ' ' << std::flush;
        tick();
        std::cout << unsigned(u.depth) << ' '
                  << (pop && u.resumeMask_valid ? u.resumeMask_bits : u.after) << ' '
                  << (u.resumePC_valid ? u.resumePC_bits : 0) << std::endl;
    }
}
