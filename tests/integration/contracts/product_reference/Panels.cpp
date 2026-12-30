#include "VPanels.h"
#include <iostream>
int main() {
    VPanels dut;
    uint64_t a, b, c, d, e;
    int reset, start, expanded, quad, accept, stall, waiting, ka, kb, j;
    while (std::cin >> reset >> start >> expanded >> quad >> a >> b >> c >> d >> e
                    >> accept >> stall >> waiting >> ka >> kb >> j) {
        dut.reset = reset;
        dut.start = start;
        dut.expanded = expanded;
        dut.quad = quad;
        dut.bounds = a;
        dut.first = b;
        dut.endRow = c;
        dut.flags = d;
        dut.control = e;
        dut.accept = accept;
        dut.holdEx = stall;
        dut.waitingB = waiting;
        dut.ldA = ka;
        dut.ldB = kb;
        dut.ldJ = j;
        dut.clock = 0;
        dut.eval();
        std::cout << +dut.busy << " " << +dut.overlap << " " << dut.span << " "
                  << +dut.execute << " " << +dut.storing << " " << +dut.complete << " "
                  << dut.i << " " << dut.j << " " << dut.k << " " << +dut.op << " "
                  << dut.rs1 << " " << dut.rs2 << " " << +dut.eligible << "\n";
        dut.clock = 1;
        dut.eval();
    }
}
