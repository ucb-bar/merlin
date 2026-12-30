#include "VOrderedPair.h"
#include <iostream>
int main() {
    VOrderedPair dut;
    int before, after;
    uint64_t a, b, c, d;
    while (std::cin >> before >> a >> b >> after >> c >> d) {
        dut.reset = 0;
        dut.earlier_inst_funct = before;
        dut.earlier_rs1 = a;
        dut.earlier_rs2 = b;
        dut.later_inst_funct = after;
        dut.later_rs1 = c;
        dut.later_rs2 = d;
        dut.clock = 0;
        dut.eval();
        std::cout << +dut.depends << " " << dut.lo << " " << dut.hi << " " << +dut.wraps << "\n";
        dut.clock = 1;
        dut.eval();
    }
}
