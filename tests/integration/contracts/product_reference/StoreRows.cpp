#include "VStoreRows.h"
#include <iostream>
int main() {
    VStoreRows dut;
    int reset, quad, row;
    uint64_t a, b;
    while (std::cin >> reset >> quad >> a >> b >> row) {
        dut.reset = reset;
        dut.quad = quad;
        dut.a = a;
        dut.b = b;
        dut.row_counter = row;
        dut.clock = 0;
        dut.eval();
        std::cout << dut.first << " " << +dut.last << " " << +dut.chunk << "\n";
        dut.clock = 1;
        dut.eval();
    }
}
