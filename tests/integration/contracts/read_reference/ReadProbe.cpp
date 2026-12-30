#include "VReadProbe.h"
#include <iostream>

int main() {
    VReadProbe dut;
    for (int residue = 0; residue < 64; ++residue) {
        for (int remaining = 1; remaining <= 64; ++remaining) {
            dut.vaddr = 0x8080123400ULL + residue;
            dut.bytesLeft = remaining;
            dut.eval();
            std::cout << dut.vaddr << ' ' << remaining
                      << ' ' << dut.start_0 << ' ' << +dut.size_0
                      << ' ' << +dut.offset_0 << ' ' << +dut.payload_0
                      << ' ' << dut.start_1 << ' ' << +dut.size_1
                      << ' ' << +dut.offset_1 << ' ' << +dut.payload_1 << '\n';
        }
    }
    dut.final();
}
