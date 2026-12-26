// Plays a trace.bin on NVDLA's SystemC C model.
//
// The file format is the one verif/verilator/nvdla.cpp reads, so the same program runs on the C model and on the Verilator build of
// the RTL. A register is polled until it has the awaited value, or until the model has nothing left to do that could change it. Exit
// status 0 means that every value came, and that every checksum and memory comparison matched.
//
// Several processes of the model drive its interrupt output, so its signal takes several writers. The destructors of the model are
// not safe to run, so the program leaves with _Exit.

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "NV_nvdla.h"

using scsim::cmod::NV_nvdla;

// Memory that starts with zeros, in pages.
struct Bytes {
    std::unordered_map<uint64_t, std::array<uint8_t, 4096>> pages;

    uint8_t &operator[](uint64_t address) { return pages[address / 4096][address % 4096]; }
};

struct Memory : sc_core::sc_module {
    tlm_utils::multi_passthrough_target_socket<Memory> port;
    Bytes bytes;

    explicit Memory(sc_core::sc_module_name name) : sc_module(name), port("port") {
        port.register_b_transport(this, &Memory::transport);
    }
    void transport(int, tlm::tlm_generic_payload &gp, sc_core::sc_time &) {
        const uint64_t base = gp.get_address();
        uint8_t *data = gp.get_data_ptr();
        const uint8_t *enable = gp.get_byte_enable_ptr();
        const unsigned lanes = gp.get_byte_enable_length();
        for (unsigned i = 0; i < gp.get_data_length(); i++) {
            if (gp.is_read()) {
                data[i] = bytes[base + i];
            } else if (!enable || !lanes || enable[i % lanes] == TLM_BYTE_ENABLED) {
                bytes[base + i] = data[i];
            }
        }
        gp.set_response_status(tlm::TLM_OK_RESPONSE);
    }
};

struct Player : sc_core::sc_module {
    SC_HAS_PROCESS(Player);
    tlm_utils::multi_passthrough_initiator_socket<Player> csb;
    sc_core::sc_in<bool> interrupt;
    Memory &dram;
    std::vector<uint8_t> trace;
    size_t at = 0;
    bool passed = true, finished = false;

    struct Check { uint32_t base, size, crc; bool compare; };
    std::map<uint32_t, uint32_t> pending;
    std::map<uint32_t, Check> checks;
    uint32_t status_register = 0, mask_register = 0;
    uint32_t polled = 0, awaited = 0, seen = 0;

    Player(sc_core::sc_module_name name, Memory &memory, std::vector<uint8_t> bytes)
        : sc_module(name), csb("csb"), interrupt("interrupt"), dram(memory), trace(std::move(bytes)) {
        SC_THREAD(run);
    }

    const uint8_t *take(size_t count) {
        if (at + count > trace.size()) {
            fprintf(stderr, "truncated trace\n");
            exit(2);
        }
        at += count;
        return trace.data() + at - count;
    }
    uint32_t word() {
        const uint8_t *b = take(4);
        return b[0] | b[1] << 8 | b[2] << 16 | uint32_t(b[3]) << 24;
    }

    // One access of the CSB port. The address counts 32-bit registers.
    uint32_t access(uint32_t address, uint32_t value, bool write) {
        tlm::tlm_generic_payload gp;
        sc_core::sc_time delay = sc_core::SC_ZERO_TIME;
        gp.set_command(write ? tlm::TLM_WRITE_COMMAND : tlm::TLM_READ_COMMAND);
        gp.set_address(uint64_t(address) << 2);
        gp.set_data_ptr(reinterpret_cast<uint8_t *>(&value));
        gp.set_data_length(4);
        csb->b_transport(gp, delay);
        wait(1, sc_core::SC_NS);
        return value;
    }

    void wait_for_interrupt() {
        if (!interrupt.read()) wait(sc_core::sc_time(100, sc_core::SC_MS), interrupt.posedge_event());
        if (!interrupt.read()) {
            printf("FAIL: no interrupt\n");
            passed = false;
        }
    }

    void check(const Check &c) {
        uint32_t crc = ~0u;
        for (uint32_t i = 0; i < c.size; i++) {
            crc ^= dram.bytes[c.base + i];
            for (int bit = 0; bit < 8; bit++) crc = crc >> 1 ^ (crc & 1 ? 0xEDB88320 : 0);
        }
        crc = ~crc;
        const bool same = crc == c.crc;
        printf("%s: checksum of %08x + %x is %08x, expected %08x\n", same ? "match" : "FAIL", c.base, c.size, crc, c.crc);
        passed &= same;
    }

    void dump(uint32_t base, const std::vector<uint8_t> &expected, const std::string &path) {
        std::ofstream out(path, std::ios::binary);
        size_t wrong = 0;
        for (size_t i = 0; i < expected.size(); i++) {
            const uint8_t got = dram.bytes[base + i];
            out.put(char(got));
            wrong += got != expected[i];
        }
        printf("%s: %zu of %zu bytes at %08x differ\n", wrong ? "FAIL" : "match", wrong, expected.size(), base);
        passed &= !wrong;
    }

    void run() {
        wait(100, sc_core::SC_NS);
        for (uint8_t command; (command = *take(1)) != 0xFF;) {
            switch (command) {
            case 1:
                wait_for_interrupt();
                break;
            case 2: {
                const uint32_t address = word(), data = word();
                access(address, data, true);
                break;
            }
            case 3: {
                const uint32_t address = word(), mask = word(), data = word();
                polled = address << 2;
                awaited = data;
                while (((seen = access(address, 0, false)) & mask) != (data & mask)) {
                    if (!sc_core::sc_pending_activity()) {
                        sc_core::sc_stop();
                        return;
                    }
                    wait(1, sc_core::SC_US);
                }
                break;
            }
            case 4: {
                const uint32_t address = word(), size = word();
                const uint8_t *data = take(size);
                const std::vector<uint8_t> expected(data, data + size);
                const uint32_t length = word();
                const uint8_t *path = take(length);
                dump(address, expected, std::string(path, path + length));
                break;
            }
            case 5: {
                const uint32_t address = word(), size = word();
                const uint8_t *data = take(size);
                for (uint32_t i = 0; i < size; i++) dram.bytes[address + i] = data[i];
                break;
            }
            case 6: {
                const uint32_t id = word();
                pending[id] = word();
                break;
            }
            case 7:
                status_register = word();
                mask_register = word();
                break;
            case 8: {
                const uint32_t id = word(), base = word(), size = word(), crc = word();
                checks[id] = {base, size, crc, true};
                break;
            }
            case 9:
                checks[word()] = {0, 0, 0, false};
                break;
            default:
                fprintf(stderr, "unknown trace command %d\n", command);
                exit(2);
            }
        }
        while (!pending.empty() && passed) {
            wait_for_interrupt();
            const uint32_t status = access(status_register, 0, false) & ~access(mask_register, 0, false);
            for (auto it = pending.begin(); it != pending.end();) {
                if ((status & it->second) != it->second) {
                    ++it;
                    continue;
                }
                access(status_register, it->second, true);
                if (checks[it->first].compare) check(checks[it->first]);
                it = pending.erase(it);
            }
        }
        finished = true;
        sc_core::sc_stop();
    }
};

int sc_main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s trace.bin\n", argv[0]);
        return 2;
    }
    std::ifstream file(argv[1], std::ios::binary);
    if (!file) {
        perror(argv[1]);
        return 2;
    }
    std::vector<uint8_t> trace((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

    sc_core::sc_signal<bool, sc_core::SC_UNCHECKED_WRITERS> interrupt("interrupt");
    Memory dram("dram"), sram("sram");
    NV_nvdla dla("nvdla");
    Player player("player", dram, std::move(trace));
    player.csb.bind(dla.nvdla_host_master_if);
    dla.nvdla_core2dbb_axi4.bind(dram.port);
    dla.nvdla_core2cvsram_axi4.bind(sram.port);
    dla.nvdla_intr(interrupt);
    player.interrupt(interrupt);
    sc_core::sc_start(sc_core::sc_time(10, sc_core::SC_SEC));
    const bool ok = player.finished && player.passed;
    if (!player.finished)
        printf("FAIL: the trace did not finish. Register %05x reads %08x, awaited %08x\n", player.polled, player.seen, player.awaited);
    printf("*** %s\n", ok ? "PASS" : "FAIL");
    fflush(stdout);
    _Exit(ok ? 0 : 1);
}
