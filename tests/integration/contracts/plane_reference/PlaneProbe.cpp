#include "VPlaneProbe.h"
#include <array>
#include <cassert>
#include <iostream>

struct Reply {
    uint64_t base;
    int beats;
    int due;
};

int main() {
    VPlaneProbe d;
    std::array<Reply, 8> pending{};
    uint64_t a, b, x, y;
    int reset, command, enableCfg, held, wanted, pressure, t = 0, active = -1;
    while (std::cin >> reset >> command >> a >> b >> enableCfg >> x >> y
                    >> held >> wanted >> pressure) {
        d.reset = reset;
        d.command = command;
        d.first = a;
        d.second = b;
        d.enableCfg = enableCfg;
        d.configA = x;
        d.configB = y;
        d.held = held;
        d.wanted = wanted;
        if (reset) {
            pending.fill({});
            t = 0;
            active = -1;
        }
        // Later source IDs may finish first. Never interleave beats of a reply.
        if (active < 0) {
            for (int i = 0; i < 8; ++i)
                if (pending[i].beats && pending[i].due <= t)
                    active = i;
        }
        d.beat = active >= 0 && (!pressure || t % 5 != 2);
        d.source = active >= 0 ? active : 0;
        d.marker = pending[d.source].base;
        d.getReady = !pressure || t % 4 != 1;
        d.putReady = !pressure || t % 7 >= 3;
        d.clock = 0;
        d.eval();
        std::cout << +d.enqueued << ' ' << +d.started << ' ' << +d.configured
                  << ' ' << +d.request << ' ' << d.address << ' ' << +d.bytes
                  << ' ' << +d.tag << ' ' << +d.written << ' ' << +d.plane
                  << ' ' << d.destination << ' ' << d.data << ' ' << +d.live
                  << ' ' << +d.busy << ' ' << +d.landed << ' ' << +d.available
                  << ' ' << +d.bankState << ' ' << +d.beat << ' ' << +d.source << '\n';
        if (d.beat) {
            pending[active].base += 16;
            if (!--pending[active].beats)
                active = -1;
        }
        if (d.request && !reset) {
            assert(!pending[d.tag].beats);
            pending[d.tag] = {d.address & ~15ULL, (d.bytes + 15) / 16,
                              t + (pressure && d.tag == 0 ? 17 : 2)};
        }
        d.clock = 1;
        d.eval();
        ++t;
    }
    d.final();
}
