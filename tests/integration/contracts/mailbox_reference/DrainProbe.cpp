#include "VDrainProbe.h"
#include <iostream>

int main() {
    VDrainProbe d;
    int reset, alloc, send, marker, grant, admit, sink;
    int put, ack, source, loop, unrolled, rows;
    while (std::cin >> reset >> alloc >> send >> marker >> grant >> admit >> sink
                    >> put >> ack >> source >> loop >> unrolled >> rows) {
        d.reset = reset;
        d.alloc = alloc;
        d.rows = rows;
        d.send = send;
        d.marker = marker;
        d.grant = grant;
        d.admit = admit;
        d.sink = sink;
        d.put = put;
        d.ack = ack;
        d.source = source;
        d.loopValid = loop;
        d.unrolled = unrolled;
        d.clock = 0;
        d.eval();
        std::cout << +d.accepted << ' ' << +d.returned << ' ' << +d.retired
                  << ' ' << +d.issued << ' ' << +d.committed << ' ' << +d.value
                  << ' ' << +d.queued << ' ' << +d.busy << ' ' << +d.loops
                  << ' ' << +d.direct << ' ' << +d.outstanding << '\n';
        d.clock = 1;
        d.eval();
    }
    d.final();
}
