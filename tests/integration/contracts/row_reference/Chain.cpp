#include "Vchain.h"
#include <deque>
#include <iostream>
#include <vector>
struct Req {
  unsigned long addr;
  unsigned row, ncols, copies, stride, repeats, id;
};
struct Beat {
  unsigned addr, src, size;
};
unsigned mem(unsigned x) { return ((x * 37) ^ (x >> 8) ^ 91) & 255; }
int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  std::ios::sync_with_stdio(false);
  int service = std::atoi(argv[1]);
  Vchain d;
  std::vector<Req> rows;
  std::deque<Beat> beats;
  Req x;
  while (std::cin >> x.addr >> x.row >> x.ncols >> x.copies >> x.stride >>
         x.repeats >> x.id)
    rows.push_back(x);
  size_t n = 0;
  unsigned quiet = 0, held = 0, outputs = 0;
  for (unsigned t = 0; t < 500000; t++) {
    d.clock = 0;
    d.reset = t < 3;
    d.valid = t >= 3 && n < rows.size();
    d.sink = service == 1 || (t * 3 + 1) % 7 < 3;
    if (d.valid) {
      auto r = rows[n];
      d.vaddr = r.addr;
      d.spaddr = r.row;
      d.ncols = r.ncols;
      d.copies = r.copies;
      d.stride = r.stride;
      d.repeats = r.repeats;
      d.cmd = r.id;
    }
    d.dvalid = !beats.empty();
    if (d.dvalid) {
      auto b = beats.front();
      d.dsrc = b.src;
      d.dsize = b.size;
      for (int i = 0; i < 4; i++) {
        unsigned a = b.addr + i * 4;
        d.ddata[i] = mem(a) | (mem(a + 1) << 8) | (mem(a + 2) << 16) |
                     (mem(a + 3) << 24);
      }
    }
    d.eval();
    if (!d.reset) {
      if (d.valid && d.ready)
        n++;
      if (d.dvalid && d.dready)
        beats.pop_front();
      if (d.avalid) {
        std::cout << "A " << d.aaddr << " " << int(d.asize) << "\n";
        for (unsigned off = 0; off < (1u << d.asize); off += 16)
          beats.push_back({d.aaddr + off, d.asrc, d.asize});
      }
      if (d.outvalid && !d.sink)
        held++;
      if (d.outvalid && d.sink) {
        outputs++;
        std::cout << "W " << d.addr << ' ' << d.mask << ' ' << int(d.last)
                  << ' ' << int(d.bytes_read) << ' ' << int(d.tag);
        for (int i = 0; i < 16; i++)
          if (d.mask & (1u << i))
            std::cout << ' ' << ((d.data[i / 4] >> (8 * (i % 4))) & 255);
        std::cout << '\n';
      }
      if (n == rows.size() && !d.avalid && !d.dvalid && !d.outvalid) {
        if (++quiet == 100) {
          std::cerr << "cycles=" << t + 1 << " stalled=" << held
                    << " outputs=" << outputs << "\n";
          d.final();
          return 0;
        }
      } else
        quiet = 0;
    }
    d.clock = 1;
    d.eval();
  }
  return 3;
}
