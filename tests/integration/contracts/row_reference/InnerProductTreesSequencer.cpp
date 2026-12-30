#include "VInnerProductTreesSequencer.h"
#include <iostream>
#include <vector>
int main() {
  VInnerProductTreesSequencer d;
  auto tick = [&]() {
    d.clock = 0;
    d.eval();
    d.clock = 1;
    d.eval();
    d.clock = 0;
    d.eval();
  };
  d.reset = 1;
  d.io_cmd_valid = d.io_coreOut_valid = 0;
  tick();
  tick();
  d.reset = 0;
  for (int fn : {5, 6})
    for (int gap : {4, 5, 30, 31, 32, 35}) {
      std::vector<int> pipe(200, 0);
      int reads = 0, stores = 0, both = 0, writes = 0, omitted = 0, ret = 0;
      for (int t = 0; t < 100; t++) {
        d.io_cmd_valid = (t == 0 || t == gap);
        d.io_cmd_bits_op = t == 0 ? fn : 4;
        d.io_cmd_bits_weightSlot = 1;
        d.io_cmd_bits_accSel = 1;
        d.io_cmd_bits_mregId = t == 0 ? 6 : 10;
        d.io_coreOut_valid = pipe[t];
        d.eval();
        if (d.io_compute_valid)
          pipe[t + 2] = 1;
        reads += d.io_accComputeReadEn;
        stores += d.io_accStoreReadEn;
        both += d.io_accComputeReadEn && d.io_accStoreReadEn &&
                d.io_accComputeReadAddr_accSel == d.io_accStoreAddr_accSel;
        writes += d.io_accComputeWrite_valid;
        ret += d.io_mregWriteReq0_valid;
        tick();
      }
      std::cout << "fn " << fn << " pop delay " << gap << " compute reads "
                << reads << " pop reads " << stores << " conflicts " << both
                << " results " << writes << " pop writes " << ret << "\n";
      if (both != (fn == 6 && gap < 32 ? 32 - gap : 0) || writes != 32 ||
          stores != 32 || ret != 32)
        return 2;
    }
  for (int fn : {2, 4}) {
    int lo = 0, hi = 0;
    for (int t = 0; t < 70; t++) {
      d.io_cmd_valid = (t == 0);
      d.io_cmd_bits_op = fn;
      d.io_cmd_bits_accSel = 0;
      d.io_cmd_bits_mregId = 63;
      d.io_coreOut_valid = 0;
      d.eval();
      if (fn == 2) {
        lo += (d.io_mregReadReq0_valid && d.io_mregReadReq0_bits_mregId == 63);
        hi += (d.io_mregReadReq1_valid && d.io_mregReadReq1_bits_mregId == 0);
      } else {
        lo +=
            (d.io_mregWriteReq0_valid && d.io_mregWriteReq0_bits_mregId == 63);
        hi += (d.io_mregWriteReq1_valid && d.io_mregWriteReq1_bits_mregId == 0);
      }
      tick();
    }
    std::cout << "fn " << fn << " reg63 accesses " << lo << " reg0 accesses "
              << hi << "\n";
    if (lo != 32 || hi != 32)
      return 3;
  }
}
