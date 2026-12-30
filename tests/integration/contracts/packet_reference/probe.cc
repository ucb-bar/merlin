#include "vta.h"
#include <fstream>
#include <stdexcept>
#include <vector>

template <class T> std::vector<T> load_file(const char *path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  std::streamoff bytes = file.tellg();
  if (bytes <= 0 || bytes % sizeof(T))
    throw std::runtime_error(path);
  file.seekg(0);
  std::vector<T> image(bytes / sizeof(T));
  if (!file.read(reinterpret_cast<char *>(image.data()), bytes))
    throw std::runtime_error(path);
  return image;
}
// The external store truncates each accumulator to a byte. Also run the
// exported HLS primitive directly for the two-row arithmetic fixture.
void alu(insn_T, uop_T *, bus_T (*)[ACC_MAT_AXI_RATIO],
         bus_T (*)[INP_MAT_AXI_RATIO], bus_T (*)[WGT_MAT_AXI_RATIO],
         bus_T (*)[OUT_MAT_AXI_RATIO]);

int main(int argc, char **) {
  static_assert(sizeof(insn_T) == 16 && sizeof(uop_T) == 4 &&
                    sizeof(bus_T) == 8,
                "host layout");
  auto commands = load_file<insn_T>("packets.bin");
  auto uops = load_file<uop_T>("microcode.bin");
  auto x = load_file<bus_T>("input.bin"), w = load_file<bus_T>("weight.bin");
  auto seed = load_file<bus_T>("acc.bin"),
       output = load_file<bus_T>("output.bin");
  if (argc > 1) {
    bus_T acc[2][ACC_MAT_AXI_RATIO], out[2][OUT_MAT_AXI_RATIO];
    if (seed.size() != 2 * ACC_MAT_AXI_RATIO || commands.size() != 5)
      throw std::runtime_error("expected a two-row arithmetic fixture");
    for (size_t i = 0; i < seed.size(); ++i)
      acc[i / ACC_MAT_AXI_RATIO][i % ACC_MAT_AXI_RATIO] = seed[i];
    alu(commands[2], uops.data(), acc, nullptr, nullptr, out);
    std::ofstream dump("accumulator.bin", std::ios::binary);
    dump.write(reinterpret_cast<char *>(acc), sizeof(acc));
    if (!dump)
      return 1;
  }
  vta(commands.size(), commands.data(), uops.data(), x.data(), w.data(),
      seed.data(), output.data());
  std::ofstream result("actual.bin", std::ios::binary);
  result.write(reinterpret_cast<char *>(output.data()),
               output.size() * sizeof(bus_T));
  return !result.good();
}
