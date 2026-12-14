#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "TileDialect.h.inc"
#define GET_OP_CLASSES
#include "TileOps.h.inc"
#include "TileDialect.cpp.inc"
#define GET_OP_CLASSES
#include "TileOps.cpp.inc"
using namespace atlas_tile;
void Tile::initialize() {
  addOperations<
#define GET_OP_LIST
#include "TileOps.cpp.inc"
  >();
}
int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registry.insert<Tile, mlir::func::FuncDialect>();
  return mlir::asMainReturnCode(mlir::MlirOptMain(argc, argv, "Virtual tile verifier", registry));
}
