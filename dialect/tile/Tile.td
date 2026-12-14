include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
def Tile : Dialect { let name = "atlas_tile"; let cppNamespace = "::atlas_tile"; }
def Tile_mxu0_matmul_T0 : RankedTensorOf<[F8E4M3FN], [CPred<"!::llvm::cast<::mlir::RankedTensorType>($_self).getEncoding() && ::llvm::cast<::mlir::RankedTensorType>($_self).getShape() == ::llvm::ArrayRef<int64_t>({32, 32})">]>;
def Tile_mxu0_matmul_T1 : RankedTensorOf<[F8E4M3FN], [CPred<"!::llvm::cast<::mlir::RankedTensorType>($_self).getEncoding() && ::llvm::cast<::mlir::RankedTensorType>($_self).getShape() == ::llvm::ArrayRef<int64_t>({32, 32})">]>;
def Tile_mxu0_matmul_T2 : RankedTensorOf<[BF16], [CPred<"!::llvm::cast<::mlir::RankedTensorType>($_self).getEncoding() && ::llvm::cast<::mlir::RankedTensorType>($_self).getShape() == ::llvm::ArrayRef<int64_t>({32, 32})">]>;
def Tile_mxu0_matmul : Op<Tile, "mxu0_matmul", [Pure]> {
  let arguments = (ins Tile_mxu0_matmul_T0:$lhs, Tile_mxu0_matmul_T1:$rhs);
  let results = (outs Tile_mxu0_matmul_T2:$value);
}
