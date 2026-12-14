module {
  func.func @mxu0_matmul(%a: tensor<32x32xf8E4M3FN>, %w: tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16> {
    %v = "atlas_tile.mxu0_matmul"(%a, %w) : (tensor<32x32xf8E4M3FN>, tensor<32x32xf8E4M3FN>) -> tensor<32x32xbf16>
    func.return %v : tensor<32x32xbf16>
  }
}
