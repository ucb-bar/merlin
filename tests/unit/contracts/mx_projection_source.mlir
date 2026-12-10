module {
  func.func @main(%a: tensor<16x32xf8E4M3FN>, %sa: tensor<16x1xf8E8M0FNU>, %b: tensor<32x16xf8E4M3FN>, %sb: tensor<1x16xf8E8M0FNU>) -> tensor<16x16xbf16> {
    %ea = tensor.empty() : tensor<16x32xf32>
    %da = linalg.generic {indexing_maps = [affine_map<(m, k) -> (m, k)>, affine_map<(m, k) -> (m, k floordiv 32)>, affine_map<(m, k) -> (m, k)>], iterator_types = ["parallel", "parallel"]} ins(%a, %sa : tensor<16x32xf8E4M3FN>, tensor<16x1xf8E8M0FNU>) outs(%ea : tensor<16x32xf32>) {
    ^bb0(%x: f8E4M3FN, %s: f8E8M0FNU, %o: f32):
      %xf = arith.extf %x : f8E4M3FN to f32
      %sf = arith.extf %s : f8E8M0FNU to f32
      %v = arith.mulf %xf, %sf : f32
      linalg.yield %v : f32
    } -> tensor<16x32xf32>
    %eb = tensor.empty() : tensor<32x16xf32>
    %db = linalg.generic {indexing_maps = [affine_map<(k, n) -> (k, n)>, affine_map<(k, n) -> (k floordiv 32, n)>, affine_map<(k, n) -> (k, n)>], iterator_types = ["parallel", "parallel"]} ins(%b, %sb : tensor<32x16xf8E4M3FN>, tensor<1x16xf8E8M0FNU>) outs(%eb : tensor<32x16xf32>) {
    ^bb0(%x: f8E4M3FN, %s: f8E8M0FNU, %o: f32):
      %xf = arith.extf %x : f8E4M3FN to f32
      %sf = arith.extf %s : f8E8M0FNU to f32
      %v = arith.mulf %xf, %sf : f32
      linalg.yield %v : f32
    } -> tensor<32x16xf32>
    %zero = arith.constant 0.0 : f32
    %init = tensor.splat %zero : tensor<16x16xf32>
    %acc = linalg.generic {indexing_maps = [affine_map<(m, n, k) -> (m, k)>, affine_map<(m, n, k) -> (k, n)>, affine_map<(m, n, k) -> (m, n)>], iterator_types = ["parallel", "parallel", "reduction"]} ins(%da, %db : tensor<16x32xf32>, tensor<32x16xf32>) outs(%init : tensor<16x16xf32>) {
    ^bb0(%x: f32, %y: f32, %c: f32):
      %p = arith.mulf %x, %y : f32
      %s = arith.addf %c, %p : f32
      linalg.yield %s : f32
    } -> tensor<16x16xf32>
    %eo = tensor.empty() : tensor<16x16xbf16>
    %out = linalg.generic {indexing_maps = [affine_map<(m, n) -> (m, n)>, affine_map<(m, n) -> (m, n)>], iterator_types = ["parallel", "parallel"]} ins(%acc : tensor<16x16xf32>) outs(%eo : tensor<16x16xbf16>) {
    ^bb0(%x: f32, %o: bf16):
      %t = arith.truncf %x : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<16x16xbf16>
    func.return %out : tensor<16x16xbf16>
  }
}
