// Compiler boundary audit for one K32 slice of the pretrained expert down.
// This virtual graph is intentionally NOT an admitted VMEM-only artifact:
// the current atlas-compile pipeline lowers both inputs and the output to DMA.
module {
  func.func @expert_down_boundary_probe() -> !atlas.virtual_state attributes {
    atlas.input_dram_base = 2415919104 : i64,
    atlas.output_dram_base = 2415923200 : i64
  } {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %s1, %a = "atlas.virtual_input_bf16"(%s0) {index = 0 : i32} : (!atlas.virtual_state) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s2, %w = "atlas.virtual_input_fp8"(%s1) {index = 1 : i32} : (!atlas.virtual_state) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed = "atlas.virtual_pack_fp8"(%a) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %dot = "atlas.virtual_mxu_matmul"(%packed, %w) {unit = 0 : i32} : (!atlas.virtual_fp8, !atlas.virtual_fp8) -> !atlas.virtual_bf16
    %factor = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %y = "atlas.virtual_vpu_binary"(%dot, %factor) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s3 = "atlas.virtual_output_bf16"(%s2, %y) {index = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s3 : !atlas.virtual_state
  }
}
