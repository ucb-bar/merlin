module {
  func.func @looped_matmul() -> !atlas.virtual_state attributes {atlas.input_dram_base = 2415919104 : i64, atlas.output_dram_base = 2416113664 : i64, atlas.output_dram_bytes = 49152 : i64} {
    %start = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %zero_m = arith.constant 0 : i32
    %abase = arith.constant -1879048192 : i32
    %ybase = arith.constant -1878853632 : i32
    cf.br ^m_header(%start, %zero_m, %abase, %ybase : !atlas.virtual_state, i32, i32, i32)
  ^m_header(%ms: !atlas.virtual_state, %m: i32, %arow: i32, %yrow: i32):
    %m_count = arith.constant 4 : i32
    %m_more = arith.cmpi ult, %m, %m_count : i32
    cf.cond_br %m_more, ^m_body(%ms : !atlas.virtual_state), ^done(%ms : !atlas.virtual_state)
  ^m_body(%mb: !atlas.virtual_state):
    %zero_n = arith.constant 0 : i32
    %wbase = arith.constant -1878970368 : i32
    cf.br ^n_header(%mb, %zero_n, %wbase, %yrow : !atlas.virtual_state, i32, i32, i32)
  ^n_header(%ns: !atlas.virtual_state, %n: i32, %wrow: i32, %ytile: i32):
    %n_count = arith.constant 6 : i32
    %n_more = arith.cmpi ult, %n, %n_count : i32
    cf.cond_br %n_more, ^n_body(%ns : !atlas.virtual_state), ^m_next(%ns : !atlas.virtual_state)
  ^n_body(%nb: !atlas.virtual_state):
    %first_bytes = arith.constant 1024 : i32
    %first_a_s, %first_a = "atlas.virtual_dma_load_fp8"(%nb, %arow, %first_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %first_w_s, %first_w = "atlas.virtual_dma_load_fp8"(%first_a_s, %wrow, %first_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %first_weight_s, %first_weight = "atlas.virtual_mxu_load_weight"(%first_w_s, %first_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %first_dot_s, %first_acc = "atlas.virtual_mxu_reset"(%first_weight_s, %first_a, %first_weight)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %first_result_s, %first_result = "atlas.virtual_mxu_readout_bf16"(%first_dot_s, %first_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %zero_k = arith.constant 0 : i32
    %a_step = arith.constant 1024 : i32
    %w_step = arith.constant 1024 : i32
    %afirst = arith.addi %arow, %a_step : i32
    %wfirst = arith.addi %wrow, %w_step : i32
    cf.br ^k_header(%first_result_s, %zero_k, %afirst, %wfirst, %first_result : !atlas.virtual_state, i32, i32, i32, !atlas.virtual_bf16)
  ^k_header(%ks: !atlas.virtual_state, %k: i32, %ap: i32, %wp: i32, %carried: !atlas.virtual_bf16):
    %k_count = arith.constant 18 : i32
    %k_more = arith.cmpi ult, %k, %k_count : i32
    cf.cond_br %k_more, ^k_body(%ks : !atlas.virtual_state), ^store(%ks, %carried : !atlas.virtual_state, !atlas.virtual_bf16)
  ^k_body(%kb: !atlas.virtual_state):
    %step_bytes = arith.constant 1024 : i32
    %step_a_s, %step_a = "atlas.virtual_dma_load_fp8"(%kb, %ap, %step_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %step_w_s, %step_w = "atlas.virtual_dma_load_fp8"(%step_a_s, %wp, %step_bytes)  : (!atlas.virtual_state, i32, i32) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %step_weight_s, %step_weight = "atlas.virtual_mxu_load_weight"(%step_w_s, %step_w) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %step_seed_s, %step_seed = "atlas.virtual_mxu_load_acc_bf16"(%step_weight_s, %carried) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_bf16) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %step_dot_s, %step_acc = "atlas.virtual_mxu_accumulate"(%step_seed_s, %step_a, %step_weight, %step_seed)  : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %step_result_s, %step_result = "atlas.virtual_mxu_readout_bf16"(%step_dot_s, %step_acc)  : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %one_k = arith.constant 1 : i32
    %kn = arith.addi %k, %one_k : i32
    %an = arith.addi %ap, %step_bytes : i32
    %wn = arith.addi %wp, %step_bytes : i32
    cf.br ^k_header(%step_result_s, %kn, %an, %wn, %step_result : !atlas.virtual_state, i32, i32, i32, !atlas.virtual_bf16)
  ^store(%ss: !atlas.virtual_state, %result: !atlas.virtual_bf16):
    %out_bytes = arith.constant 2048 : i32
    %stored = "atlas.virtual_dma_store_bf16"(%ss, %result, %ytile, %out_bytes)  : (!atlas.virtual_state, !atlas.virtual_bf16, i32, i32) -> !atlas.virtual_state
    %one_n = arith.constant 1 : i32
    %w_row_step = arith.constant 19456 : i32
    %nn = arith.addi %n, %one_n : i32
    %wnext = arith.addi %wrow, %w_row_step : i32
    %ynext = arith.addi %ytile, %out_bytes : i32
    cf.br ^n_header(%stored, %nn, %wnext, %ynext : !atlas.virtual_state, i32, i32, i32)
  ^m_next(%mn: !atlas.virtual_state):
    %one_m = arith.constant 1 : i32
    %a_row_step = arith.constant 19456 : i32
    %y_row_step = arith.constant 12288 : i32
    %mm = arith.addi %m, %one_m : i32
    %arow_next = arith.addi %arow, %a_row_step : i32
    %yrow_next = arith.addi %yrow, %y_row_step : i32
    cf.br ^m_header(%mn, %mm, %arow_next, %yrow_next : !atlas.virtual_state, i32, i32, i32)
  ^done(%end: !atlas.virtual_state):
    return %end : !atlas.virtual_state
  }
}
