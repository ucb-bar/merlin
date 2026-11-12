// Pretrained M50 gate, M64 padded, N128, K720; both M blocks and distinct N tiles.
module {
  func.func @smolvla_gate_m64n128() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %activation_0_0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_2_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_3_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_4_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 137216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_5_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 137728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_6_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 138240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_7_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 138752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_8_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 139264 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_9_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 139776 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_10_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 140288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_11_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 140800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_12_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 141312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_13_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 141824 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_14_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 142336 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_15_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 142848 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_16_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 143360 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_17_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 143872 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_18_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 144384 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_19_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 144896 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_20_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 145408 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_21_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 145920 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_0_22_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 146432 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 146944 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 147456 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_2_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 147968 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_3_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 148480 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_4_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 148992 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_5_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 149504 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_6_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 150016 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_7_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 150528 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_8_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 151040 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_9_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 151552 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_10_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 152064 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_11_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 152576 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_12_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 153088 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_13_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 153600 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_14_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 154112 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_15_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 154624 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_16_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 155136 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_17_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 155648 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_18_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 156160 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_19_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 156672 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_20_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 157184 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_21_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 157696 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %activation_1_22_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 158208 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 158720 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 158976 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 159232 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 159488 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 159744 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 160000 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_6_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 160256 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_7_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 160512 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_8_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 160768 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_9_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 161024 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_10_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 161280 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_11_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 161536 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_12_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 161792 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_13_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 162048 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_14_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 162304 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_15_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 162560 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_16_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 162816 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_17_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 163072 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_18_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 163328 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_19_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 163584 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_20_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 163840 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_21_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 164096 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_0_22_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 164352 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 164608 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 164864 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 165120 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 165376 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 165632 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 165888 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_6_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166144 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_7_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166400 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_8_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166656 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_9_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 166912 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_10_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_11_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167424 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_12_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_13_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167936 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_14_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_15_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168448 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_16_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_17_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168960 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_18_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_19_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169472 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_20_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_21_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169984 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_1_22_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170496 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171008 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171264 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171520 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171776 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_6_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172032 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_7_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_8_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172544 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_9_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_10_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173056 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_11_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_12_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173568 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_13_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173824 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_14_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174080 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_15_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174336 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_16_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174592 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_17_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174848 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_18_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175104 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_19_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175360 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_20_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175616 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_21_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175872 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_2_22_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176128 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176384 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176640 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176896 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177152 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177408 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177664 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_6_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177920 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_7_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178176 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_8_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178432 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_9_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178688 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_10_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178944 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_11_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179200 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_12_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179456 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_13_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179712 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_14_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179968 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_15_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180224 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_16_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180480 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_17_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180736 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_18_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180992 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_19_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 181248 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_20_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 181504 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_21_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 181760 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %weight_3_22_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 182016 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %gate_output_0_0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 182272 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %gate_output_0_1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 182784 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %gate_output_0_2_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 183296 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %gate_output_0_3_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 183808 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %gate_output_1_0_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 184320 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %gate_output_1_1_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 184832 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %gate_output_1_2_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 185344 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %gate_output_1_3_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 185856 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %s1, %activation_0_0 = "atlas.virtual_restore"(%s0, %activation_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_0 = "atlas.virtual_pack_fp8"(%activation_0_0) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s2, %weight_0_0_m0 = "atlas.virtual_restore"(%s1, %weight_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s3, %weight_handle_0_0_0 = "atlas.virtual_mxu_load_weight"(%s2, %weight_0_0_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %acc_0_0_0 = "atlas.virtual_mxu_reset"(%s3, %packed_0_0, %weight_handle_0_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %weight_1_0_m0 = "atlas.virtual_restore"(%s4, %weight_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s6, %weight_handle_0_1_0 = "atlas.virtual_mxu_load_weight"(%s5, %weight_1_0_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s7, %acc_0_1_0 = "atlas.virtual_mxu_reset"(%s6, %packed_0_0, %weight_handle_0_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s8, %weight_2_0_m0 = "atlas.virtual_restore"(%s7, %weight_2_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s9, %weight_handle_0_2_0 = "atlas.virtual_mxu_load_weight"(%s8, %weight_2_0_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s10, %acc_0_2_0 = "atlas.virtual_mxu_reset"(%s9, %packed_0_0, %weight_handle_0_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s11, %weight_3_0_m0 = "atlas.virtual_restore"(%s10, %weight_3_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s12, %weight_handle_0_3_0 = "atlas.virtual_mxu_load_weight"(%s11, %weight_3_0_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s13, %acc_0_3_0 = "atlas.virtual_mxu_reset"(%s12, %packed_0_0, %weight_handle_0_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s14, %activation_0_1 = "atlas.virtual_restore"(%s13, %activation_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_1 = "atlas.virtual_pack_fp8"(%activation_0_1) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s15, %weight_0_1_m0 = "atlas.virtual_restore"(%s14, %weight_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s16, %weight_handle_0_0_1 = "atlas.virtual_mxu_load_weight"(%s15, %weight_0_1_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s17, %acc_0_0_1 = "atlas.virtual_mxu_accumulate"(%s16, %packed_0_1, %weight_handle_0_0_1, %acc_0_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s18, %weight_1_1_m0 = "atlas.virtual_restore"(%s17, %weight_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s19, %weight_handle_0_1_1 = "atlas.virtual_mxu_load_weight"(%s18, %weight_1_1_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s20, %acc_0_1_1 = "atlas.virtual_mxu_accumulate"(%s19, %packed_0_1, %weight_handle_0_1_1, %acc_0_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s21, %weight_2_1_m0 = "atlas.virtual_restore"(%s20, %weight_2_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s22, %weight_handle_0_2_1 = "atlas.virtual_mxu_load_weight"(%s21, %weight_2_1_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s23, %acc_0_2_1 = "atlas.virtual_mxu_accumulate"(%s22, %packed_0_1, %weight_handle_0_2_1, %acc_0_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s24, %weight_3_1_m0 = "atlas.virtual_restore"(%s23, %weight_3_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s25, %weight_handle_0_3_1 = "atlas.virtual_mxu_load_weight"(%s24, %weight_3_1_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s26, %acc_0_3_1 = "atlas.virtual_mxu_accumulate"(%s25, %packed_0_1, %weight_handle_0_3_1, %acc_0_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s27, %activation_0_2 = "atlas.virtual_restore"(%s26, %activation_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_2 = "atlas.virtual_pack_fp8"(%activation_0_2) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s28, %weight_0_2_m0 = "atlas.virtual_restore"(%s27, %weight_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s29, %weight_handle_0_0_2 = "atlas.virtual_mxu_load_weight"(%s28, %weight_0_2_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s30, %acc_0_0_2 = "atlas.virtual_mxu_accumulate"(%s29, %packed_0_2, %weight_handle_0_0_2, %acc_0_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s31, %weight_1_2_m0 = "atlas.virtual_restore"(%s30, %weight_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s32, %weight_handle_0_1_2 = "atlas.virtual_mxu_load_weight"(%s31, %weight_1_2_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s33, %acc_0_1_2 = "atlas.virtual_mxu_accumulate"(%s32, %packed_0_2, %weight_handle_0_1_2, %acc_0_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s34, %weight_2_2_m0 = "atlas.virtual_restore"(%s33, %weight_2_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s35, %weight_handle_0_2_2 = "atlas.virtual_mxu_load_weight"(%s34, %weight_2_2_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s36, %acc_0_2_2 = "atlas.virtual_mxu_accumulate"(%s35, %packed_0_2, %weight_handle_0_2_2, %acc_0_2_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s37, %weight_3_2_m0 = "atlas.virtual_restore"(%s36, %weight_3_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s38, %weight_handle_0_3_2 = "atlas.virtual_mxu_load_weight"(%s37, %weight_3_2_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s39, %acc_0_3_2 = "atlas.virtual_mxu_accumulate"(%s38, %packed_0_2, %weight_handle_0_3_2, %acc_0_3_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s40, %activation_0_3 = "atlas.virtual_restore"(%s39, %activation_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_3 = "atlas.virtual_pack_fp8"(%activation_0_3) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s41, %weight_0_3_m0 = "atlas.virtual_restore"(%s40, %weight_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s42, %weight_handle_0_0_3 = "atlas.virtual_mxu_load_weight"(%s41, %weight_0_3_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s43, %acc_0_0_3 = "atlas.virtual_mxu_accumulate"(%s42, %packed_0_3, %weight_handle_0_0_3, %acc_0_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s44, %weight_1_3_m0 = "atlas.virtual_restore"(%s43, %weight_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s45, %weight_handle_0_1_3 = "atlas.virtual_mxu_load_weight"(%s44, %weight_1_3_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s46, %acc_0_1_3 = "atlas.virtual_mxu_accumulate"(%s45, %packed_0_3, %weight_handle_0_1_3, %acc_0_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s47, %weight_2_3_m0 = "atlas.virtual_restore"(%s46, %weight_2_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s48, %weight_handle_0_2_3 = "atlas.virtual_mxu_load_weight"(%s47, %weight_2_3_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s49, %acc_0_2_3 = "atlas.virtual_mxu_accumulate"(%s48, %packed_0_3, %weight_handle_0_2_3, %acc_0_2_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s50, %weight_3_3_m0 = "atlas.virtual_restore"(%s49, %weight_3_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s51, %weight_handle_0_3_3 = "atlas.virtual_mxu_load_weight"(%s50, %weight_3_3_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s52, %acc_0_3_3 = "atlas.virtual_mxu_accumulate"(%s51, %packed_0_3, %weight_handle_0_3_3, %acc_0_3_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s53, %activation_0_4 = "atlas.virtual_restore"(%s52, %activation_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_4 = "atlas.virtual_pack_fp8"(%activation_0_4) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s54, %weight_0_4_m0 = "atlas.virtual_restore"(%s53, %weight_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s55, %weight_handle_0_0_4 = "atlas.virtual_mxu_load_weight"(%s54, %weight_0_4_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s56, %acc_0_0_4 = "atlas.virtual_mxu_accumulate"(%s55, %packed_0_4, %weight_handle_0_0_4, %acc_0_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s57, %weight_1_4_m0 = "atlas.virtual_restore"(%s56, %weight_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s58, %weight_handle_0_1_4 = "atlas.virtual_mxu_load_weight"(%s57, %weight_1_4_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s59, %acc_0_1_4 = "atlas.virtual_mxu_accumulate"(%s58, %packed_0_4, %weight_handle_0_1_4, %acc_0_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s60, %weight_2_4_m0 = "atlas.virtual_restore"(%s59, %weight_2_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s61, %weight_handle_0_2_4 = "atlas.virtual_mxu_load_weight"(%s60, %weight_2_4_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s62, %acc_0_2_4 = "atlas.virtual_mxu_accumulate"(%s61, %packed_0_4, %weight_handle_0_2_4, %acc_0_2_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s63, %weight_3_4_m0 = "atlas.virtual_restore"(%s62, %weight_3_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s64, %weight_handle_0_3_4 = "atlas.virtual_mxu_load_weight"(%s63, %weight_3_4_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s65, %acc_0_3_4 = "atlas.virtual_mxu_accumulate"(%s64, %packed_0_4, %weight_handle_0_3_4, %acc_0_3_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s66, %activation_0_5 = "atlas.virtual_restore"(%s65, %activation_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_5 = "atlas.virtual_pack_fp8"(%activation_0_5) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s67, %weight_0_5_m0 = "atlas.virtual_restore"(%s66, %weight_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s68, %weight_handle_0_0_5 = "atlas.virtual_mxu_load_weight"(%s67, %weight_0_5_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s69, %acc_0_0_5 = "atlas.virtual_mxu_accumulate"(%s68, %packed_0_5, %weight_handle_0_0_5, %acc_0_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s70, %weight_1_5_m0 = "atlas.virtual_restore"(%s69, %weight_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s71, %weight_handle_0_1_5 = "atlas.virtual_mxu_load_weight"(%s70, %weight_1_5_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s72, %acc_0_1_5 = "atlas.virtual_mxu_accumulate"(%s71, %packed_0_5, %weight_handle_0_1_5, %acc_0_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s73, %weight_2_5_m0 = "atlas.virtual_restore"(%s72, %weight_2_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s74, %weight_handle_0_2_5 = "atlas.virtual_mxu_load_weight"(%s73, %weight_2_5_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s75, %acc_0_2_5 = "atlas.virtual_mxu_accumulate"(%s74, %packed_0_5, %weight_handle_0_2_5, %acc_0_2_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s76, %weight_3_5_m0 = "atlas.virtual_restore"(%s75, %weight_3_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s77, %weight_handle_0_3_5 = "atlas.virtual_mxu_load_weight"(%s76, %weight_3_5_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s78, %acc_0_3_5 = "atlas.virtual_mxu_accumulate"(%s77, %packed_0_5, %weight_handle_0_3_5, %acc_0_3_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s79, %activation_0_6 = "atlas.virtual_restore"(%s78, %activation_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_6 = "atlas.virtual_pack_fp8"(%activation_0_6) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s80, %weight_0_6_m0 = "atlas.virtual_restore"(%s79, %weight_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s81, %weight_handle_0_0_6 = "atlas.virtual_mxu_load_weight"(%s80, %weight_0_6_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s82, %acc_0_0_6 = "atlas.virtual_mxu_accumulate"(%s81, %packed_0_6, %weight_handle_0_0_6, %acc_0_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s83, %weight_1_6_m0 = "atlas.virtual_restore"(%s82, %weight_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s84, %weight_handle_0_1_6 = "atlas.virtual_mxu_load_weight"(%s83, %weight_1_6_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s85, %acc_0_1_6 = "atlas.virtual_mxu_accumulate"(%s84, %packed_0_6, %weight_handle_0_1_6, %acc_0_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s86, %weight_2_6_m0 = "atlas.virtual_restore"(%s85, %weight_2_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s87, %weight_handle_0_2_6 = "atlas.virtual_mxu_load_weight"(%s86, %weight_2_6_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s88, %acc_0_2_6 = "atlas.virtual_mxu_accumulate"(%s87, %packed_0_6, %weight_handle_0_2_6, %acc_0_2_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s89, %weight_3_6_m0 = "atlas.virtual_restore"(%s88, %weight_3_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s90, %weight_handle_0_3_6 = "atlas.virtual_mxu_load_weight"(%s89, %weight_3_6_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s91, %acc_0_3_6 = "atlas.virtual_mxu_accumulate"(%s90, %packed_0_6, %weight_handle_0_3_6, %acc_0_3_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s92, %activation_0_7 = "atlas.virtual_restore"(%s91, %activation_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_7 = "atlas.virtual_pack_fp8"(%activation_0_7) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s93, %weight_0_7_m0 = "atlas.virtual_restore"(%s92, %weight_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s94, %weight_handle_0_0_7 = "atlas.virtual_mxu_load_weight"(%s93, %weight_0_7_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s95, %acc_0_0_7 = "atlas.virtual_mxu_accumulate"(%s94, %packed_0_7, %weight_handle_0_0_7, %acc_0_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s96, %weight_1_7_m0 = "atlas.virtual_restore"(%s95, %weight_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s97, %weight_handle_0_1_7 = "atlas.virtual_mxu_load_weight"(%s96, %weight_1_7_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s98, %acc_0_1_7 = "atlas.virtual_mxu_accumulate"(%s97, %packed_0_7, %weight_handle_0_1_7, %acc_0_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s99, %weight_2_7_m0 = "atlas.virtual_restore"(%s98, %weight_2_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s100, %weight_handle_0_2_7 = "atlas.virtual_mxu_load_weight"(%s99, %weight_2_7_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s101, %acc_0_2_7 = "atlas.virtual_mxu_accumulate"(%s100, %packed_0_7, %weight_handle_0_2_7, %acc_0_2_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s102, %weight_3_7_m0 = "atlas.virtual_restore"(%s101, %weight_3_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s103, %weight_handle_0_3_7 = "atlas.virtual_mxu_load_weight"(%s102, %weight_3_7_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s104, %acc_0_3_7 = "atlas.virtual_mxu_accumulate"(%s103, %packed_0_7, %weight_handle_0_3_7, %acc_0_3_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s105, %activation_0_8 = "atlas.virtual_restore"(%s104, %activation_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_8 = "atlas.virtual_pack_fp8"(%activation_0_8) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s106, %weight_0_8_m0 = "atlas.virtual_restore"(%s105, %weight_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s107, %weight_handle_0_0_8 = "atlas.virtual_mxu_load_weight"(%s106, %weight_0_8_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s108, %acc_0_0_8 = "atlas.virtual_mxu_accumulate"(%s107, %packed_0_8, %weight_handle_0_0_8, %acc_0_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s109, %weight_1_8_m0 = "atlas.virtual_restore"(%s108, %weight_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s110, %weight_handle_0_1_8 = "atlas.virtual_mxu_load_weight"(%s109, %weight_1_8_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s111, %acc_0_1_8 = "atlas.virtual_mxu_accumulate"(%s110, %packed_0_8, %weight_handle_0_1_8, %acc_0_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s112, %weight_2_8_m0 = "atlas.virtual_restore"(%s111, %weight_2_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s113, %weight_handle_0_2_8 = "atlas.virtual_mxu_load_weight"(%s112, %weight_2_8_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s114, %acc_0_2_8 = "atlas.virtual_mxu_accumulate"(%s113, %packed_0_8, %weight_handle_0_2_8, %acc_0_2_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s115, %weight_3_8_m0 = "atlas.virtual_restore"(%s114, %weight_3_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s116, %weight_handle_0_3_8 = "atlas.virtual_mxu_load_weight"(%s115, %weight_3_8_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s117, %acc_0_3_8 = "atlas.virtual_mxu_accumulate"(%s116, %packed_0_8, %weight_handle_0_3_8, %acc_0_3_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s118, %activation_0_9 = "atlas.virtual_restore"(%s117, %activation_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_9 = "atlas.virtual_pack_fp8"(%activation_0_9) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s119, %weight_0_9_m0 = "atlas.virtual_restore"(%s118, %weight_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s120, %weight_handle_0_0_9 = "atlas.virtual_mxu_load_weight"(%s119, %weight_0_9_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s121, %acc_0_0_9 = "atlas.virtual_mxu_accumulate"(%s120, %packed_0_9, %weight_handle_0_0_9, %acc_0_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s122, %weight_1_9_m0 = "atlas.virtual_restore"(%s121, %weight_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s123, %weight_handle_0_1_9 = "atlas.virtual_mxu_load_weight"(%s122, %weight_1_9_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s124, %acc_0_1_9 = "atlas.virtual_mxu_accumulate"(%s123, %packed_0_9, %weight_handle_0_1_9, %acc_0_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s125, %weight_2_9_m0 = "atlas.virtual_restore"(%s124, %weight_2_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s126, %weight_handle_0_2_9 = "atlas.virtual_mxu_load_weight"(%s125, %weight_2_9_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s127, %acc_0_2_9 = "atlas.virtual_mxu_accumulate"(%s126, %packed_0_9, %weight_handle_0_2_9, %acc_0_2_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s128, %weight_3_9_m0 = "atlas.virtual_restore"(%s127, %weight_3_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s129, %weight_handle_0_3_9 = "atlas.virtual_mxu_load_weight"(%s128, %weight_3_9_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s130, %acc_0_3_9 = "atlas.virtual_mxu_accumulate"(%s129, %packed_0_9, %weight_handle_0_3_9, %acc_0_3_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s131, %activation_0_10 = "atlas.virtual_restore"(%s130, %activation_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_10 = "atlas.virtual_pack_fp8"(%activation_0_10) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s132, %weight_0_10_m0 = "atlas.virtual_restore"(%s131, %weight_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s133, %weight_handle_0_0_10 = "atlas.virtual_mxu_load_weight"(%s132, %weight_0_10_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s134, %acc_0_0_10 = "atlas.virtual_mxu_accumulate"(%s133, %packed_0_10, %weight_handle_0_0_10, %acc_0_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s135, %weight_1_10_m0 = "atlas.virtual_restore"(%s134, %weight_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s136, %weight_handle_0_1_10 = "atlas.virtual_mxu_load_weight"(%s135, %weight_1_10_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s137, %acc_0_1_10 = "atlas.virtual_mxu_accumulate"(%s136, %packed_0_10, %weight_handle_0_1_10, %acc_0_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s138, %weight_2_10_m0 = "atlas.virtual_restore"(%s137, %weight_2_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s139, %weight_handle_0_2_10 = "atlas.virtual_mxu_load_weight"(%s138, %weight_2_10_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s140, %acc_0_2_10 = "atlas.virtual_mxu_accumulate"(%s139, %packed_0_10, %weight_handle_0_2_10, %acc_0_2_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s141, %weight_3_10_m0 = "atlas.virtual_restore"(%s140, %weight_3_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s142, %weight_handle_0_3_10 = "atlas.virtual_mxu_load_weight"(%s141, %weight_3_10_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s143, %acc_0_3_10 = "atlas.virtual_mxu_accumulate"(%s142, %packed_0_10, %weight_handle_0_3_10, %acc_0_3_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s144, %activation_0_11 = "atlas.virtual_restore"(%s143, %activation_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_11 = "atlas.virtual_pack_fp8"(%activation_0_11) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s145, %weight_0_11_m0 = "atlas.virtual_restore"(%s144, %weight_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s146, %weight_handle_0_0_11 = "atlas.virtual_mxu_load_weight"(%s145, %weight_0_11_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s147, %acc_0_0_11 = "atlas.virtual_mxu_accumulate"(%s146, %packed_0_11, %weight_handle_0_0_11, %acc_0_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s148, %weight_1_11_m0 = "atlas.virtual_restore"(%s147, %weight_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s149, %weight_handle_0_1_11 = "atlas.virtual_mxu_load_weight"(%s148, %weight_1_11_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s150, %acc_0_1_11 = "atlas.virtual_mxu_accumulate"(%s149, %packed_0_11, %weight_handle_0_1_11, %acc_0_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s151, %weight_2_11_m0 = "atlas.virtual_restore"(%s150, %weight_2_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s152, %weight_handle_0_2_11 = "atlas.virtual_mxu_load_weight"(%s151, %weight_2_11_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s153, %acc_0_2_11 = "atlas.virtual_mxu_accumulate"(%s152, %packed_0_11, %weight_handle_0_2_11, %acc_0_2_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s154, %weight_3_11_m0 = "atlas.virtual_restore"(%s153, %weight_3_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s155, %weight_handle_0_3_11 = "atlas.virtual_mxu_load_weight"(%s154, %weight_3_11_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s156, %acc_0_3_11 = "atlas.virtual_mxu_accumulate"(%s155, %packed_0_11, %weight_handle_0_3_11, %acc_0_3_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s157, %activation_0_12 = "atlas.virtual_restore"(%s156, %activation_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_12 = "atlas.virtual_pack_fp8"(%activation_0_12) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s158, %weight_0_12_m0 = "atlas.virtual_restore"(%s157, %weight_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s159, %weight_handle_0_0_12 = "atlas.virtual_mxu_load_weight"(%s158, %weight_0_12_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s160, %acc_0_0_12 = "atlas.virtual_mxu_accumulate"(%s159, %packed_0_12, %weight_handle_0_0_12, %acc_0_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s161, %weight_1_12_m0 = "atlas.virtual_restore"(%s160, %weight_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s162, %weight_handle_0_1_12 = "atlas.virtual_mxu_load_weight"(%s161, %weight_1_12_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s163, %acc_0_1_12 = "atlas.virtual_mxu_accumulate"(%s162, %packed_0_12, %weight_handle_0_1_12, %acc_0_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s164, %weight_2_12_m0 = "atlas.virtual_restore"(%s163, %weight_2_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s165, %weight_handle_0_2_12 = "atlas.virtual_mxu_load_weight"(%s164, %weight_2_12_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s166, %acc_0_2_12 = "atlas.virtual_mxu_accumulate"(%s165, %packed_0_12, %weight_handle_0_2_12, %acc_0_2_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s167, %weight_3_12_m0 = "atlas.virtual_restore"(%s166, %weight_3_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s168, %weight_handle_0_3_12 = "atlas.virtual_mxu_load_weight"(%s167, %weight_3_12_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s169, %acc_0_3_12 = "atlas.virtual_mxu_accumulate"(%s168, %packed_0_12, %weight_handle_0_3_12, %acc_0_3_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s170, %activation_0_13 = "atlas.virtual_restore"(%s169, %activation_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_13 = "atlas.virtual_pack_fp8"(%activation_0_13) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s171, %weight_0_13_m0 = "atlas.virtual_restore"(%s170, %weight_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s172, %weight_handle_0_0_13 = "atlas.virtual_mxu_load_weight"(%s171, %weight_0_13_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s173, %acc_0_0_13 = "atlas.virtual_mxu_accumulate"(%s172, %packed_0_13, %weight_handle_0_0_13, %acc_0_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s174, %weight_1_13_m0 = "atlas.virtual_restore"(%s173, %weight_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s175, %weight_handle_0_1_13 = "atlas.virtual_mxu_load_weight"(%s174, %weight_1_13_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s176, %acc_0_1_13 = "atlas.virtual_mxu_accumulate"(%s175, %packed_0_13, %weight_handle_0_1_13, %acc_0_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s177, %weight_2_13_m0 = "atlas.virtual_restore"(%s176, %weight_2_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s178, %weight_handle_0_2_13 = "atlas.virtual_mxu_load_weight"(%s177, %weight_2_13_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s179, %acc_0_2_13 = "atlas.virtual_mxu_accumulate"(%s178, %packed_0_13, %weight_handle_0_2_13, %acc_0_2_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s180, %weight_3_13_m0 = "atlas.virtual_restore"(%s179, %weight_3_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s181, %weight_handle_0_3_13 = "atlas.virtual_mxu_load_weight"(%s180, %weight_3_13_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s182, %acc_0_3_13 = "atlas.virtual_mxu_accumulate"(%s181, %packed_0_13, %weight_handle_0_3_13, %acc_0_3_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s183, %activation_0_14 = "atlas.virtual_restore"(%s182, %activation_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_14 = "atlas.virtual_pack_fp8"(%activation_0_14) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s184, %weight_0_14_m0 = "atlas.virtual_restore"(%s183, %weight_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s185, %weight_handle_0_0_14 = "atlas.virtual_mxu_load_weight"(%s184, %weight_0_14_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s186, %acc_0_0_14 = "atlas.virtual_mxu_accumulate"(%s185, %packed_0_14, %weight_handle_0_0_14, %acc_0_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s187, %weight_1_14_m0 = "atlas.virtual_restore"(%s186, %weight_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s188, %weight_handle_0_1_14 = "atlas.virtual_mxu_load_weight"(%s187, %weight_1_14_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s189, %acc_0_1_14 = "atlas.virtual_mxu_accumulate"(%s188, %packed_0_14, %weight_handle_0_1_14, %acc_0_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s190, %weight_2_14_m0 = "atlas.virtual_restore"(%s189, %weight_2_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s191, %weight_handle_0_2_14 = "atlas.virtual_mxu_load_weight"(%s190, %weight_2_14_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s192, %acc_0_2_14 = "atlas.virtual_mxu_accumulate"(%s191, %packed_0_14, %weight_handle_0_2_14, %acc_0_2_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s193, %weight_3_14_m0 = "atlas.virtual_restore"(%s192, %weight_3_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s194, %weight_handle_0_3_14 = "atlas.virtual_mxu_load_weight"(%s193, %weight_3_14_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s195, %acc_0_3_14 = "atlas.virtual_mxu_accumulate"(%s194, %packed_0_14, %weight_handle_0_3_14, %acc_0_3_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s196, %activation_0_15 = "atlas.virtual_restore"(%s195, %activation_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_15 = "atlas.virtual_pack_fp8"(%activation_0_15) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s197, %weight_0_15_m0 = "atlas.virtual_restore"(%s196, %weight_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s198, %weight_handle_0_0_15 = "atlas.virtual_mxu_load_weight"(%s197, %weight_0_15_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s199, %acc_0_0_15 = "atlas.virtual_mxu_accumulate"(%s198, %packed_0_15, %weight_handle_0_0_15, %acc_0_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s200, %weight_1_15_m0 = "atlas.virtual_restore"(%s199, %weight_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s201, %weight_handle_0_1_15 = "atlas.virtual_mxu_load_weight"(%s200, %weight_1_15_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s202, %acc_0_1_15 = "atlas.virtual_mxu_accumulate"(%s201, %packed_0_15, %weight_handle_0_1_15, %acc_0_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s203, %weight_2_15_m0 = "atlas.virtual_restore"(%s202, %weight_2_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s204, %weight_handle_0_2_15 = "atlas.virtual_mxu_load_weight"(%s203, %weight_2_15_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s205, %acc_0_2_15 = "atlas.virtual_mxu_accumulate"(%s204, %packed_0_15, %weight_handle_0_2_15, %acc_0_2_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s206, %weight_3_15_m0 = "atlas.virtual_restore"(%s205, %weight_3_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s207, %weight_handle_0_3_15 = "atlas.virtual_mxu_load_weight"(%s206, %weight_3_15_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s208, %acc_0_3_15 = "atlas.virtual_mxu_accumulate"(%s207, %packed_0_15, %weight_handle_0_3_15, %acc_0_3_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s209, %activation_0_16 = "atlas.virtual_restore"(%s208, %activation_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_16 = "atlas.virtual_pack_fp8"(%activation_0_16) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s210, %weight_0_16_m0 = "atlas.virtual_restore"(%s209, %weight_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s211, %weight_handle_0_0_16 = "atlas.virtual_mxu_load_weight"(%s210, %weight_0_16_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s212, %acc_0_0_16 = "atlas.virtual_mxu_accumulate"(%s211, %packed_0_16, %weight_handle_0_0_16, %acc_0_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s213, %weight_1_16_m0 = "atlas.virtual_restore"(%s212, %weight_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s214, %weight_handle_0_1_16 = "atlas.virtual_mxu_load_weight"(%s213, %weight_1_16_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s215, %acc_0_1_16 = "atlas.virtual_mxu_accumulate"(%s214, %packed_0_16, %weight_handle_0_1_16, %acc_0_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s216, %weight_2_16_m0 = "atlas.virtual_restore"(%s215, %weight_2_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s217, %weight_handle_0_2_16 = "atlas.virtual_mxu_load_weight"(%s216, %weight_2_16_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s218, %acc_0_2_16 = "atlas.virtual_mxu_accumulate"(%s217, %packed_0_16, %weight_handle_0_2_16, %acc_0_2_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s219, %weight_3_16_m0 = "atlas.virtual_restore"(%s218, %weight_3_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s220, %weight_handle_0_3_16 = "atlas.virtual_mxu_load_weight"(%s219, %weight_3_16_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s221, %acc_0_3_16 = "atlas.virtual_mxu_accumulate"(%s220, %packed_0_16, %weight_handle_0_3_16, %acc_0_3_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s222, %activation_0_17 = "atlas.virtual_restore"(%s221, %activation_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_17 = "atlas.virtual_pack_fp8"(%activation_0_17) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s223, %weight_0_17_m0 = "atlas.virtual_restore"(%s222, %weight_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s224, %weight_handle_0_0_17 = "atlas.virtual_mxu_load_weight"(%s223, %weight_0_17_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s225, %acc_0_0_17 = "atlas.virtual_mxu_accumulate"(%s224, %packed_0_17, %weight_handle_0_0_17, %acc_0_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s226, %weight_1_17_m0 = "atlas.virtual_restore"(%s225, %weight_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s227, %weight_handle_0_1_17 = "atlas.virtual_mxu_load_weight"(%s226, %weight_1_17_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s228, %acc_0_1_17 = "atlas.virtual_mxu_accumulate"(%s227, %packed_0_17, %weight_handle_0_1_17, %acc_0_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s229, %weight_2_17_m0 = "atlas.virtual_restore"(%s228, %weight_2_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s230, %weight_handle_0_2_17 = "atlas.virtual_mxu_load_weight"(%s229, %weight_2_17_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s231, %acc_0_2_17 = "atlas.virtual_mxu_accumulate"(%s230, %packed_0_17, %weight_handle_0_2_17, %acc_0_2_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s232, %weight_3_17_m0 = "atlas.virtual_restore"(%s231, %weight_3_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s233, %weight_handle_0_3_17 = "atlas.virtual_mxu_load_weight"(%s232, %weight_3_17_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s234, %acc_0_3_17 = "atlas.virtual_mxu_accumulate"(%s233, %packed_0_17, %weight_handle_0_3_17, %acc_0_3_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s235, %activation_0_18 = "atlas.virtual_restore"(%s234, %activation_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_18 = "atlas.virtual_pack_fp8"(%activation_0_18) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s236, %weight_0_18_m0 = "atlas.virtual_restore"(%s235, %weight_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s237, %weight_handle_0_0_18 = "atlas.virtual_mxu_load_weight"(%s236, %weight_0_18_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s238, %acc_0_0_18 = "atlas.virtual_mxu_accumulate"(%s237, %packed_0_18, %weight_handle_0_0_18, %acc_0_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s239, %weight_1_18_m0 = "atlas.virtual_restore"(%s238, %weight_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s240, %weight_handle_0_1_18 = "atlas.virtual_mxu_load_weight"(%s239, %weight_1_18_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s241, %acc_0_1_18 = "atlas.virtual_mxu_accumulate"(%s240, %packed_0_18, %weight_handle_0_1_18, %acc_0_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s242, %weight_2_18_m0 = "atlas.virtual_restore"(%s241, %weight_2_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s243, %weight_handle_0_2_18 = "atlas.virtual_mxu_load_weight"(%s242, %weight_2_18_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s244, %acc_0_2_18 = "atlas.virtual_mxu_accumulate"(%s243, %packed_0_18, %weight_handle_0_2_18, %acc_0_2_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s245, %weight_3_18_m0 = "atlas.virtual_restore"(%s244, %weight_3_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s246, %weight_handle_0_3_18 = "atlas.virtual_mxu_load_weight"(%s245, %weight_3_18_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s247, %acc_0_3_18 = "atlas.virtual_mxu_accumulate"(%s246, %packed_0_18, %weight_handle_0_3_18, %acc_0_3_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s248, %activation_0_19 = "atlas.virtual_restore"(%s247, %activation_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_19 = "atlas.virtual_pack_fp8"(%activation_0_19) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s249, %weight_0_19_m0 = "atlas.virtual_restore"(%s248, %weight_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s250, %weight_handle_0_0_19 = "atlas.virtual_mxu_load_weight"(%s249, %weight_0_19_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s251, %acc_0_0_19 = "atlas.virtual_mxu_accumulate"(%s250, %packed_0_19, %weight_handle_0_0_19, %acc_0_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s252, %weight_1_19_m0 = "atlas.virtual_restore"(%s251, %weight_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s253, %weight_handle_0_1_19 = "atlas.virtual_mxu_load_weight"(%s252, %weight_1_19_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s254, %acc_0_1_19 = "atlas.virtual_mxu_accumulate"(%s253, %packed_0_19, %weight_handle_0_1_19, %acc_0_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s255, %weight_2_19_m0 = "atlas.virtual_restore"(%s254, %weight_2_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s256, %weight_handle_0_2_19 = "atlas.virtual_mxu_load_weight"(%s255, %weight_2_19_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s257, %acc_0_2_19 = "atlas.virtual_mxu_accumulate"(%s256, %packed_0_19, %weight_handle_0_2_19, %acc_0_2_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s258, %weight_3_19_m0 = "atlas.virtual_restore"(%s257, %weight_3_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s259, %weight_handle_0_3_19 = "atlas.virtual_mxu_load_weight"(%s258, %weight_3_19_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s260, %acc_0_3_19 = "atlas.virtual_mxu_accumulate"(%s259, %packed_0_19, %weight_handle_0_3_19, %acc_0_3_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s261, %activation_0_20 = "atlas.virtual_restore"(%s260, %activation_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_20 = "atlas.virtual_pack_fp8"(%activation_0_20) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s262, %weight_0_20_m0 = "atlas.virtual_restore"(%s261, %weight_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s263, %weight_handle_0_0_20 = "atlas.virtual_mxu_load_weight"(%s262, %weight_0_20_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s264, %acc_0_0_20 = "atlas.virtual_mxu_accumulate"(%s263, %packed_0_20, %weight_handle_0_0_20, %acc_0_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s265, %weight_1_20_m0 = "atlas.virtual_restore"(%s264, %weight_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s266, %weight_handle_0_1_20 = "atlas.virtual_mxu_load_weight"(%s265, %weight_1_20_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s267, %acc_0_1_20 = "atlas.virtual_mxu_accumulate"(%s266, %packed_0_20, %weight_handle_0_1_20, %acc_0_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s268, %weight_2_20_m0 = "atlas.virtual_restore"(%s267, %weight_2_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s269, %weight_handle_0_2_20 = "atlas.virtual_mxu_load_weight"(%s268, %weight_2_20_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s270, %acc_0_2_20 = "atlas.virtual_mxu_accumulate"(%s269, %packed_0_20, %weight_handle_0_2_20, %acc_0_2_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s271, %weight_3_20_m0 = "atlas.virtual_restore"(%s270, %weight_3_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s272, %weight_handle_0_3_20 = "atlas.virtual_mxu_load_weight"(%s271, %weight_3_20_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s273, %acc_0_3_20 = "atlas.virtual_mxu_accumulate"(%s272, %packed_0_20, %weight_handle_0_3_20, %acc_0_3_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s274, %activation_0_21 = "atlas.virtual_restore"(%s273, %activation_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_21 = "atlas.virtual_pack_fp8"(%activation_0_21) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s275, %weight_0_21_m0 = "atlas.virtual_restore"(%s274, %weight_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s276, %weight_handle_0_0_21 = "atlas.virtual_mxu_load_weight"(%s275, %weight_0_21_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s277, %acc_0_0_21 = "atlas.virtual_mxu_accumulate"(%s276, %packed_0_21, %weight_handle_0_0_21, %acc_0_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s278, %weight_1_21_m0 = "atlas.virtual_restore"(%s277, %weight_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s279, %weight_handle_0_1_21 = "atlas.virtual_mxu_load_weight"(%s278, %weight_1_21_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s280, %acc_0_1_21 = "atlas.virtual_mxu_accumulate"(%s279, %packed_0_21, %weight_handle_0_1_21, %acc_0_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s281, %weight_2_21_m0 = "atlas.virtual_restore"(%s280, %weight_2_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s282, %weight_handle_0_2_21 = "atlas.virtual_mxu_load_weight"(%s281, %weight_2_21_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s283, %acc_0_2_21 = "atlas.virtual_mxu_accumulate"(%s282, %packed_0_21, %weight_handle_0_2_21, %acc_0_2_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s284, %weight_3_21_m0 = "atlas.virtual_restore"(%s283, %weight_3_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s285, %weight_handle_0_3_21 = "atlas.virtual_mxu_load_weight"(%s284, %weight_3_21_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s286, %acc_0_3_21 = "atlas.virtual_mxu_accumulate"(%s285, %packed_0_21, %weight_handle_0_3_21, %acc_0_3_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s287, %activation_0_22 = "atlas.virtual_restore"(%s286, %activation_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_22 = "atlas.virtual_pack_fp8"(%activation_0_22) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s288, %weight_0_22_m0 = "atlas.virtual_restore"(%s287, %weight_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s289, %weight_handle_0_0_22 = "atlas.virtual_mxu_load_weight"(%s288, %weight_0_22_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s290, %acc_0_0_22 = "atlas.virtual_mxu_accumulate"(%s289, %packed_0_22, %weight_handle_0_0_22, %acc_0_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s291, %weight_1_22_m0 = "atlas.virtual_restore"(%s290, %weight_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s292, %weight_handle_0_1_22 = "atlas.virtual_mxu_load_weight"(%s291, %weight_1_22_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s293, %acc_0_1_22 = "atlas.virtual_mxu_accumulate"(%s292, %packed_0_22, %weight_handle_0_1_22, %acc_0_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s294, %weight_2_22_m0 = "atlas.virtual_restore"(%s293, %weight_2_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s295, %weight_handle_0_2_22 = "atlas.virtual_mxu_load_weight"(%s294, %weight_2_22_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s296, %acc_0_2_22 = "atlas.virtual_mxu_accumulate"(%s295, %packed_0_22, %weight_handle_0_2_22, %acc_0_2_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s297, %weight_3_22_m0 = "atlas.virtual_restore"(%s296, %weight_3_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s298, %weight_handle_0_3_22 = "atlas.virtual_mxu_load_weight"(%s297, %weight_3_22_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s299, %acc_0_3_22 = "atlas.virtual_mxu_accumulate"(%s298, %packed_0_22, %weight_handle_0_3_22, %acc_0_3_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %scale_0 = "atlas.virtual_vpu_splat"() {bits = 13952 : i32} : () -> !atlas.virtual_bf16
    %s300, %raw_result_0_0 = "atlas.virtual_mxu_readout_bf16"(%s299, %acc_0_0_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_0 = "atlas.virtual_vpu_binary"(%raw_result_0_0, %scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s301 = "atlas.virtual_save"(%s300, %gate_output_0_0_slot, %gate_output_0_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s302, %raw_result_0_1 = "atlas.virtual_mxu_readout_bf16"(%s301, %acc_0_1_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_1 = "atlas.virtual_vpu_binary"(%raw_result_0_1, %scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s303 = "atlas.virtual_save"(%s302, %gate_output_0_1_slot, %gate_output_0_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s304, %raw_result_0_2 = "atlas.virtual_mxu_readout_bf16"(%s303, %acc_0_2_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_2 = "atlas.virtual_vpu_binary"(%raw_result_0_2, %scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s305 = "atlas.virtual_save"(%s304, %gate_output_0_2_slot, %gate_output_0_2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s306, %raw_result_0_3 = "atlas.virtual_mxu_readout_bf16"(%s305, %acc_0_3_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_3 = "atlas.virtual_vpu_binary"(%raw_result_0_3, %scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s307 = "atlas.virtual_save"(%s306, %gate_output_0_3_slot, %gate_output_0_3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s308, %activation_1_0 = "atlas.virtual_restore"(%s307, %activation_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_0 = "atlas.virtual_pack_fp8"(%activation_1_0) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s309, %weight_0_0_m1 = "atlas.virtual_restore"(%s308, %weight_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s310, %weight_handle_1_0_0 = "atlas.virtual_mxu_load_weight"(%s309, %weight_0_0_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s311, %acc_1_0_0 = "atlas.virtual_mxu_reset"(%s310, %packed_1_0, %weight_handle_1_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s312, %weight_1_0_m1 = "atlas.virtual_restore"(%s311, %weight_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s313, %weight_handle_1_1_0 = "atlas.virtual_mxu_load_weight"(%s312, %weight_1_0_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s314, %acc_1_1_0 = "atlas.virtual_mxu_reset"(%s313, %packed_1_0, %weight_handle_1_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s315, %weight_2_0_m1 = "atlas.virtual_restore"(%s314, %weight_2_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s316, %weight_handle_1_2_0 = "atlas.virtual_mxu_load_weight"(%s315, %weight_2_0_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s317, %acc_1_2_0 = "atlas.virtual_mxu_reset"(%s316, %packed_1_0, %weight_handle_1_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s318, %weight_3_0_m1 = "atlas.virtual_restore"(%s317, %weight_3_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s319, %weight_handle_1_3_0 = "atlas.virtual_mxu_load_weight"(%s318, %weight_3_0_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s320, %acc_1_3_0 = "atlas.virtual_mxu_reset"(%s319, %packed_1_0, %weight_handle_1_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s321, %activation_1_1 = "atlas.virtual_restore"(%s320, %activation_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_1 = "atlas.virtual_pack_fp8"(%activation_1_1) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s322, %weight_0_1_m1 = "atlas.virtual_restore"(%s321, %weight_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s323, %weight_handle_1_0_1 = "atlas.virtual_mxu_load_weight"(%s322, %weight_0_1_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s324, %acc_1_0_1 = "atlas.virtual_mxu_accumulate"(%s323, %packed_1_1, %weight_handle_1_0_1, %acc_1_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s325, %weight_1_1_m1 = "atlas.virtual_restore"(%s324, %weight_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s326, %weight_handle_1_1_1 = "atlas.virtual_mxu_load_weight"(%s325, %weight_1_1_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s327, %acc_1_1_1 = "atlas.virtual_mxu_accumulate"(%s326, %packed_1_1, %weight_handle_1_1_1, %acc_1_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s328, %weight_2_1_m1 = "atlas.virtual_restore"(%s327, %weight_2_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s329, %weight_handle_1_2_1 = "atlas.virtual_mxu_load_weight"(%s328, %weight_2_1_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s330, %acc_1_2_1 = "atlas.virtual_mxu_accumulate"(%s329, %packed_1_1, %weight_handle_1_2_1, %acc_1_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s331, %weight_3_1_m1 = "atlas.virtual_restore"(%s330, %weight_3_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s332, %weight_handle_1_3_1 = "atlas.virtual_mxu_load_weight"(%s331, %weight_3_1_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s333, %acc_1_3_1 = "atlas.virtual_mxu_accumulate"(%s332, %packed_1_1, %weight_handle_1_3_1, %acc_1_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s334, %activation_1_2 = "atlas.virtual_restore"(%s333, %activation_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_2 = "atlas.virtual_pack_fp8"(%activation_1_2) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s335, %weight_0_2_m1 = "atlas.virtual_restore"(%s334, %weight_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s336, %weight_handle_1_0_2 = "atlas.virtual_mxu_load_weight"(%s335, %weight_0_2_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s337, %acc_1_0_2 = "atlas.virtual_mxu_accumulate"(%s336, %packed_1_2, %weight_handle_1_0_2, %acc_1_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s338, %weight_1_2_m1 = "atlas.virtual_restore"(%s337, %weight_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s339, %weight_handle_1_1_2 = "atlas.virtual_mxu_load_weight"(%s338, %weight_1_2_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s340, %acc_1_1_2 = "atlas.virtual_mxu_accumulate"(%s339, %packed_1_2, %weight_handle_1_1_2, %acc_1_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s341, %weight_2_2_m1 = "atlas.virtual_restore"(%s340, %weight_2_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s342, %weight_handle_1_2_2 = "atlas.virtual_mxu_load_weight"(%s341, %weight_2_2_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s343, %acc_1_2_2 = "atlas.virtual_mxu_accumulate"(%s342, %packed_1_2, %weight_handle_1_2_2, %acc_1_2_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s344, %weight_3_2_m1 = "atlas.virtual_restore"(%s343, %weight_3_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s345, %weight_handle_1_3_2 = "atlas.virtual_mxu_load_weight"(%s344, %weight_3_2_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s346, %acc_1_3_2 = "atlas.virtual_mxu_accumulate"(%s345, %packed_1_2, %weight_handle_1_3_2, %acc_1_3_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s347, %activation_1_3 = "atlas.virtual_restore"(%s346, %activation_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_3 = "atlas.virtual_pack_fp8"(%activation_1_3) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s348, %weight_0_3_m1 = "atlas.virtual_restore"(%s347, %weight_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s349, %weight_handle_1_0_3 = "atlas.virtual_mxu_load_weight"(%s348, %weight_0_3_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s350, %acc_1_0_3 = "atlas.virtual_mxu_accumulate"(%s349, %packed_1_3, %weight_handle_1_0_3, %acc_1_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s351, %weight_1_3_m1 = "atlas.virtual_restore"(%s350, %weight_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s352, %weight_handle_1_1_3 = "atlas.virtual_mxu_load_weight"(%s351, %weight_1_3_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s353, %acc_1_1_3 = "atlas.virtual_mxu_accumulate"(%s352, %packed_1_3, %weight_handle_1_1_3, %acc_1_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s354, %weight_2_3_m1 = "atlas.virtual_restore"(%s353, %weight_2_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s355, %weight_handle_1_2_3 = "atlas.virtual_mxu_load_weight"(%s354, %weight_2_3_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s356, %acc_1_2_3 = "atlas.virtual_mxu_accumulate"(%s355, %packed_1_3, %weight_handle_1_2_3, %acc_1_2_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s357, %weight_3_3_m1 = "atlas.virtual_restore"(%s356, %weight_3_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s358, %weight_handle_1_3_3 = "atlas.virtual_mxu_load_weight"(%s357, %weight_3_3_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s359, %acc_1_3_3 = "atlas.virtual_mxu_accumulate"(%s358, %packed_1_3, %weight_handle_1_3_3, %acc_1_3_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s360, %activation_1_4 = "atlas.virtual_restore"(%s359, %activation_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_4 = "atlas.virtual_pack_fp8"(%activation_1_4) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s361, %weight_0_4_m1 = "atlas.virtual_restore"(%s360, %weight_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s362, %weight_handle_1_0_4 = "atlas.virtual_mxu_load_weight"(%s361, %weight_0_4_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s363, %acc_1_0_4 = "atlas.virtual_mxu_accumulate"(%s362, %packed_1_4, %weight_handle_1_0_4, %acc_1_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s364, %weight_1_4_m1 = "atlas.virtual_restore"(%s363, %weight_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s365, %weight_handle_1_1_4 = "atlas.virtual_mxu_load_weight"(%s364, %weight_1_4_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s366, %acc_1_1_4 = "atlas.virtual_mxu_accumulate"(%s365, %packed_1_4, %weight_handle_1_1_4, %acc_1_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s367, %weight_2_4_m1 = "atlas.virtual_restore"(%s366, %weight_2_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s368, %weight_handle_1_2_4 = "atlas.virtual_mxu_load_weight"(%s367, %weight_2_4_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s369, %acc_1_2_4 = "atlas.virtual_mxu_accumulate"(%s368, %packed_1_4, %weight_handle_1_2_4, %acc_1_2_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s370, %weight_3_4_m1 = "atlas.virtual_restore"(%s369, %weight_3_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s371, %weight_handle_1_3_4 = "atlas.virtual_mxu_load_weight"(%s370, %weight_3_4_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s372, %acc_1_3_4 = "atlas.virtual_mxu_accumulate"(%s371, %packed_1_4, %weight_handle_1_3_4, %acc_1_3_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s373, %activation_1_5 = "atlas.virtual_restore"(%s372, %activation_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_5 = "atlas.virtual_pack_fp8"(%activation_1_5) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s374, %weight_0_5_m1 = "atlas.virtual_restore"(%s373, %weight_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s375, %weight_handle_1_0_5 = "atlas.virtual_mxu_load_weight"(%s374, %weight_0_5_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s376, %acc_1_0_5 = "atlas.virtual_mxu_accumulate"(%s375, %packed_1_5, %weight_handle_1_0_5, %acc_1_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s377, %weight_1_5_m1 = "atlas.virtual_restore"(%s376, %weight_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s378, %weight_handle_1_1_5 = "atlas.virtual_mxu_load_weight"(%s377, %weight_1_5_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s379, %acc_1_1_5 = "atlas.virtual_mxu_accumulate"(%s378, %packed_1_5, %weight_handle_1_1_5, %acc_1_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s380, %weight_2_5_m1 = "atlas.virtual_restore"(%s379, %weight_2_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s381, %weight_handle_1_2_5 = "atlas.virtual_mxu_load_weight"(%s380, %weight_2_5_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s382, %acc_1_2_5 = "atlas.virtual_mxu_accumulate"(%s381, %packed_1_5, %weight_handle_1_2_5, %acc_1_2_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s383, %weight_3_5_m1 = "atlas.virtual_restore"(%s382, %weight_3_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s384, %weight_handle_1_3_5 = "atlas.virtual_mxu_load_weight"(%s383, %weight_3_5_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s385, %acc_1_3_5 = "atlas.virtual_mxu_accumulate"(%s384, %packed_1_5, %weight_handle_1_3_5, %acc_1_3_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s386, %activation_1_6 = "atlas.virtual_restore"(%s385, %activation_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_6 = "atlas.virtual_pack_fp8"(%activation_1_6) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s387, %weight_0_6_m1 = "atlas.virtual_restore"(%s386, %weight_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s388, %weight_handle_1_0_6 = "atlas.virtual_mxu_load_weight"(%s387, %weight_0_6_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s389, %acc_1_0_6 = "atlas.virtual_mxu_accumulate"(%s388, %packed_1_6, %weight_handle_1_0_6, %acc_1_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s390, %weight_1_6_m1 = "atlas.virtual_restore"(%s389, %weight_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s391, %weight_handle_1_1_6 = "atlas.virtual_mxu_load_weight"(%s390, %weight_1_6_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s392, %acc_1_1_6 = "atlas.virtual_mxu_accumulate"(%s391, %packed_1_6, %weight_handle_1_1_6, %acc_1_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s393, %weight_2_6_m1 = "atlas.virtual_restore"(%s392, %weight_2_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s394, %weight_handle_1_2_6 = "atlas.virtual_mxu_load_weight"(%s393, %weight_2_6_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s395, %acc_1_2_6 = "atlas.virtual_mxu_accumulate"(%s394, %packed_1_6, %weight_handle_1_2_6, %acc_1_2_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s396, %weight_3_6_m1 = "atlas.virtual_restore"(%s395, %weight_3_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s397, %weight_handle_1_3_6 = "atlas.virtual_mxu_load_weight"(%s396, %weight_3_6_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s398, %acc_1_3_6 = "atlas.virtual_mxu_accumulate"(%s397, %packed_1_6, %weight_handle_1_3_6, %acc_1_3_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s399, %activation_1_7 = "atlas.virtual_restore"(%s398, %activation_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_7 = "atlas.virtual_pack_fp8"(%activation_1_7) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s400, %weight_0_7_m1 = "atlas.virtual_restore"(%s399, %weight_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s401, %weight_handle_1_0_7 = "atlas.virtual_mxu_load_weight"(%s400, %weight_0_7_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s402, %acc_1_0_7 = "atlas.virtual_mxu_accumulate"(%s401, %packed_1_7, %weight_handle_1_0_7, %acc_1_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s403, %weight_1_7_m1 = "atlas.virtual_restore"(%s402, %weight_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s404, %weight_handle_1_1_7 = "atlas.virtual_mxu_load_weight"(%s403, %weight_1_7_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s405, %acc_1_1_7 = "atlas.virtual_mxu_accumulate"(%s404, %packed_1_7, %weight_handle_1_1_7, %acc_1_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s406, %weight_2_7_m1 = "atlas.virtual_restore"(%s405, %weight_2_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s407, %weight_handle_1_2_7 = "atlas.virtual_mxu_load_weight"(%s406, %weight_2_7_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s408, %acc_1_2_7 = "atlas.virtual_mxu_accumulate"(%s407, %packed_1_7, %weight_handle_1_2_7, %acc_1_2_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s409, %weight_3_7_m1 = "atlas.virtual_restore"(%s408, %weight_3_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s410, %weight_handle_1_3_7 = "atlas.virtual_mxu_load_weight"(%s409, %weight_3_7_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s411, %acc_1_3_7 = "atlas.virtual_mxu_accumulate"(%s410, %packed_1_7, %weight_handle_1_3_7, %acc_1_3_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s412, %activation_1_8 = "atlas.virtual_restore"(%s411, %activation_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_8 = "atlas.virtual_pack_fp8"(%activation_1_8) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s413, %weight_0_8_m1 = "atlas.virtual_restore"(%s412, %weight_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s414, %weight_handle_1_0_8 = "atlas.virtual_mxu_load_weight"(%s413, %weight_0_8_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s415, %acc_1_0_8 = "atlas.virtual_mxu_accumulate"(%s414, %packed_1_8, %weight_handle_1_0_8, %acc_1_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s416, %weight_1_8_m1 = "atlas.virtual_restore"(%s415, %weight_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s417, %weight_handle_1_1_8 = "atlas.virtual_mxu_load_weight"(%s416, %weight_1_8_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s418, %acc_1_1_8 = "atlas.virtual_mxu_accumulate"(%s417, %packed_1_8, %weight_handle_1_1_8, %acc_1_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s419, %weight_2_8_m1 = "atlas.virtual_restore"(%s418, %weight_2_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s420, %weight_handle_1_2_8 = "atlas.virtual_mxu_load_weight"(%s419, %weight_2_8_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s421, %acc_1_2_8 = "atlas.virtual_mxu_accumulate"(%s420, %packed_1_8, %weight_handle_1_2_8, %acc_1_2_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s422, %weight_3_8_m1 = "atlas.virtual_restore"(%s421, %weight_3_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s423, %weight_handle_1_3_8 = "atlas.virtual_mxu_load_weight"(%s422, %weight_3_8_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s424, %acc_1_3_8 = "atlas.virtual_mxu_accumulate"(%s423, %packed_1_8, %weight_handle_1_3_8, %acc_1_3_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s425, %activation_1_9 = "atlas.virtual_restore"(%s424, %activation_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_9 = "atlas.virtual_pack_fp8"(%activation_1_9) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s426, %weight_0_9_m1 = "atlas.virtual_restore"(%s425, %weight_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s427, %weight_handle_1_0_9 = "atlas.virtual_mxu_load_weight"(%s426, %weight_0_9_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s428, %acc_1_0_9 = "atlas.virtual_mxu_accumulate"(%s427, %packed_1_9, %weight_handle_1_0_9, %acc_1_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s429, %weight_1_9_m1 = "atlas.virtual_restore"(%s428, %weight_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s430, %weight_handle_1_1_9 = "atlas.virtual_mxu_load_weight"(%s429, %weight_1_9_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s431, %acc_1_1_9 = "atlas.virtual_mxu_accumulate"(%s430, %packed_1_9, %weight_handle_1_1_9, %acc_1_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s432, %weight_2_9_m1 = "atlas.virtual_restore"(%s431, %weight_2_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s433, %weight_handle_1_2_9 = "atlas.virtual_mxu_load_weight"(%s432, %weight_2_9_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s434, %acc_1_2_9 = "atlas.virtual_mxu_accumulate"(%s433, %packed_1_9, %weight_handle_1_2_9, %acc_1_2_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s435, %weight_3_9_m1 = "atlas.virtual_restore"(%s434, %weight_3_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s436, %weight_handle_1_3_9 = "atlas.virtual_mxu_load_weight"(%s435, %weight_3_9_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s437, %acc_1_3_9 = "atlas.virtual_mxu_accumulate"(%s436, %packed_1_9, %weight_handle_1_3_9, %acc_1_3_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s438, %activation_1_10 = "atlas.virtual_restore"(%s437, %activation_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_10 = "atlas.virtual_pack_fp8"(%activation_1_10) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s439, %weight_0_10_m1 = "atlas.virtual_restore"(%s438, %weight_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s440, %weight_handle_1_0_10 = "atlas.virtual_mxu_load_weight"(%s439, %weight_0_10_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s441, %acc_1_0_10 = "atlas.virtual_mxu_accumulate"(%s440, %packed_1_10, %weight_handle_1_0_10, %acc_1_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s442, %weight_1_10_m1 = "atlas.virtual_restore"(%s441, %weight_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s443, %weight_handle_1_1_10 = "atlas.virtual_mxu_load_weight"(%s442, %weight_1_10_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s444, %acc_1_1_10 = "atlas.virtual_mxu_accumulate"(%s443, %packed_1_10, %weight_handle_1_1_10, %acc_1_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s445, %weight_2_10_m1 = "atlas.virtual_restore"(%s444, %weight_2_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s446, %weight_handle_1_2_10 = "atlas.virtual_mxu_load_weight"(%s445, %weight_2_10_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s447, %acc_1_2_10 = "atlas.virtual_mxu_accumulate"(%s446, %packed_1_10, %weight_handle_1_2_10, %acc_1_2_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s448, %weight_3_10_m1 = "atlas.virtual_restore"(%s447, %weight_3_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s449, %weight_handle_1_3_10 = "atlas.virtual_mxu_load_weight"(%s448, %weight_3_10_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s450, %acc_1_3_10 = "atlas.virtual_mxu_accumulate"(%s449, %packed_1_10, %weight_handle_1_3_10, %acc_1_3_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s451, %activation_1_11 = "atlas.virtual_restore"(%s450, %activation_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_11 = "atlas.virtual_pack_fp8"(%activation_1_11) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s452, %weight_0_11_m1 = "atlas.virtual_restore"(%s451, %weight_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s453, %weight_handle_1_0_11 = "atlas.virtual_mxu_load_weight"(%s452, %weight_0_11_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s454, %acc_1_0_11 = "atlas.virtual_mxu_accumulate"(%s453, %packed_1_11, %weight_handle_1_0_11, %acc_1_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s455, %weight_1_11_m1 = "atlas.virtual_restore"(%s454, %weight_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s456, %weight_handle_1_1_11 = "atlas.virtual_mxu_load_weight"(%s455, %weight_1_11_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s457, %acc_1_1_11 = "atlas.virtual_mxu_accumulate"(%s456, %packed_1_11, %weight_handle_1_1_11, %acc_1_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s458, %weight_2_11_m1 = "atlas.virtual_restore"(%s457, %weight_2_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s459, %weight_handle_1_2_11 = "atlas.virtual_mxu_load_weight"(%s458, %weight_2_11_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s460, %acc_1_2_11 = "atlas.virtual_mxu_accumulate"(%s459, %packed_1_11, %weight_handle_1_2_11, %acc_1_2_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s461, %weight_3_11_m1 = "atlas.virtual_restore"(%s460, %weight_3_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s462, %weight_handle_1_3_11 = "atlas.virtual_mxu_load_weight"(%s461, %weight_3_11_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s463, %acc_1_3_11 = "atlas.virtual_mxu_accumulate"(%s462, %packed_1_11, %weight_handle_1_3_11, %acc_1_3_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s464, %activation_1_12 = "atlas.virtual_restore"(%s463, %activation_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_12 = "atlas.virtual_pack_fp8"(%activation_1_12) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s465, %weight_0_12_m1 = "atlas.virtual_restore"(%s464, %weight_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s466, %weight_handle_1_0_12 = "atlas.virtual_mxu_load_weight"(%s465, %weight_0_12_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s467, %acc_1_0_12 = "atlas.virtual_mxu_accumulate"(%s466, %packed_1_12, %weight_handle_1_0_12, %acc_1_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s468, %weight_1_12_m1 = "atlas.virtual_restore"(%s467, %weight_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s469, %weight_handle_1_1_12 = "atlas.virtual_mxu_load_weight"(%s468, %weight_1_12_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s470, %acc_1_1_12 = "atlas.virtual_mxu_accumulate"(%s469, %packed_1_12, %weight_handle_1_1_12, %acc_1_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s471, %weight_2_12_m1 = "atlas.virtual_restore"(%s470, %weight_2_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s472, %weight_handle_1_2_12 = "atlas.virtual_mxu_load_weight"(%s471, %weight_2_12_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s473, %acc_1_2_12 = "atlas.virtual_mxu_accumulate"(%s472, %packed_1_12, %weight_handle_1_2_12, %acc_1_2_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s474, %weight_3_12_m1 = "atlas.virtual_restore"(%s473, %weight_3_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s475, %weight_handle_1_3_12 = "atlas.virtual_mxu_load_weight"(%s474, %weight_3_12_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s476, %acc_1_3_12 = "atlas.virtual_mxu_accumulate"(%s475, %packed_1_12, %weight_handle_1_3_12, %acc_1_3_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s477, %activation_1_13 = "atlas.virtual_restore"(%s476, %activation_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_13 = "atlas.virtual_pack_fp8"(%activation_1_13) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s478, %weight_0_13_m1 = "atlas.virtual_restore"(%s477, %weight_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s479, %weight_handle_1_0_13 = "atlas.virtual_mxu_load_weight"(%s478, %weight_0_13_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s480, %acc_1_0_13 = "atlas.virtual_mxu_accumulate"(%s479, %packed_1_13, %weight_handle_1_0_13, %acc_1_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s481, %weight_1_13_m1 = "atlas.virtual_restore"(%s480, %weight_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s482, %weight_handle_1_1_13 = "atlas.virtual_mxu_load_weight"(%s481, %weight_1_13_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s483, %acc_1_1_13 = "atlas.virtual_mxu_accumulate"(%s482, %packed_1_13, %weight_handle_1_1_13, %acc_1_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s484, %weight_2_13_m1 = "atlas.virtual_restore"(%s483, %weight_2_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s485, %weight_handle_1_2_13 = "atlas.virtual_mxu_load_weight"(%s484, %weight_2_13_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s486, %acc_1_2_13 = "atlas.virtual_mxu_accumulate"(%s485, %packed_1_13, %weight_handle_1_2_13, %acc_1_2_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s487, %weight_3_13_m1 = "atlas.virtual_restore"(%s486, %weight_3_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s488, %weight_handle_1_3_13 = "atlas.virtual_mxu_load_weight"(%s487, %weight_3_13_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s489, %acc_1_3_13 = "atlas.virtual_mxu_accumulate"(%s488, %packed_1_13, %weight_handle_1_3_13, %acc_1_3_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s490, %activation_1_14 = "atlas.virtual_restore"(%s489, %activation_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_14 = "atlas.virtual_pack_fp8"(%activation_1_14) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s491, %weight_0_14_m1 = "atlas.virtual_restore"(%s490, %weight_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s492, %weight_handle_1_0_14 = "atlas.virtual_mxu_load_weight"(%s491, %weight_0_14_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s493, %acc_1_0_14 = "atlas.virtual_mxu_accumulate"(%s492, %packed_1_14, %weight_handle_1_0_14, %acc_1_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s494, %weight_1_14_m1 = "atlas.virtual_restore"(%s493, %weight_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s495, %weight_handle_1_1_14 = "atlas.virtual_mxu_load_weight"(%s494, %weight_1_14_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s496, %acc_1_1_14 = "atlas.virtual_mxu_accumulate"(%s495, %packed_1_14, %weight_handle_1_1_14, %acc_1_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s497, %weight_2_14_m1 = "atlas.virtual_restore"(%s496, %weight_2_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s498, %weight_handle_1_2_14 = "atlas.virtual_mxu_load_weight"(%s497, %weight_2_14_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s499, %acc_1_2_14 = "atlas.virtual_mxu_accumulate"(%s498, %packed_1_14, %weight_handle_1_2_14, %acc_1_2_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s500, %weight_3_14_m1 = "atlas.virtual_restore"(%s499, %weight_3_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s501, %weight_handle_1_3_14 = "atlas.virtual_mxu_load_weight"(%s500, %weight_3_14_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s502, %acc_1_3_14 = "atlas.virtual_mxu_accumulate"(%s501, %packed_1_14, %weight_handle_1_3_14, %acc_1_3_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s503, %activation_1_15 = "atlas.virtual_restore"(%s502, %activation_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_15 = "atlas.virtual_pack_fp8"(%activation_1_15) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s504, %weight_0_15_m1 = "atlas.virtual_restore"(%s503, %weight_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s505, %weight_handle_1_0_15 = "atlas.virtual_mxu_load_weight"(%s504, %weight_0_15_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s506, %acc_1_0_15 = "atlas.virtual_mxu_accumulate"(%s505, %packed_1_15, %weight_handle_1_0_15, %acc_1_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s507, %weight_1_15_m1 = "atlas.virtual_restore"(%s506, %weight_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s508, %weight_handle_1_1_15 = "atlas.virtual_mxu_load_weight"(%s507, %weight_1_15_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s509, %acc_1_1_15 = "atlas.virtual_mxu_accumulate"(%s508, %packed_1_15, %weight_handle_1_1_15, %acc_1_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s510, %weight_2_15_m1 = "atlas.virtual_restore"(%s509, %weight_2_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s511, %weight_handle_1_2_15 = "atlas.virtual_mxu_load_weight"(%s510, %weight_2_15_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s512, %acc_1_2_15 = "atlas.virtual_mxu_accumulate"(%s511, %packed_1_15, %weight_handle_1_2_15, %acc_1_2_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s513, %weight_3_15_m1 = "atlas.virtual_restore"(%s512, %weight_3_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s514, %weight_handle_1_3_15 = "atlas.virtual_mxu_load_weight"(%s513, %weight_3_15_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s515, %acc_1_3_15 = "atlas.virtual_mxu_accumulate"(%s514, %packed_1_15, %weight_handle_1_3_15, %acc_1_3_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s516, %activation_1_16 = "atlas.virtual_restore"(%s515, %activation_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_16 = "atlas.virtual_pack_fp8"(%activation_1_16) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s517, %weight_0_16_m1 = "atlas.virtual_restore"(%s516, %weight_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s518, %weight_handle_1_0_16 = "atlas.virtual_mxu_load_weight"(%s517, %weight_0_16_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s519, %acc_1_0_16 = "atlas.virtual_mxu_accumulate"(%s518, %packed_1_16, %weight_handle_1_0_16, %acc_1_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s520, %weight_1_16_m1 = "atlas.virtual_restore"(%s519, %weight_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s521, %weight_handle_1_1_16 = "atlas.virtual_mxu_load_weight"(%s520, %weight_1_16_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s522, %acc_1_1_16 = "atlas.virtual_mxu_accumulate"(%s521, %packed_1_16, %weight_handle_1_1_16, %acc_1_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s523, %weight_2_16_m1 = "atlas.virtual_restore"(%s522, %weight_2_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s524, %weight_handle_1_2_16 = "atlas.virtual_mxu_load_weight"(%s523, %weight_2_16_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s525, %acc_1_2_16 = "atlas.virtual_mxu_accumulate"(%s524, %packed_1_16, %weight_handle_1_2_16, %acc_1_2_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s526, %weight_3_16_m1 = "atlas.virtual_restore"(%s525, %weight_3_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s527, %weight_handle_1_3_16 = "atlas.virtual_mxu_load_weight"(%s526, %weight_3_16_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s528, %acc_1_3_16 = "atlas.virtual_mxu_accumulate"(%s527, %packed_1_16, %weight_handle_1_3_16, %acc_1_3_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s529, %activation_1_17 = "atlas.virtual_restore"(%s528, %activation_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_17 = "atlas.virtual_pack_fp8"(%activation_1_17) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s530, %weight_0_17_m1 = "atlas.virtual_restore"(%s529, %weight_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s531, %weight_handle_1_0_17 = "atlas.virtual_mxu_load_weight"(%s530, %weight_0_17_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s532, %acc_1_0_17 = "atlas.virtual_mxu_accumulate"(%s531, %packed_1_17, %weight_handle_1_0_17, %acc_1_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s533, %weight_1_17_m1 = "atlas.virtual_restore"(%s532, %weight_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s534, %weight_handle_1_1_17 = "atlas.virtual_mxu_load_weight"(%s533, %weight_1_17_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s535, %acc_1_1_17 = "atlas.virtual_mxu_accumulate"(%s534, %packed_1_17, %weight_handle_1_1_17, %acc_1_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s536, %weight_2_17_m1 = "atlas.virtual_restore"(%s535, %weight_2_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s537, %weight_handle_1_2_17 = "atlas.virtual_mxu_load_weight"(%s536, %weight_2_17_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s538, %acc_1_2_17 = "atlas.virtual_mxu_accumulate"(%s537, %packed_1_17, %weight_handle_1_2_17, %acc_1_2_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s539, %weight_3_17_m1 = "atlas.virtual_restore"(%s538, %weight_3_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s540, %weight_handle_1_3_17 = "atlas.virtual_mxu_load_weight"(%s539, %weight_3_17_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s541, %acc_1_3_17 = "atlas.virtual_mxu_accumulate"(%s540, %packed_1_17, %weight_handle_1_3_17, %acc_1_3_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s542, %activation_1_18 = "atlas.virtual_restore"(%s541, %activation_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_18 = "atlas.virtual_pack_fp8"(%activation_1_18) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s543, %weight_0_18_m1 = "atlas.virtual_restore"(%s542, %weight_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s544, %weight_handle_1_0_18 = "atlas.virtual_mxu_load_weight"(%s543, %weight_0_18_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s545, %acc_1_0_18 = "atlas.virtual_mxu_accumulate"(%s544, %packed_1_18, %weight_handle_1_0_18, %acc_1_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s546, %weight_1_18_m1 = "atlas.virtual_restore"(%s545, %weight_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s547, %weight_handle_1_1_18 = "atlas.virtual_mxu_load_weight"(%s546, %weight_1_18_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s548, %acc_1_1_18 = "atlas.virtual_mxu_accumulate"(%s547, %packed_1_18, %weight_handle_1_1_18, %acc_1_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s549, %weight_2_18_m1 = "atlas.virtual_restore"(%s548, %weight_2_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s550, %weight_handle_1_2_18 = "atlas.virtual_mxu_load_weight"(%s549, %weight_2_18_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s551, %acc_1_2_18 = "atlas.virtual_mxu_accumulate"(%s550, %packed_1_18, %weight_handle_1_2_18, %acc_1_2_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s552, %weight_3_18_m1 = "atlas.virtual_restore"(%s551, %weight_3_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s553, %weight_handle_1_3_18 = "atlas.virtual_mxu_load_weight"(%s552, %weight_3_18_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s554, %acc_1_3_18 = "atlas.virtual_mxu_accumulate"(%s553, %packed_1_18, %weight_handle_1_3_18, %acc_1_3_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s555, %activation_1_19 = "atlas.virtual_restore"(%s554, %activation_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_19 = "atlas.virtual_pack_fp8"(%activation_1_19) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s556, %weight_0_19_m1 = "atlas.virtual_restore"(%s555, %weight_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s557, %weight_handle_1_0_19 = "atlas.virtual_mxu_load_weight"(%s556, %weight_0_19_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s558, %acc_1_0_19 = "atlas.virtual_mxu_accumulate"(%s557, %packed_1_19, %weight_handle_1_0_19, %acc_1_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s559, %weight_1_19_m1 = "atlas.virtual_restore"(%s558, %weight_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s560, %weight_handle_1_1_19 = "atlas.virtual_mxu_load_weight"(%s559, %weight_1_19_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s561, %acc_1_1_19 = "atlas.virtual_mxu_accumulate"(%s560, %packed_1_19, %weight_handle_1_1_19, %acc_1_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s562, %weight_2_19_m1 = "atlas.virtual_restore"(%s561, %weight_2_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s563, %weight_handle_1_2_19 = "atlas.virtual_mxu_load_weight"(%s562, %weight_2_19_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s564, %acc_1_2_19 = "atlas.virtual_mxu_accumulate"(%s563, %packed_1_19, %weight_handle_1_2_19, %acc_1_2_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s565, %weight_3_19_m1 = "atlas.virtual_restore"(%s564, %weight_3_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s566, %weight_handle_1_3_19 = "atlas.virtual_mxu_load_weight"(%s565, %weight_3_19_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s567, %acc_1_3_19 = "atlas.virtual_mxu_accumulate"(%s566, %packed_1_19, %weight_handle_1_3_19, %acc_1_3_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s568, %activation_1_20 = "atlas.virtual_restore"(%s567, %activation_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_20 = "atlas.virtual_pack_fp8"(%activation_1_20) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s569, %weight_0_20_m1 = "atlas.virtual_restore"(%s568, %weight_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s570, %weight_handle_1_0_20 = "atlas.virtual_mxu_load_weight"(%s569, %weight_0_20_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s571, %acc_1_0_20 = "atlas.virtual_mxu_accumulate"(%s570, %packed_1_20, %weight_handle_1_0_20, %acc_1_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s572, %weight_1_20_m1 = "atlas.virtual_restore"(%s571, %weight_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s573, %weight_handle_1_1_20 = "atlas.virtual_mxu_load_weight"(%s572, %weight_1_20_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s574, %acc_1_1_20 = "atlas.virtual_mxu_accumulate"(%s573, %packed_1_20, %weight_handle_1_1_20, %acc_1_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s575, %weight_2_20_m1 = "atlas.virtual_restore"(%s574, %weight_2_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s576, %weight_handle_1_2_20 = "atlas.virtual_mxu_load_weight"(%s575, %weight_2_20_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s577, %acc_1_2_20 = "atlas.virtual_mxu_accumulate"(%s576, %packed_1_20, %weight_handle_1_2_20, %acc_1_2_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s578, %weight_3_20_m1 = "atlas.virtual_restore"(%s577, %weight_3_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s579, %weight_handle_1_3_20 = "atlas.virtual_mxu_load_weight"(%s578, %weight_3_20_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s580, %acc_1_3_20 = "atlas.virtual_mxu_accumulate"(%s579, %packed_1_20, %weight_handle_1_3_20, %acc_1_3_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s581, %activation_1_21 = "atlas.virtual_restore"(%s580, %activation_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_21 = "atlas.virtual_pack_fp8"(%activation_1_21) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s582, %weight_0_21_m1 = "atlas.virtual_restore"(%s581, %weight_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s583, %weight_handle_1_0_21 = "atlas.virtual_mxu_load_weight"(%s582, %weight_0_21_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s584, %acc_1_0_21 = "atlas.virtual_mxu_accumulate"(%s583, %packed_1_21, %weight_handle_1_0_21, %acc_1_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s585, %weight_1_21_m1 = "atlas.virtual_restore"(%s584, %weight_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s586, %weight_handle_1_1_21 = "atlas.virtual_mxu_load_weight"(%s585, %weight_1_21_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s587, %acc_1_1_21 = "atlas.virtual_mxu_accumulate"(%s586, %packed_1_21, %weight_handle_1_1_21, %acc_1_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s588, %weight_2_21_m1 = "atlas.virtual_restore"(%s587, %weight_2_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s589, %weight_handle_1_2_21 = "atlas.virtual_mxu_load_weight"(%s588, %weight_2_21_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s590, %acc_1_2_21 = "atlas.virtual_mxu_accumulate"(%s589, %packed_1_21, %weight_handle_1_2_21, %acc_1_2_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s591, %weight_3_21_m1 = "atlas.virtual_restore"(%s590, %weight_3_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s592, %weight_handle_1_3_21 = "atlas.virtual_mxu_load_weight"(%s591, %weight_3_21_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s593, %acc_1_3_21 = "atlas.virtual_mxu_accumulate"(%s592, %packed_1_21, %weight_handle_1_3_21, %acc_1_3_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s594, %activation_1_22 = "atlas.virtual_restore"(%s593, %activation_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_22 = "atlas.virtual_pack_fp8"(%activation_1_22) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s595, %weight_0_22_m1 = "atlas.virtual_restore"(%s594, %weight_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s596, %weight_handle_1_0_22 = "atlas.virtual_mxu_load_weight"(%s595, %weight_0_22_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s597, %acc_1_0_22 = "atlas.virtual_mxu_accumulate"(%s596, %packed_1_22, %weight_handle_1_0_22, %acc_1_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s598, %weight_1_22_m1 = "atlas.virtual_restore"(%s597, %weight_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s599, %weight_handle_1_1_22 = "atlas.virtual_mxu_load_weight"(%s598, %weight_1_22_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s600, %acc_1_1_22 = "atlas.virtual_mxu_accumulate"(%s599, %packed_1_22, %weight_handle_1_1_22, %acc_1_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s601, %weight_2_22_m1 = "atlas.virtual_restore"(%s600, %weight_2_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s602, %weight_handle_1_2_22 = "atlas.virtual_mxu_load_weight"(%s601, %weight_2_22_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s603, %acc_1_2_22 = "atlas.virtual_mxu_accumulate"(%s602, %packed_1_22, %weight_handle_1_2_22, %acc_1_2_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s604, %weight_3_22_m1 = "atlas.virtual_restore"(%s603, %weight_3_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s605, %weight_handle_1_3_22 = "atlas.virtual_mxu_load_weight"(%s604, %weight_3_22_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s606, %acc_1_3_22 = "atlas.virtual_mxu_accumulate"(%s605, %packed_1_22, %weight_handle_1_3_22, %acc_1_3_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %scale_1 = "atlas.virtual_vpu_splat"() {bits = 13952 : i32} : () -> !atlas.virtual_bf16
    %s607, %raw_result_1_0 = "atlas.virtual_mxu_readout_bf16"(%s606, %acc_1_0_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_0 = "atlas.virtual_vpu_binary"(%raw_result_1_0, %scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s608 = "atlas.virtual_save"(%s607, %gate_output_1_0_slot, %gate_output_1_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s609, %raw_result_1_1 = "atlas.virtual_mxu_readout_bf16"(%s608, %acc_1_1_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_1 = "atlas.virtual_vpu_binary"(%raw_result_1_1, %scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s610 = "atlas.virtual_save"(%s609, %gate_output_1_1_slot, %gate_output_1_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s611, %raw_result_1_2 = "atlas.virtual_mxu_readout_bf16"(%s610, %acc_1_2_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_2 = "atlas.virtual_vpu_binary"(%raw_result_1_2, %scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s612 = "atlas.virtual_save"(%s611, %gate_output_1_2_slot, %gate_output_1_2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s613, %raw_result_1_3 = "atlas.virtual_mxu_readout_bf16"(%s612, %acc_1_3_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_3 = "atlas.virtual_vpu_binary"(%raw_result_1_3, %scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s614 = "atlas.virtual_save"(%s613, %gate_output_1_3_slot, %gate_output_1_3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s614 : !atlas.virtual_state
  }
}
