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
    %packed_cache_0_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 186368 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_1_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 186624 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_2_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 186880 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_3_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 187136 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_4_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 187392 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_5_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 187648 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_6_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 187904 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_7_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 188160 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_8_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 188416 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_9_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 188672 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_10_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 188928 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_11_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 189184 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_12_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 189440 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_13_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 189696 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_14_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 189952 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_15_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 190208 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_16_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 190464 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_17_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 190720 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_18_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 190976 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_19_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 191232 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_20_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 191488 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_21_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 191744 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %packed_cache_22_slot = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 192000 : i32, purpose = "scratch", pinned = true} : () -> !atlas.virtual_spill
    %s1, %activation_0_0_cache = "atlas.virtual_restore"(%s0, %activation_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_0_m0_value = "atlas.virtual_pack_fp8"(%activation_0_0_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s2 = "atlas.virtual_save"(%s1, %packed_cache_0_slot, %packed_cache_0_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s3, %activation_0_1_cache = "atlas.virtual_restore"(%s2, %activation_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_1_m0_value = "atlas.virtual_pack_fp8"(%activation_0_1_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s4 = "atlas.virtual_save"(%s3, %packed_cache_1_slot, %packed_cache_1_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s5, %activation_0_2_cache = "atlas.virtual_restore"(%s4, %activation_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_2_m0_value = "atlas.virtual_pack_fp8"(%activation_0_2_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s6 = "atlas.virtual_save"(%s5, %packed_cache_2_slot, %packed_cache_2_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s7, %activation_0_3_cache = "atlas.virtual_restore"(%s6, %activation_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_3_m0_value = "atlas.virtual_pack_fp8"(%activation_0_3_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s8 = "atlas.virtual_save"(%s7, %packed_cache_3_slot, %packed_cache_3_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s9, %activation_0_4_cache = "atlas.virtual_restore"(%s8, %activation_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_4_m0_value = "atlas.virtual_pack_fp8"(%activation_0_4_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s10 = "atlas.virtual_save"(%s9, %packed_cache_4_slot, %packed_cache_4_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s11, %activation_0_5_cache = "atlas.virtual_restore"(%s10, %activation_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_5_m0_value = "atlas.virtual_pack_fp8"(%activation_0_5_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s12 = "atlas.virtual_save"(%s11, %packed_cache_5_slot, %packed_cache_5_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s13, %activation_0_6_cache = "atlas.virtual_restore"(%s12, %activation_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_6_m0_value = "atlas.virtual_pack_fp8"(%activation_0_6_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s14 = "atlas.virtual_save"(%s13, %packed_cache_6_slot, %packed_cache_6_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s15, %activation_0_7_cache = "atlas.virtual_restore"(%s14, %activation_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_7_m0_value = "atlas.virtual_pack_fp8"(%activation_0_7_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s16 = "atlas.virtual_save"(%s15, %packed_cache_7_slot, %packed_cache_7_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s17, %activation_0_8_cache = "atlas.virtual_restore"(%s16, %activation_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_8_m0_value = "atlas.virtual_pack_fp8"(%activation_0_8_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s18 = "atlas.virtual_save"(%s17, %packed_cache_8_slot, %packed_cache_8_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s19, %activation_0_9_cache = "atlas.virtual_restore"(%s18, %activation_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_9_m0_value = "atlas.virtual_pack_fp8"(%activation_0_9_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s20 = "atlas.virtual_save"(%s19, %packed_cache_9_slot, %packed_cache_9_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s21, %activation_0_10_cache = "atlas.virtual_restore"(%s20, %activation_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_10_m0_value = "atlas.virtual_pack_fp8"(%activation_0_10_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s22 = "atlas.virtual_save"(%s21, %packed_cache_10_slot, %packed_cache_10_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s23, %activation_0_11_cache = "atlas.virtual_restore"(%s22, %activation_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_11_m0_value = "atlas.virtual_pack_fp8"(%activation_0_11_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s24 = "atlas.virtual_save"(%s23, %packed_cache_11_slot, %packed_cache_11_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s25, %activation_0_12_cache = "atlas.virtual_restore"(%s24, %activation_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_12_m0_value = "atlas.virtual_pack_fp8"(%activation_0_12_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s26 = "atlas.virtual_save"(%s25, %packed_cache_12_slot, %packed_cache_12_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s27, %activation_0_13_cache = "atlas.virtual_restore"(%s26, %activation_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_13_m0_value = "atlas.virtual_pack_fp8"(%activation_0_13_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s28 = "atlas.virtual_save"(%s27, %packed_cache_13_slot, %packed_cache_13_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s29, %activation_0_14_cache = "atlas.virtual_restore"(%s28, %activation_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_14_m0_value = "atlas.virtual_pack_fp8"(%activation_0_14_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s30 = "atlas.virtual_save"(%s29, %packed_cache_14_slot, %packed_cache_14_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s31, %activation_0_15_cache = "atlas.virtual_restore"(%s30, %activation_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_15_m0_value = "atlas.virtual_pack_fp8"(%activation_0_15_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s32 = "atlas.virtual_save"(%s31, %packed_cache_15_slot, %packed_cache_15_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s33, %activation_0_16_cache = "atlas.virtual_restore"(%s32, %activation_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_16_m0_value = "atlas.virtual_pack_fp8"(%activation_0_16_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s34 = "atlas.virtual_save"(%s33, %packed_cache_16_slot, %packed_cache_16_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s35, %activation_0_17_cache = "atlas.virtual_restore"(%s34, %activation_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_17_m0_value = "atlas.virtual_pack_fp8"(%activation_0_17_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s36 = "atlas.virtual_save"(%s35, %packed_cache_17_slot, %packed_cache_17_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s37, %activation_0_18_cache = "atlas.virtual_restore"(%s36, %activation_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_18_m0_value = "atlas.virtual_pack_fp8"(%activation_0_18_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s38 = "atlas.virtual_save"(%s37, %packed_cache_18_slot, %packed_cache_18_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s39, %activation_0_19_cache = "atlas.virtual_restore"(%s38, %activation_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_19_m0_value = "atlas.virtual_pack_fp8"(%activation_0_19_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s40 = "atlas.virtual_save"(%s39, %packed_cache_19_slot, %packed_cache_19_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s41, %activation_0_20_cache = "atlas.virtual_restore"(%s40, %activation_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_20_m0_value = "atlas.virtual_pack_fp8"(%activation_0_20_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s42 = "atlas.virtual_save"(%s41, %packed_cache_20_slot, %packed_cache_20_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s43, %activation_0_21_cache = "atlas.virtual_restore"(%s42, %activation_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_21_m0_value = "atlas.virtual_pack_fp8"(%activation_0_21_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s44 = "atlas.virtual_save"(%s43, %packed_cache_21_slot, %packed_cache_21_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s45, %activation_0_22_cache = "atlas.virtual_restore"(%s44, %activation_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_22_m0_value = "atlas.virtual_pack_fp8"(%activation_0_22_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s46 = "atlas.virtual_save"(%s45, %packed_cache_22_slot, %packed_cache_22_m0_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s47, %packed_0_0 = "atlas.virtual_restore"(%s46, %packed_cache_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s48, %weight_0_0_m0 = "atlas.virtual_restore"(%s47, %weight_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s49, %weight_handle_0_0_0 = "atlas.virtual_mxu_load_weight"(%s48, %weight_0_0_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s50, %acc_0_0_0 = "atlas.virtual_mxu_reset"(%s49, %packed_0_0, %weight_handle_0_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s51, %weight_1_0_m0 = "atlas.virtual_restore"(%s50, %weight_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s52, %weight_handle_0_1_0 = "atlas.virtual_mxu_load_weight"(%s51, %weight_1_0_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s53, %acc_0_1_0 = "atlas.virtual_mxu_reset"(%s52, %packed_0_0, %weight_handle_0_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s54, %packed_0_1 = "atlas.virtual_restore"(%s53, %packed_cache_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s55, %weight_0_1_m0 = "atlas.virtual_restore"(%s54, %weight_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s56, %weight_handle_0_0_1 = "atlas.virtual_mxu_load_weight"(%s55, %weight_0_1_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s57, %acc_0_0_1 = "atlas.virtual_mxu_accumulate"(%s56, %packed_0_1, %weight_handle_0_0_1, %acc_0_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s58, %weight_1_1_m0 = "atlas.virtual_restore"(%s57, %weight_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s59, %weight_handle_0_1_1 = "atlas.virtual_mxu_load_weight"(%s58, %weight_1_1_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s60, %acc_0_1_1 = "atlas.virtual_mxu_accumulate"(%s59, %packed_0_1, %weight_handle_0_1_1, %acc_0_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s61, %packed_0_2 = "atlas.virtual_restore"(%s60, %packed_cache_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s62, %weight_0_2_m0 = "atlas.virtual_restore"(%s61, %weight_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s63, %weight_handle_0_0_2 = "atlas.virtual_mxu_load_weight"(%s62, %weight_0_2_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s64, %acc_0_0_2 = "atlas.virtual_mxu_accumulate"(%s63, %packed_0_2, %weight_handle_0_0_2, %acc_0_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s65, %weight_1_2_m0 = "atlas.virtual_restore"(%s64, %weight_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s66, %weight_handle_0_1_2 = "atlas.virtual_mxu_load_weight"(%s65, %weight_1_2_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s67, %acc_0_1_2 = "atlas.virtual_mxu_accumulate"(%s66, %packed_0_2, %weight_handle_0_1_2, %acc_0_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s68, %packed_0_3 = "atlas.virtual_restore"(%s67, %packed_cache_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s69, %weight_0_3_m0 = "atlas.virtual_restore"(%s68, %weight_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s70, %weight_handle_0_0_3 = "atlas.virtual_mxu_load_weight"(%s69, %weight_0_3_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s71, %acc_0_0_3 = "atlas.virtual_mxu_accumulate"(%s70, %packed_0_3, %weight_handle_0_0_3, %acc_0_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s72, %weight_1_3_m0 = "atlas.virtual_restore"(%s71, %weight_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s73, %weight_handle_0_1_3 = "atlas.virtual_mxu_load_weight"(%s72, %weight_1_3_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s74, %acc_0_1_3 = "atlas.virtual_mxu_accumulate"(%s73, %packed_0_3, %weight_handle_0_1_3, %acc_0_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s75, %packed_0_4 = "atlas.virtual_restore"(%s74, %packed_cache_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s76, %weight_0_4_m0 = "atlas.virtual_restore"(%s75, %weight_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s77, %weight_handle_0_0_4 = "atlas.virtual_mxu_load_weight"(%s76, %weight_0_4_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s78, %acc_0_0_4 = "atlas.virtual_mxu_accumulate"(%s77, %packed_0_4, %weight_handle_0_0_4, %acc_0_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s79, %weight_1_4_m0 = "atlas.virtual_restore"(%s78, %weight_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s80, %weight_handle_0_1_4 = "atlas.virtual_mxu_load_weight"(%s79, %weight_1_4_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s81, %acc_0_1_4 = "atlas.virtual_mxu_accumulate"(%s80, %packed_0_4, %weight_handle_0_1_4, %acc_0_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s82, %packed_0_5 = "atlas.virtual_restore"(%s81, %packed_cache_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s83, %weight_0_5_m0 = "atlas.virtual_restore"(%s82, %weight_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s84, %weight_handle_0_0_5 = "atlas.virtual_mxu_load_weight"(%s83, %weight_0_5_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s85, %acc_0_0_5 = "atlas.virtual_mxu_accumulate"(%s84, %packed_0_5, %weight_handle_0_0_5, %acc_0_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s86, %weight_1_5_m0 = "atlas.virtual_restore"(%s85, %weight_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s87, %weight_handle_0_1_5 = "atlas.virtual_mxu_load_weight"(%s86, %weight_1_5_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s88, %acc_0_1_5 = "atlas.virtual_mxu_accumulate"(%s87, %packed_0_5, %weight_handle_0_1_5, %acc_0_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s89, %packed_0_6 = "atlas.virtual_restore"(%s88, %packed_cache_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s90, %weight_0_6_m0 = "atlas.virtual_restore"(%s89, %weight_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s91, %weight_handle_0_0_6 = "atlas.virtual_mxu_load_weight"(%s90, %weight_0_6_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s92, %acc_0_0_6 = "atlas.virtual_mxu_accumulate"(%s91, %packed_0_6, %weight_handle_0_0_6, %acc_0_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s93, %weight_1_6_m0 = "atlas.virtual_restore"(%s92, %weight_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s94, %weight_handle_0_1_6 = "atlas.virtual_mxu_load_weight"(%s93, %weight_1_6_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s95, %acc_0_1_6 = "atlas.virtual_mxu_accumulate"(%s94, %packed_0_6, %weight_handle_0_1_6, %acc_0_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s96, %packed_0_7 = "atlas.virtual_restore"(%s95, %packed_cache_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s97, %weight_0_7_m0 = "atlas.virtual_restore"(%s96, %weight_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s98, %weight_handle_0_0_7 = "atlas.virtual_mxu_load_weight"(%s97, %weight_0_7_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s99, %acc_0_0_7 = "atlas.virtual_mxu_accumulate"(%s98, %packed_0_7, %weight_handle_0_0_7, %acc_0_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s100, %weight_1_7_m0 = "atlas.virtual_restore"(%s99, %weight_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s101, %weight_handle_0_1_7 = "atlas.virtual_mxu_load_weight"(%s100, %weight_1_7_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s102, %acc_0_1_7 = "atlas.virtual_mxu_accumulate"(%s101, %packed_0_7, %weight_handle_0_1_7, %acc_0_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s103, %packed_0_8 = "atlas.virtual_restore"(%s102, %packed_cache_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s104, %weight_0_8_m0 = "atlas.virtual_restore"(%s103, %weight_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s105, %weight_handle_0_0_8 = "atlas.virtual_mxu_load_weight"(%s104, %weight_0_8_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s106, %acc_0_0_8 = "atlas.virtual_mxu_accumulate"(%s105, %packed_0_8, %weight_handle_0_0_8, %acc_0_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s107, %weight_1_8_m0 = "atlas.virtual_restore"(%s106, %weight_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s108, %weight_handle_0_1_8 = "atlas.virtual_mxu_load_weight"(%s107, %weight_1_8_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s109, %acc_0_1_8 = "atlas.virtual_mxu_accumulate"(%s108, %packed_0_8, %weight_handle_0_1_8, %acc_0_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s110, %packed_0_9 = "atlas.virtual_restore"(%s109, %packed_cache_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s111, %weight_0_9_m0 = "atlas.virtual_restore"(%s110, %weight_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s112, %weight_handle_0_0_9 = "atlas.virtual_mxu_load_weight"(%s111, %weight_0_9_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s113, %acc_0_0_9 = "atlas.virtual_mxu_accumulate"(%s112, %packed_0_9, %weight_handle_0_0_9, %acc_0_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s114, %weight_1_9_m0 = "atlas.virtual_restore"(%s113, %weight_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s115, %weight_handle_0_1_9 = "atlas.virtual_mxu_load_weight"(%s114, %weight_1_9_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s116, %acc_0_1_9 = "atlas.virtual_mxu_accumulate"(%s115, %packed_0_9, %weight_handle_0_1_9, %acc_0_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s117, %packed_0_10 = "atlas.virtual_restore"(%s116, %packed_cache_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s118, %weight_0_10_m0 = "atlas.virtual_restore"(%s117, %weight_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s119, %weight_handle_0_0_10 = "atlas.virtual_mxu_load_weight"(%s118, %weight_0_10_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s120, %acc_0_0_10 = "atlas.virtual_mxu_accumulate"(%s119, %packed_0_10, %weight_handle_0_0_10, %acc_0_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s121, %weight_1_10_m0 = "atlas.virtual_restore"(%s120, %weight_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s122, %weight_handle_0_1_10 = "atlas.virtual_mxu_load_weight"(%s121, %weight_1_10_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s123, %acc_0_1_10 = "atlas.virtual_mxu_accumulate"(%s122, %packed_0_10, %weight_handle_0_1_10, %acc_0_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s124, %packed_0_11 = "atlas.virtual_restore"(%s123, %packed_cache_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s125, %weight_0_11_m0 = "atlas.virtual_restore"(%s124, %weight_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s126, %weight_handle_0_0_11 = "atlas.virtual_mxu_load_weight"(%s125, %weight_0_11_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s127, %acc_0_0_11 = "atlas.virtual_mxu_accumulate"(%s126, %packed_0_11, %weight_handle_0_0_11, %acc_0_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s128, %weight_1_11_m0 = "atlas.virtual_restore"(%s127, %weight_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s129, %weight_handle_0_1_11 = "atlas.virtual_mxu_load_weight"(%s128, %weight_1_11_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s130, %acc_0_1_11 = "atlas.virtual_mxu_accumulate"(%s129, %packed_0_11, %weight_handle_0_1_11, %acc_0_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s131, %packed_0_12 = "atlas.virtual_restore"(%s130, %packed_cache_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s132, %weight_0_12_m0 = "atlas.virtual_restore"(%s131, %weight_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s133, %weight_handle_0_0_12 = "atlas.virtual_mxu_load_weight"(%s132, %weight_0_12_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s134, %acc_0_0_12 = "atlas.virtual_mxu_accumulate"(%s133, %packed_0_12, %weight_handle_0_0_12, %acc_0_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s135, %weight_1_12_m0 = "atlas.virtual_restore"(%s134, %weight_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s136, %weight_handle_0_1_12 = "atlas.virtual_mxu_load_weight"(%s135, %weight_1_12_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s137, %acc_0_1_12 = "atlas.virtual_mxu_accumulate"(%s136, %packed_0_12, %weight_handle_0_1_12, %acc_0_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s138, %packed_0_13 = "atlas.virtual_restore"(%s137, %packed_cache_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s139, %weight_0_13_m0 = "atlas.virtual_restore"(%s138, %weight_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s140, %weight_handle_0_0_13 = "atlas.virtual_mxu_load_weight"(%s139, %weight_0_13_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s141, %acc_0_0_13 = "atlas.virtual_mxu_accumulate"(%s140, %packed_0_13, %weight_handle_0_0_13, %acc_0_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s142, %weight_1_13_m0 = "atlas.virtual_restore"(%s141, %weight_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s143, %weight_handle_0_1_13 = "atlas.virtual_mxu_load_weight"(%s142, %weight_1_13_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s144, %acc_0_1_13 = "atlas.virtual_mxu_accumulate"(%s143, %packed_0_13, %weight_handle_0_1_13, %acc_0_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s145, %packed_0_14 = "atlas.virtual_restore"(%s144, %packed_cache_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s146, %weight_0_14_m0 = "atlas.virtual_restore"(%s145, %weight_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s147, %weight_handle_0_0_14 = "atlas.virtual_mxu_load_weight"(%s146, %weight_0_14_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s148, %acc_0_0_14 = "atlas.virtual_mxu_accumulate"(%s147, %packed_0_14, %weight_handle_0_0_14, %acc_0_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s149, %weight_1_14_m0 = "atlas.virtual_restore"(%s148, %weight_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s150, %weight_handle_0_1_14 = "atlas.virtual_mxu_load_weight"(%s149, %weight_1_14_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s151, %acc_0_1_14 = "atlas.virtual_mxu_accumulate"(%s150, %packed_0_14, %weight_handle_0_1_14, %acc_0_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s152, %packed_0_15 = "atlas.virtual_restore"(%s151, %packed_cache_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s153, %weight_0_15_m0 = "atlas.virtual_restore"(%s152, %weight_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s154, %weight_handle_0_0_15 = "atlas.virtual_mxu_load_weight"(%s153, %weight_0_15_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s155, %acc_0_0_15 = "atlas.virtual_mxu_accumulate"(%s154, %packed_0_15, %weight_handle_0_0_15, %acc_0_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s156, %weight_1_15_m0 = "atlas.virtual_restore"(%s155, %weight_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s157, %weight_handle_0_1_15 = "atlas.virtual_mxu_load_weight"(%s156, %weight_1_15_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s158, %acc_0_1_15 = "atlas.virtual_mxu_accumulate"(%s157, %packed_0_15, %weight_handle_0_1_15, %acc_0_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s159, %packed_0_16 = "atlas.virtual_restore"(%s158, %packed_cache_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s160, %weight_0_16_m0 = "atlas.virtual_restore"(%s159, %weight_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s161, %weight_handle_0_0_16 = "atlas.virtual_mxu_load_weight"(%s160, %weight_0_16_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s162, %acc_0_0_16 = "atlas.virtual_mxu_accumulate"(%s161, %packed_0_16, %weight_handle_0_0_16, %acc_0_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s163, %weight_1_16_m0 = "atlas.virtual_restore"(%s162, %weight_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s164, %weight_handle_0_1_16 = "atlas.virtual_mxu_load_weight"(%s163, %weight_1_16_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s165, %acc_0_1_16 = "atlas.virtual_mxu_accumulate"(%s164, %packed_0_16, %weight_handle_0_1_16, %acc_0_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s166, %packed_0_17 = "atlas.virtual_restore"(%s165, %packed_cache_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s167, %weight_0_17_m0 = "atlas.virtual_restore"(%s166, %weight_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s168, %weight_handle_0_0_17 = "atlas.virtual_mxu_load_weight"(%s167, %weight_0_17_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s169, %acc_0_0_17 = "atlas.virtual_mxu_accumulate"(%s168, %packed_0_17, %weight_handle_0_0_17, %acc_0_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s170, %weight_1_17_m0 = "atlas.virtual_restore"(%s169, %weight_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s171, %weight_handle_0_1_17 = "atlas.virtual_mxu_load_weight"(%s170, %weight_1_17_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s172, %acc_0_1_17 = "atlas.virtual_mxu_accumulate"(%s171, %packed_0_17, %weight_handle_0_1_17, %acc_0_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s173, %packed_0_18 = "atlas.virtual_restore"(%s172, %packed_cache_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s174, %weight_0_18_m0 = "atlas.virtual_restore"(%s173, %weight_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s175, %weight_handle_0_0_18 = "atlas.virtual_mxu_load_weight"(%s174, %weight_0_18_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s176, %acc_0_0_18 = "atlas.virtual_mxu_accumulate"(%s175, %packed_0_18, %weight_handle_0_0_18, %acc_0_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s177, %weight_1_18_m0 = "atlas.virtual_restore"(%s176, %weight_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s178, %weight_handle_0_1_18 = "atlas.virtual_mxu_load_weight"(%s177, %weight_1_18_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s179, %acc_0_1_18 = "atlas.virtual_mxu_accumulate"(%s178, %packed_0_18, %weight_handle_0_1_18, %acc_0_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s180, %packed_0_19 = "atlas.virtual_restore"(%s179, %packed_cache_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s181, %weight_0_19_m0 = "atlas.virtual_restore"(%s180, %weight_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s182, %weight_handle_0_0_19 = "atlas.virtual_mxu_load_weight"(%s181, %weight_0_19_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s183, %acc_0_0_19 = "atlas.virtual_mxu_accumulate"(%s182, %packed_0_19, %weight_handle_0_0_19, %acc_0_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s184, %weight_1_19_m0 = "atlas.virtual_restore"(%s183, %weight_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s185, %weight_handle_0_1_19 = "atlas.virtual_mxu_load_weight"(%s184, %weight_1_19_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s186, %acc_0_1_19 = "atlas.virtual_mxu_accumulate"(%s185, %packed_0_19, %weight_handle_0_1_19, %acc_0_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s187, %packed_0_20 = "atlas.virtual_restore"(%s186, %packed_cache_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s188, %weight_0_20_m0 = "atlas.virtual_restore"(%s187, %weight_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s189, %weight_handle_0_0_20 = "atlas.virtual_mxu_load_weight"(%s188, %weight_0_20_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s190, %acc_0_0_20 = "atlas.virtual_mxu_accumulate"(%s189, %packed_0_20, %weight_handle_0_0_20, %acc_0_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s191, %weight_1_20_m0 = "atlas.virtual_restore"(%s190, %weight_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s192, %weight_handle_0_1_20 = "atlas.virtual_mxu_load_weight"(%s191, %weight_1_20_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s193, %acc_0_1_20 = "atlas.virtual_mxu_accumulate"(%s192, %packed_0_20, %weight_handle_0_1_20, %acc_0_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s194, %packed_0_21 = "atlas.virtual_restore"(%s193, %packed_cache_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s195, %weight_0_21_m0 = "atlas.virtual_restore"(%s194, %weight_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s196, %weight_handle_0_0_21 = "atlas.virtual_mxu_load_weight"(%s195, %weight_0_21_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s197, %acc_0_0_21 = "atlas.virtual_mxu_accumulate"(%s196, %packed_0_21, %weight_handle_0_0_21, %acc_0_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s198, %weight_1_21_m0 = "atlas.virtual_restore"(%s197, %weight_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s199, %weight_handle_0_1_21 = "atlas.virtual_mxu_load_weight"(%s198, %weight_1_21_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s200, %acc_0_1_21 = "atlas.virtual_mxu_accumulate"(%s199, %packed_0_21, %weight_handle_0_1_21, %acc_0_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s201, %packed_0_22 = "atlas.virtual_restore"(%s200, %packed_cache_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s202, %weight_0_22_m0 = "atlas.virtual_restore"(%s201, %weight_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s203, %weight_handle_0_0_22 = "atlas.virtual_mxu_load_weight"(%s202, %weight_0_22_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s204, %acc_0_0_22 = "atlas.virtual_mxu_accumulate"(%s203, %packed_0_22, %weight_handle_0_0_22, %acc_0_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s205, %weight_1_22_m0 = "atlas.virtual_restore"(%s204, %weight_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s206, %weight_handle_0_1_22 = "atlas.virtual_mxu_load_weight"(%s205, %weight_1_22_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s207, %acc_0_1_22 = "atlas.virtual_mxu_accumulate"(%s206, %packed_0_22, %weight_handle_0_1_22, %acc_0_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %scale_0 = "atlas.virtual_vpu_splat"() {bits = 13952 : i32} : () -> !atlas.virtual_bf16
    %s208, %raw_result_0_0 = "atlas.virtual_mxu_readout_bf16"(%s207, %acc_0_0_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_0 = "atlas.virtual_vpu_binary"(%raw_result_0_0, %scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s209 = "atlas.virtual_save"(%s208, %gate_output_0_0_slot, %gate_output_0_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s210, %raw_result_0_1 = "atlas.virtual_mxu_readout_bf16"(%s209, %acc_0_1_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_1 = "atlas.virtual_vpu_binary"(%raw_result_0_1, %scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s211 = "atlas.virtual_save"(%s210, %gate_output_0_1_slot, %gate_output_0_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s212, %packed_0_0_group2 = "atlas.virtual_restore"(%s211, %packed_cache_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s213, %weight_2_0_m0 = "atlas.virtual_restore"(%s212, %weight_2_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s214, %weight_handle_0_2_0 = "atlas.virtual_mxu_load_weight"(%s213, %weight_2_0_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s215, %acc_0_2_0 = "atlas.virtual_mxu_reset"(%s214, %packed_0_0_group2, %weight_handle_0_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s216, %weight_3_0_m0 = "atlas.virtual_restore"(%s215, %weight_3_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s217, %weight_handle_0_3_0 = "atlas.virtual_mxu_load_weight"(%s216, %weight_3_0_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s218, %acc_0_3_0 = "atlas.virtual_mxu_reset"(%s217, %packed_0_0_group2, %weight_handle_0_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s219, %packed_0_1_group2 = "atlas.virtual_restore"(%s218, %packed_cache_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s220, %weight_2_1_m0 = "atlas.virtual_restore"(%s219, %weight_2_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s221, %weight_handle_0_2_1 = "atlas.virtual_mxu_load_weight"(%s220, %weight_2_1_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s222, %acc_0_2_1 = "atlas.virtual_mxu_accumulate"(%s221, %packed_0_1_group2, %weight_handle_0_2_1, %acc_0_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s223, %weight_3_1_m0 = "atlas.virtual_restore"(%s222, %weight_3_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s224, %weight_handle_0_3_1 = "atlas.virtual_mxu_load_weight"(%s223, %weight_3_1_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s225, %acc_0_3_1 = "atlas.virtual_mxu_accumulate"(%s224, %packed_0_1_group2, %weight_handle_0_3_1, %acc_0_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s226, %packed_0_2_group2 = "atlas.virtual_restore"(%s225, %packed_cache_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s227, %weight_2_2_m0 = "atlas.virtual_restore"(%s226, %weight_2_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s228, %weight_handle_0_2_2 = "atlas.virtual_mxu_load_weight"(%s227, %weight_2_2_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s229, %acc_0_2_2 = "atlas.virtual_mxu_accumulate"(%s228, %packed_0_2_group2, %weight_handle_0_2_2, %acc_0_2_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s230, %weight_3_2_m0 = "atlas.virtual_restore"(%s229, %weight_3_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s231, %weight_handle_0_3_2 = "atlas.virtual_mxu_load_weight"(%s230, %weight_3_2_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s232, %acc_0_3_2 = "atlas.virtual_mxu_accumulate"(%s231, %packed_0_2_group2, %weight_handle_0_3_2, %acc_0_3_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s233, %packed_0_3_group2 = "atlas.virtual_restore"(%s232, %packed_cache_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s234, %weight_2_3_m0 = "atlas.virtual_restore"(%s233, %weight_2_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s235, %weight_handle_0_2_3 = "atlas.virtual_mxu_load_weight"(%s234, %weight_2_3_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s236, %acc_0_2_3 = "atlas.virtual_mxu_accumulate"(%s235, %packed_0_3_group2, %weight_handle_0_2_3, %acc_0_2_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s237, %weight_3_3_m0 = "atlas.virtual_restore"(%s236, %weight_3_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s238, %weight_handle_0_3_3 = "atlas.virtual_mxu_load_weight"(%s237, %weight_3_3_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s239, %acc_0_3_3 = "atlas.virtual_mxu_accumulate"(%s238, %packed_0_3_group2, %weight_handle_0_3_3, %acc_0_3_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s240, %packed_0_4_group2 = "atlas.virtual_restore"(%s239, %packed_cache_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s241, %weight_2_4_m0 = "atlas.virtual_restore"(%s240, %weight_2_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s242, %weight_handle_0_2_4 = "atlas.virtual_mxu_load_weight"(%s241, %weight_2_4_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s243, %acc_0_2_4 = "atlas.virtual_mxu_accumulate"(%s242, %packed_0_4_group2, %weight_handle_0_2_4, %acc_0_2_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s244, %weight_3_4_m0 = "atlas.virtual_restore"(%s243, %weight_3_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s245, %weight_handle_0_3_4 = "atlas.virtual_mxu_load_weight"(%s244, %weight_3_4_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s246, %acc_0_3_4 = "atlas.virtual_mxu_accumulate"(%s245, %packed_0_4_group2, %weight_handle_0_3_4, %acc_0_3_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s247, %packed_0_5_group2 = "atlas.virtual_restore"(%s246, %packed_cache_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s248, %weight_2_5_m0 = "atlas.virtual_restore"(%s247, %weight_2_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s249, %weight_handle_0_2_5 = "atlas.virtual_mxu_load_weight"(%s248, %weight_2_5_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s250, %acc_0_2_5 = "atlas.virtual_mxu_accumulate"(%s249, %packed_0_5_group2, %weight_handle_0_2_5, %acc_0_2_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s251, %weight_3_5_m0 = "atlas.virtual_restore"(%s250, %weight_3_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s252, %weight_handle_0_3_5 = "atlas.virtual_mxu_load_weight"(%s251, %weight_3_5_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s253, %acc_0_3_5 = "atlas.virtual_mxu_accumulate"(%s252, %packed_0_5_group2, %weight_handle_0_3_5, %acc_0_3_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s254, %packed_0_6_group2 = "atlas.virtual_restore"(%s253, %packed_cache_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s255, %weight_2_6_m0 = "atlas.virtual_restore"(%s254, %weight_2_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s256, %weight_handle_0_2_6 = "atlas.virtual_mxu_load_weight"(%s255, %weight_2_6_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s257, %acc_0_2_6 = "atlas.virtual_mxu_accumulate"(%s256, %packed_0_6_group2, %weight_handle_0_2_6, %acc_0_2_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s258, %weight_3_6_m0 = "atlas.virtual_restore"(%s257, %weight_3_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s259, %weight_handle_0_3_6 = "atlas.virtual_mxu_load_weight"(%s258, %weight_3_6_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s260, %acc_0_3_6 = "atlas.virtual_mxu_accumulate"(%s259, %packed_0_6_group2, %weight_handle_0_3_6, %acc_0_3_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s261, %packed_0_7_group2 = "atlas.virtual_restore"(%s260, %packed_cache_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s262, %weight_2_7_m0 = "atlas.virtual_restore"(%s261, %weight_2_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s263, %weight_handle_0_2_7 = "atlas.virtual_mxu_load_weight"(%s262, %weight_2_7_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s264, %acc_0_2_7 = "atlas.virtual_mxu_accumulate"(%s263, %packed_0_7_group2, %weight_handle_0_2_7, %acc_0_2_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s265, %weight_3_7_m0 = "atlas.virtual_restore"(%s264, %weight_3_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s266, %weight_handle_0_3_7 = "atlas.virtual_mxu_load_weight"(%s265, %weight_3_7_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s267, %acc_0_3_7 = "atlas.virtual_mxu_accumulate"(%s266, %packed_0_7_group2, %weight_handle_0_3_7, %acc_0_3_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s268, %packed_0_8_group2 = "atlas.virtual_restore"(%s267, %packed_cache_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s269, %weight_2_8_m0 = "atlas.virtual_restore"(%s268, %weight_2_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s270, %weight_handle_0_2_8 = "atlas.virtual_mxu_load_weight"(%s269, %weight_2_8_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s271, %acc_0_2_8 = "atlas.virtual_mxu_accumulate"(%s270, %packed_0_8_group2, %weight_handle_0_2_8, %acc_0_2_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s272, %weight_3_8_m0 = "atlas.virtual_restore"(%s271, %weight_3_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s273, %weight_handle_0_3_8 = "atlas.virtual_mxu_load_weight"(%s272, %weight_3_8_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s274, %acc_0_3_8 = "atlas.virtual_mxu_accumulate"(%s273, %packed_0_8_group2, %weight_handle_0_3_8, %acc_0_3_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s275, %packed_0_9_group2 = "atlas.virtual_restore"(%s274, %packed_cache_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s276, %weight_2_9_m0 = "atlas.virtual_restore"(%s275, %weight_2_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s277, %weight_handle_0_2_9 = "atlas.virtual_mxu_load_weight"(%s276, %weight_2_9_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s278, %acc_0_2_9 = "atlas.virtual_mxu_accumulate"(%s277, %packed_0_9_group2, %weight_handle_0_2_9, %acc_0_2_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s279, %weight_3_9_m0 = "atlas.virtual_restore"(%s278, %weight_3_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s280, %weight_handle_0_3_9 = "atlas.virtual_mxu_load_weight"(%s279, %weight_3_9_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s281, %acc_0_3_9 = "atlas.virtual_mxu_accumulate"(%s280, %packed_0_9_group2, %weight_handle_0_3_9, %acc_0_3_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s282, %packed_0_10_group2 = "atlas.virtual_restore"(%s281, %packed_cache_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s283, %weight_2_10_m0 = "atlas.virtual_restore"(%s282, %weight_2_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s284, %weight_handle_0_2_10 = "atlas.virtual_mxu_load_weight"(%s283, %weight_2_10_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s285, %acc_0_2_10 = "atlas.virtual_mxu_accumulate"(%s284, %packed_0_10_group2, %weight_handle_0_2_10, %acc_0_2_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s286, %weight_3_10_m0 = "atlas.virtual_restore"(%s285, %weight_3_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s287, %weight_handle_0_3_10 = "atlas.virtual_mxu_load_weight"(%s286, %weight_3_10_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s288, %acc_0_3_10 = "atlas.virtual_mxu_accumulate"(%s287, %packed_0_10_group2, %weight_handle_0_3_10, %acc_0_3_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s289, %packed_0_11_group2 = "atlas.virtual_restore"(%s288, %packed_cache_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s290, %weight_2_11_m0 = "atlas.virtual_restore"(%s289, %weight_2_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s291, %weight_handle_0_2_11 = "atlas.virtual_mxu_load_weight"(%s290, %weight_2_11_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s292, %acc_0_2_11 = "atlas.virtual_mxu_accumulate"(%s291, %packed_0_11_group2, %weight_handle_0_2_11, %acc_0_2_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s293, %weight_3_11_m0 = "atlas.virtual_restore"(%s292, %weight_3_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s294, %weight_handle_0_3_11 = "atlas.virtual_mxu_load_weight"(%s293, %weight_3_11_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s295, %acc_0_3_11 = "atlas.virtual_mxu_accumulate"(%s294, %packed_0_11_group2, %weight_handle_0_3_11, %acc_0_3_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s296, %packed_0_12_group2 = "atlas.virtual_restore"(%s295, %packed_cache_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s297, %weight_2_12_m0 = "atlas.virtual_restore"(%s296, %weight_2_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s298, %weight_handle_0_2_12 = "atlas.virtual_mxu_load_weight"(%s297, %weight_2_12_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s299, %acc_0_2_12 = "atlas.virtual_mxu_accumulate"(%s298, %packed_0_12_group2, %weight_handle_0_2_12, %acc_0_2_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s300, %weight_3_12_m0 = "atlas.virtual_restore"(%s299, %weight_3_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s301, %weight_handle_0_3_12 = "atlas.virtual_mxu_load_weight"(%s300, %weight_3_12_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s302, %acc_0_3_12 = "atlas.virtual_mxu_accumulate"(%s301, %packed_0_12_group2, %weight_handle_0_3_12, %acc_0_3_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s303, %packed_0_13_group2 = "atlas.virtual_restore"(%s302, %packed_cache_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s304, %weight_2_13_m0 = "atlas.virtual_restore"(%s303, %weight_2_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s305, %weight_handle_0_2_13 = "atlas.virtual_mxu_load_weight"(%s304, %weight_2_13_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s306, %acc_0_2_13 = "atlas.virtual_mxu_accumulate"(%s305, %packed_0_13_group2, %weight_handle_0_2_13, %acc_0_2_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s307, %weight_3_13_m0 = "atlas.virtual_restore"(%s306, %weight_3_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s308, %weight_handle_0_3_13 = "atlas.virtual_mxu_load_weight"(%s307, %weight_3_13_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s309, %acc_0_3_13 = "atlas.virtual_mxu_accumulate"(%s308, %packed_0_13_group2, %weight_handle_0_3_13, %acc_0_3_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s310, %packed_0_14_group2 = "atlas.virtual_restore"(%s309, %packed_cache_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s311, %weight_2_14_m0 = "atlas.virtual_restore"(%s310, %weight_2_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s312, %weight_handle_0_2_14 = "atlas.virtual_mxu_load_weight"(%s311, %weight_2_14_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s313, %acc_0_2_14 = "atlas.virtual_mxu_accumulate"(%s312, %packed_0_14_group2, %weight_handle_0_2_14, %acc_0_2_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s314, %weight_3_14_m0 = "atlas.virtual_restore"(%s313, %weight_3_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s315, %weight_handle_0_3_14 = "atlas.virtual_mxu_load_weight"(%s314, %weight_3_14_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s316, %acc_0_3_14 = "atlas.virtual_mxu_accumulate"(%s315, %packed_0_14_group2, %weight_handle_0_3_14, %acc_0_3_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s317, %packed_0_15_group2 = "atlas.virtual_restore"(%s316, %packed_cache_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s318, %weight_2_15_m0 = "atlas.virtual_restore"(%s317, %weight_2_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s319, %weight_handle_0_2_15 = "atlas.virtual_mxu_load_weight"(%s318, %weight_2_15_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s320, %acc_0_2_15 = "atlas.virtual_mxu_accumulate"(%s319, %packed_0_15_group2, %weight_handle_0_2_15, %acc_0_2_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s321, %weight_3_15_m0 = "atlas.virtual_restore"(%s320, %weight_3_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s322, %weight_handle_0_3_15 = "atlas.virtual_mxu_load_weight"(%s321, %weight_3_15_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s323, %acc_0_3_15 = "atlas.virtual_mxu_accumulate"(%s322, %packed_0_15_group2, %weight_handle_0_3_15, %acc_0_3_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s324, %packed_0_16_group2 = "atlas.virtual_restore"(%s323, %packed_cache_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s325, %weight_2_16_m0 = "atlas.virtual_restore"(%s324, %weight_2_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s326, %weight_handle_0_2_16 = "atlas.virtual_mxu_load_weight"(%s325, %weight_2_16_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s327, %acc_0_2_16 = "atlas.virtual_mxu_accumulate"(%s326, %packed_0_16_group2, %weight_handle_0_2_16, %acc_0_2_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s328, %weight_3_16_m0 = "atlas.virtual_restore"(%s327, %weight_3_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s329, %weight_handle_0_3_16 = "atlas.virtual_mxu_load_weight"(%s328, %weight_3_16_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s330, %acc_0_3_16 = "atlas.virtual_mxu_accumulate"(%s329, %packed_0_16_group2, %weight_handle_0_3_16, %acc_0_3_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s331, %packed_0_17_group2 = "atlas.virtual_restore"(%s330, %packed_cache_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s332, %weight_2_17_m0 = "atlas.virtual_restore"(%s331, %weight_2_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s333, %weight_handle_0_2_17 = "atlas.virtual_mxu_load_weight"(%s332, %weight_2_17_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s334, %acc_0_2_17 = "atlas.virtual_mxu_accumulate"(%s333, %packed_0_17_group2, %weight_handle_0_2_17, %acc_0_2_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s335, %weight_3_17_m0 = "atlas.virtual_restore"(%s334, %weight_3_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s336, %weight_handle_0_3_17 = "atlas.virtual_mxu_load_weight"(%s335, %weight_3_17_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s337, %acc_0_3_17 = "atlas.virtual_mxu_accumulate"(%s336, %packed_0_17_group2, %weight_handle_0_3_17, %acc_0_3_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s338, %packed_0_18_group2 = "atlas.virtual_restore"(%s337, %packed_cache_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s339, %weight_2_18_m0 = "atlas.virtual_restore"(%s338, %weight_2_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s340, %weight_handle_0_2_18 = "atlas.virtual_mxu_load_weight"(%s339, %weight_2_18_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s341, %acc_0_2_18 = "atlas.virtual_mxu_accumulate"(%s340, %packed_0_18_group2, %weight_handle_0_2_18, %acc_0_2_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s342, %weight_3_18_m0 = "atlas.virtual_restore"(%s341, %weight_3_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s343, %weight_handle_0_3_18 = "atlas.virtual_mxu_load_weight"(%s342, %weight_3_18_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s344, %acc_0_3_18 = "atlas.virtual_mxu_accumulate"(%s343, %packed_0_18_group2, %weight_handle_0_3_18, %acc_0_3_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s345, %packed_0_19_group2 = "atlas.virtual_restore"(%s344, %packed_cache_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s346, %weight_2_19_m0 = "atlas.virtual_restore"(%s345, %weight_2_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s347, %weight_handle_0_2_19 = "atlas.virtual_mxu_load_weight"(%s346, %weight_2_19_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s348, %acc_0_2_19 = "atlas.virtual_mxu_accumulate"(%s347, %packed_0_19_group2, %weight_handle_0_2_19, %acc_0_2_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s349, %weight_3_19_m0 = "atlas.virtual_restore"(%s348, %weight_3_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s350, %weight_handle_0_3_19 = "atlas.virtual_mxu_load_weight"(%s349, %weight_3_19_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s351, %acc_0_3_19 = "atlas.virtual_mxu_accumulate"(%s350, %packed_0_19_group2, %weight_handle_0_3_19, %acc_0_3_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s352, %packed_0_20_group2 = "atlas.virtual_restore"(%s351, %packed_cache_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s353, %weight_2_20_m0 = "atlas.virtual_restore"(%s352, %weight_2_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s354, %weight_handle_0_2_20 = "atlas.virtual_mxu_load_weight"(%s353, %weight_2_20_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s355, %acc_0_2_20 = "atlas.virtual_mxu_accumulate"(%s354, %packed_0_20_group2, %weight_handle_0_2_20, %acc_0_2_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s356, %weight_3_20_m0 = "atlas.virtual_restore"(%s355, %weight_3_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s357, %weight_handle_0_3_20 = "atlas.virtual_mxu_load_weight"(%s356, %weight_3_20_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s358, %acc_0_3_20 = "atlas.virtual_mxu_accumulate"(%s357, %packed_0_20_group2, %weight_handle_0_3_20, %acc_0_3_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s359, %packed_0_21_group2 = "atlas.virtual_restore"(%s358, %packed_cache_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s360, %weight_2_21_m0 = "atlas.virtual_restore"(%s359, %weight_2_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s361, %weight_handle_0_2_21 = "atlas.virtual_mxu_load_weight"(%s360, %weight_2_21_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s362, %acc_0_2_21 = "atlas.virtual_mxu_accumulate"(%s361, %packed_0_21_group2, %weight_handle_0_2_21, %acc_0_2_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s363, %weight_3_21_m0 = "atlas.virtual_restore"(%s362, %weight_3_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s364, %weight_handle_0_3_21 = "atlas.virtual_mxu_load_weight"(%s363, %weight_3_21_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s365, %acc_0_3_21 = "atlas.virtual_mxu_accumulate"(%s364, %packed_0_21_group2, %weight_handle_0_3_21, %acc_0_3_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s366, %packed_0_22_group2 = "atlas.virtual_restore"(%s365, %packed_cache_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s367, %weight_2_22_m0 = "atlas.virtual_restore"(%s366, %weight_2_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s368, %weight_handle_0_2_22 = "atlas.virtual_mxu_load_weight"(%s367, %weight_2_22_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s369, %acc_0_2_22 = "atlas.virtual_mxu_accumulate"(%s368, %packed_0_22_group2, %weight_handle_0_2_22, %acc_0_2_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s370, %weight_3_22_m0 = "atlas.virtual_restore"(%s369, %weight_3_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s371, %weight_handle_0_3_22 = "atlas.virtual_mxu_load_weight"(%s370, %weight_3_22_m0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s372, %acc_0_3_22 = "atlas.virtual_mxu_accumulate"(%s371, %packed_0_22_group2, %weight_handle_0_3_22, %acc_0_3_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %scale_0_group2 = "atlas.virtual_vpu_splat"() {bits = 13952 : i32} : () -> !atlas.virtual_bf16
    %s373, %raw_result_0_2 = "atlas.virtual_mxu_readout_bf16"(%s372, %acc_0_2_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_2 = "atlas.virtual_vpu_binary"(%raw_result_0_2, %scale_0_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s374 = "atlas.virtual_save"(%s373, %gate_output_0_2_slot, %gate_output_0_2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s375, %raw_result_0_3 = "atlas.virtual_mxu_readout_bf16"(%s374, %acc_0_3_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_3 = "atlas.virtual_vpu_binary"(%raw_result_0_3, %scale_0_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s376 = "atlas.virtual_save"(%s375, %gate_output_0_3_slot, %gate_output_0_3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s377, %activation_1_0_cache = "atlas.virtual_restore"(%s376, %activation_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_0_m1_value = "atlas.virtual_pack_fp8"(%activation_1_0_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s378 = "atlas.virtual_save"(%s377, %packed_cache_0_slot, %packed_cache_0_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s379, %activation_1_1_cache = "atlas.virtual_restore"(%s378, %activation_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_1_m1_value = "atlas.virtual_pack_fp8"(%activation_1_1_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s380 = "atlas.virtual_save"(%s379, %packed_cache_1_slot, %packed_cache_1_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s381, %activation_1_2_cache = "atlas.virtual_restore"(%s380, %activation_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_2_m1_value = "atlas.virtual_pack_fp8"(%activation_1_2_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s382 = "atlas.virtual_save"(%s381, %packed_cache_2_slot, %packed_cache_2_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s383, %activation_1_3_cache = "atlas.virtual_restore"(%s382, %activation_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_3_m1_value = "atlas.virtual_pack_fp8"(%activation_1_3_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s384 = "atlas.virtual_save"(%s383, %packed_cache_3_slot, %packed_cache_3_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s385, %activation_1_4_cache = "atlas.virtual_restore"(%s384, %activation_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_4_m1_value = "atlas.virtual_pack_fp8"(%activation_1_4_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s386 = "atlas.virtual_save"(%s385, %packed_cache_4_slot, %packed_cache_4_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s387, %activation_1_5_cache = "atlas.virtual_restore"(%s386, %activation_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_5_m1_value = "atlas.virtual_pack_fp8"(%activation_1_5_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s388 = "atlas.virtual_save"(%s387, %packed_cache_5_slot, %packed_cache_5_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s389, %activation_1_6_cache = "atlas.virtual_restore"(%s388, %activation_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_6_m1_value = "atlas.virtual_pack_fp8"(%activation_1_6_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s390 = "atlas.virtual_save"(%s389, %packed_cache_6_slot, %packed_cache_6_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s391, %activation_1_7_cache = "atlas.virtual_restore"(%s390, %activation_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_7_m1_value = "atlas.virtual_pack_fp8"(%activation_1_7_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s392 = "atlas.virtual_save"(%s391, %packed_cache_7_slot, %packed_cache_7_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s393, %activation_1_8_cache = "atlas.virtual_restore"(%s392, %activation_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_8_m1_value = "atlas.virtual_pack_fp8"(%activation_1_8_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s394 = "atlas.virtual_save"(%s393, %packed_cache_8_slot, %packed_cache_8_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s395, %activation_1_9_cache = "atlas.virtual_restore"(%s394, %activation_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_9_m1_value = "atlas.virtual_pack_fp8"(%activation_1_9_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s396 = "atlas.virtual_save"(%s395, %packed_cache_9_slot, %packed_cache_9_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s397, %activation_1_10_cache = "atlas.virtual_restore"(%s396, %activation_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_10_m1_value = "atlas.virtual_pack_fp8"(%activation_1_10_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s398 = "atlas.virtual_save"(%s397, %packed_cache_10_slot, %packed_cache_10_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s399, %activation_1_11_cache = "atlas.virtual_restore"(%s398, %activation_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_11_m1_value = "atlas.virtual_pack_fp8"(%activation_1_11_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s400 = "atlas.virtual_save"(%s399, %packed_cache_11_slot, %packed_cache_11_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s401, %activation_1_12_cache = "atlas.virtual_restore"(%s400, %activation_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_12_m1_value = "atlas.virtual_pack_fp8"(%activation_1_12_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s402 = "atlas.virtual_save"(%s401, %packed_cache_12_slot, %packed_cache_12_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s403, %activation_1_13_cache = "atlas.virtual_restore"(%s402, %activation_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_13_m1_value = "atlas.virtual_pack_fp8"(%activation_1_13_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s404 = "atlas.virtual_save"(%s403, %packed_cache_13_slot, %packed_cache_13_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s405, %activation_1_14_cache = "atlas.virtual_restore"(%s404, %activation_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_14_m1_value = "atlas.virtual_pack_fp8"(%activation_1_14_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s406 = "atlas.virtual_save"(%s405, %packed_cache_14_slot, %packed_cache_14_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s407, %activation_1_15_cache = "atlas.virtual_restore"(%s406, %activation_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_15_m1_value = "atlas.virtual_pack_fp8"(%activation_1_15_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s408 = "atlas.virtual_save"(%s407, %packed_cache_15_slot, %packed_cache_15_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s409, %activation_1_16_cache = "atlas.virtual_restore"(%s408, %activation_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_16_m1_value = "atlas.virtual_pack_fp8"(%activation_1_16_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s410 = "atlas.virtual_save"(%s409, %packed_cache_16_slot, %packed_cache_16_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s411, %activation_1_17_cache = "atlas.virtual_restore"(%s410, %activation_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_17_m1_value = "atlas.virtual_pack_fp8"(%activation_1_17_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s412 = "atlas.virtual_save"(%s411, %packed_cache_17_slot, %packed_cache_17_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s413, %activation_1_18_cache = "atlas.virtual_restore"(%s412, %activation_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_18_m1_value = "atlas.virtual_pack_fp8"(%activation_1_18_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s414 = "atlas.virtual_save"(%s413, %packed_cache_18_slot, %packed_cache_18_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s415, %activation_1_19_cache = "atlas.virtual_restore"(%s414, %activation_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_19_m1_value = "atlas.virtual_pack_fp8"(%activation_1_19_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s416 = "atlas.virtual_save"(%s415, %packed_cache_19_slot, %packed_cache_19_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s417, %activation_1_20_cache = "atlas.virtual_restore"(%s416, %activation_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_20_m1_value = "atlas.virtual_pack_fp8"(%activation_1_20_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s418 = "atlas.virtual_save"(%s417, %packed_cache_20_slot, %packed_cache_20_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s419, %activation_1_21_cache = "atlas.virtual_restore"(%s418, %activation_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_21_m1_value = "atlas.virtual_pack_fp8"(%activation_1_21_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s420 = "atlas.virtual_save"(%s419, %packed_cache_21_slot, %packed_cache_21_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s421, %activation_1_22_cache = "atlas.virtual_restore"(%s420, %activation_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_cache_22_m1_value = "atlas.virtual_pack_fp8"(%activation_1_22_cache) {scale_code = 121 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s422 = "atlas.virtual_save"(%s421, %packed_cache_22_slot, %packed_cache_22_m1_value) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_fp8) -> !atlas.virtual_state
    %s423, %packed_1_0 = "atlas.virtual_restore"(%s422, %packed_cache_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s424, %weight_0_0_m1 = "atlas.virtual_restore"(%s423, %weight_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s425, %weight_handle_1_0_0 = "atlas.virtual_mxu_load_weight"(%s424, %weight_0_0_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s426, %acc_1_0_0 = "atlas.virtual_mxu_reset"(%s425, %packed_1_0, %weight_handle_1_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s427, %weight_1_0_m1 = "atlas.virtual_restore"(%s426, %weight_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s428, %weight_handle_1_1_0 = "atlas.virtual_mxu_load_weight"(%s427, %weight_1_0_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s429, %acc_1_1_0 = "atlas.virtual_mxu_reset"(%s428, %packed_1_0, %weight_handle_1_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s430, %packed_1_1 = "atlas.virtual_restore"(%s429, %packed_cache_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s431, %weight_0_1_m1 = "atlas.virtual_restore"(%s430, %weight_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s432, %weight_handle_1_0_1 = "atlas.virtual_mxu_load_weight"(%s431, %weight_0_1_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s433, %acc_1_0_1 = "atlas.virtual_mxu_accumulate"(%s432, %packed_1_1, %weight_handle_1_0_1, %acc_1_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s434, %weight_1_1_m1 = "atlas.virtual_restore"(%s433, %weight_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s435, %weight_handle_1_1_1 = "atlas.virtual_mxu_load_weight"(%s434, %weight_1_1_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s436, %acc_1_1_1 = "atlas.virtual_mxu_accumulate"(%s435, %packed_1_1, %weight_handle_1_1_1, %acc_1_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s437, %packed_1_2 = "atlas.virtual_restore"(%s436, %packed_cache_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s438, %weight_0_2_m1 = "atlas.virtual_restore"(%s437, %weight_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s439, %weight_handle_1_0_2 = "atlas.virtual_mxu_load_weight"(%s438, %weight_0_2_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s440, %acc_1_0_2 = "atlas.virtual_mxu_accumulate"(%s439, %packed_1_2, %weight_handle_1_0_2, %acc_1_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s441, %weight_1_2_m1 = "atlas.virtual_restore"(%s440, %weight_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s442, %weight_handle_1_1_2 = "atlas.virtual_mxu_load_weight"(%s441, %weight_1_2_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s443, %acc_1_1_2 = "atlas.virtual_mxu_accumulate"(%s442, %packed_1_2, %weight_handle_1_1_2, %acc_1_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s444, %packed_1_3 = "atlas.virtual_restore"(%s443, %packed_cache_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s445, %weight_0_3_m1 = "atlas.virtual_restore"(%s444, %weight_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s446, %weight_handle_1_0_3 = "atlas.virtual_mxu_load_weight"(%s445, %weight_0_3_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s447, %acc_1_0_3 = "atlas.virtual_mxu_accumulate"(%s446, %packed_1_3, %weight_handle_1_0_3, %acc_1_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s448, %weight_1_3_m1 = "atlas.virtual_restore"(%s447, %weight_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s449, %weight_handle_1_1_3 = "atlas.virtual_mxu_load_weight"(%s448, %weight_1_3_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s450, %acc_1_1_3 = "atlas.virtual_mxu_accumulate"(%s449, %packed_1_3, %weight_handle_1_1_3, %acc_1_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s451, %packed_1_4 = "atlas.virtual_restore"(%s450, %packed_cache_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s452, %weight_0_4_m1 = "atlas.virtual_restore"(%s451, %weight_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s453, %weight_handle_1_0_4 = "atlas.virtual_mxu_load_weight"(%s452, %weight_0_4_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s454, %acc_1_0_4 = "atlas.virtual_mxu_accumulate"(%s453, %packed_1_4, %weight_handle_1_0_4, %acc_1_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s455, %weight_1_4_m1 = "atlas.virtual_restore"(%s454, %weight_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s456, %weight_handle_1_1_4 = "atlas.virtual_mxu_load_weight"(%s455, %weight_1_4_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s457, %acc_1_1_4 = "atlas.virtual_mxu_accumulate"(%s456, %packed_1_4, %weight_handle_1_1_4, %acc_1_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s458, %packed_1_5 = "atlas.virtual_restore"(%s457, %packed_cache_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s459, %weight_0_5_m1 = "atlas.virtual_restore"(%s458, %weight_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s460, %weight_handle_1_0_5 = "atlas.virtual_mxu_load_weight"(%s459, %weight_0_5_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s461, %acc_1_0_5 = "atlas.virtual_mxu_accumulate"(%s460, %packed_1_5, %weight_handle_1_0_5, %acc_1_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s462, %weight_1_5_m1 = "atlas.virtual_restore"(%s461, %weight_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s463, %weight_handle_1_1_5 = "atlas.virtual_mxu_load_weight"(%s462, %weight_1_5_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s464, %acc_1_1_5 = "atlas.virtual_mxu_accumulate"(%s463, %packed_1_5, %weight_handle_1_1_5, %acc_1_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s465, %packed_1_6 = "atlas.virtual_restore"(%s464, %packed_cache_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s466, %weight_0_6_m1 = "atlas.virtual_restore"(%s465, %weight_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s467, %weight_handle_1_0_6 = "atlas.virtual_mxu_load_weight"(%s466, %weight_0_6_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s468, %acc_1_0_6 = "atlas.virtual_mxu_accumulate"(%s467, %packed_1_6, %weight_handle_1_0_6, %acc_1_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s469, %weight_1_6_m1 = "atlas.virtual_restore"(%s468, %weight_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s470, %weight_handle_1_1_6 = "atlas.virtual_mxu_load_weight"(%s469, %weight_1_6_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s471, %acc_1_1_6 = "atlas.virtual_mxu_accumulate"(%s470, %packed_1_6, %weight_handle_1_1_6, %acc_1_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s472, %packed_1_7 = "atlas.virtual_restore"(%s471, %packed_cache_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s473, %weight_0_7_m1 = "atlas.virtual_restore"(%s472, %weight_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s474, %weight_handle_1_0_7 = "atlas.virtual_mxu_load_weight"(%s473, %weight_0_7_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s475, %acc_1_0_7 = "atlas.virtual_mxu_accumulate"(%s474, %packed_1_7, %weight_handle_1_0_7, %acc_1_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s476, %weight_1_7_m1 = "atlas.virtual_restore"(%s475, %weight_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s477, %weight_handle_1_1_7 = "atlas.virtual_mxu_load_weight"(%s476, %weight_1_7_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s478, %acc_1_1_7 = "atlas.virtual_mxu_accumulate"(%s477, %packed_1_7, %weight_handle_1_1_7, %acc_1_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s479, %packed_1_8 = "atlas.virtual_restore"(%s478, %packed_cache_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s480, %weight_0_8_m1 = "atlas.virtual_restore"(%s479, %weight_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s481, %weight_handle_1_0_8 = "atlas.virtual_mxu_load_weight"(%s480, %weight_0_8_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s482, %acc_1_0_8 = "atlas.virtual_mxu_accumulate"(%s481, %packed_1_8, %weight_handle_1_0_8, %acc_1_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s483, %weight_1_8_m1 = "atlas.virtual_restore"(%s482, %weight_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s484, %weight_handle_1_1_8 = "atlas.virtual_mxu_load_weight"(%s483, %weight_1_8_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s485, %acc_1_1_8 = "atlas.virtual_mxu_accumulate"(%s484, %packed_1_8, %weight_handle_1_1_8, %acc_1_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s486, %packed_1_9 = "atlas.virtual_restore"(%s485, %packed_cache_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s487, %weight_0_9_m1 = "atlas.virtual_restore"(%s486, %weight_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s488, %weight_handle_1_0_9 = "atlas.virtual_mxu_load_weight"(%s487, %weight_0_9_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s489, %acc_1_0_9 = "atlas.virtual_mxu_accumulate"(%s488, %packed_1_9, %weight_handle_1_0_9, %acc_1_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s490, %weight_1_9_m1 = "atlas.virtual_restore"(%s489, %weight_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s491, %weight_handle_1_1_9 = "atlas.virtual_mxu_load_weight"(%s490, %weight_1_9_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s492, %acc_1_1_9 = "atlas.virtual_mxu_accumulate"(%s491, %packed_1_9, %weight_handle_1_1_9, %acc_1_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s493, %packed_1_10 = "atlas.virtual_restore"(%s492, %packed_cache_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s494, %weight_0_10_m1 = "atlas.virtual_restore"(%s493, %weight_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s495, %weight_handle_1_0_10 = "atlas.virtual_mxu_load_weight"(%s494, %weight_0_10_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s496, %acc_1_0_10 = "atlas.virtual_mxu_accumulate"(%s495, %packed_1_10, %weight_handle_1_0_10, %acc_1_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s497, %weight_1_10_m1 = "atlas.virtual_restore"(%s496, %weight_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s498, %weight_handle_1_1_10 = "atlas.virtual_mxu_load_weight"(%s497, %weight_1_10_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s499, %acc_1_1_10 = "atlas.virtual_mxu_accumulate"(%s498, %packed_1_10, %weight_handle_1_1_10, %acc_1_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s500, %packed_1_11 = "atlas.virtual_restore"(%s499, %packed_cache_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s501, %weight_0_11_m1 = "atlas.virtual_restore"(%s500, %weight_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s502, %weight_handle_1_0_11 = "atlas.virtual_mxu_load_weight"(%s501, %weight_0_11_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s503, %acc_1_0_11 = "atlas.virtual_mxu_accumulate"(%s502, %packed_1_11, %weight_handle_1_0_11, %acc_1_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s504, %weight_1_11_m1 = "atlas.virtual_restore"(%s503, %weight_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s505, %weight_handle_1_1_11 = "atlas.virtual_mxu_load_weight"(%s504, %weight_1_11_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s506, %acc_1_1_11 = "atlas.virtual_mxu_accumulate"(%s505, %packed_1_11, %weight_handle_1_1_11, %acc_1_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s507, %packed_1_12 = "atlas.virtual_restore"(%s506, %packed_cache_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s508, %weight_0_12_m1 = "atlas.virtual_restore"(%s507, %weight_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s509, %weight_handle_1_0_12 = "atlas.virtual_mxu_load_weight"(%s508, %weight_0_12_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s510, %acc_1_0_12 = "atlas.virtual_mxu_accumulate"(%s509, %packed_1_12, %weight_handle_1_0_12, %acc_1_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s511, %weight_1_12_m1 = "atlas.virtual_restore"(%s510, %weight_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s512, %weight_handle_1_1_12 = "atlas.virtual_mxu_load_weight"(%s511, %weight_1_12_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s513, %acc_1_1_12 = "atlas.virtual_mxu_accumulate"(%s512, %packed_1_12, %weight_handle_1_1_12, %acc_1_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s514, %packed_1_13 = "atlas.virtual_restore"(%s513, %packed_cache_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s515, %weight_0_13_m1 = "atlas.virtual_restore"(%s514, %weight_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s516, %weight_handle_1_0_13 = "atlas.virtual_mxu_load_weight"(%s515, %weight_0_13_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s517, %acc_1_0_13 = "atlas.virtual_mxu_accumulate"(%s516, %packed_1_13, %weight_handle_1_0_13, %acc_1_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s518, %weight_1_13_m1 = "atlas.virtual_restore"(%s517, %weight_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s519, %weight_handle_1_1_13 = "atlas.virtual_mxu_load_weight"(%s518, %weight_1_13_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s520, %acc_1_1_13 = "atlas.virtual_mxu_accumulate"(%s519, %packed_1_13, %weight_handle_1_1_13, %acc_1_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s521, %packed_1_14 = "atlas.virtual_restore"(%s520, %packed_cache_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s522, %weight_0_14_m1 = "atlas.virtual_restore"(%s521, %weight_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s523, %weight_handle_1_0_14 = "atlas.virtual_mxu_load_weight"(%s522, %weight_0_14_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s524, %acc_1_0_14 = "atlas.virtual_mxu_accumulate"(%s523, %packed_1_14, %weight_handle_1_0_14, %acc_1_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s525, %weight_1_14_m1 = "atlas.virtual_restore"(%s524, %weight_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s526, %weight_handle_1_1_14 = "atlas.virtual_mxu_load_weight"(%s525, %weight_1_14_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s527, %acc_1_1_14 = "atlas.virtual_mxu_accumulate"(%s526, %packed_1_14, %weight_handle_1_1_14, %acc_1_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s528, %packed_1_15 = "atlas.virtual_restore"(%s527, %packed_cache_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s529, %weight_0_15_m1 = "atlas.virtual_restore"(%s528, %weight_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s530, %weight_handle_1_0_15 = "atlas.virtual_mxu_load_weight"(%s529, %weight_0_15_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s531, %acc_1_0_15 = "atlas.virtual_mxu_accumulate"(%s530, %packed_1_15, %weight_handle_1_0_15, %acc_1_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s532, %weight_1_15_m1 = "atlas.virtual_restore"(%s531, %weight_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s533, %weight_handle_1_1_15 = "atlas.virtual_mxu_load_weight"(%s532, %weight_1_15_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s534, %acc_1_1_15 = "atlas.virtual_mxu_accumulate"(%s533, %packed_1_15, %weight_handle_1_1_15, %acc_1_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s535, %packed_1_16 = "atlas.virtual_restore"(%s534, %packed_cache_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s536, %weight_0_16_m1 = "atlas.virtual_restore"(%s535, %weight_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s537, %weight_handle_1_0_16 = "atlas.virtual_mxu_load_weight"(%s536, %weight_0_16_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s538, %acc_1_0_16 = "atlas.virtual_mxu_accumulate"(%s537, %packed_1_16, %weight_handle_1_0_16, %acc_1_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s539, %weight_1_16_m1 = "atlas.virtual_restore"(%s538, %weight_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s540, %weight_handle_1_1_16 = "atlas.virtual_mxu_load_weight"(%s539, %weight_1_16_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s541, %acc_1_1_16 = "atlas.virtual_mxu_accumulate"(%s540, %packed_1_16, %weight_handle_1_1_16, %acc_1_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s542, %packed_1_17 = "atlas.virtual_restore"(%s541, %packed_cache_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s543, %weight_0_17_m1 = "atlas.virtual_restore"(%s542, %weight_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s544, %weight_handle_1_0_17 = "atlas.virtual_mxu_load_weight"(%s543, %weight_0_17_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s545, %acc_1_0_17 = "atlas.virtual_mxu_accumulate"(%s544, %packed_1_17, %weight_handle_1_0_17, %acc_1_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s546, %weight_1_17_m1 = "atlas.virtual_restore"(%s545, %weight_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s547, %weight_handle_1_1_17 = "atlas.virtual_mxu_load_weight"(%s546, %weight_1_17_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s548, %acc_1_1_17 = "atlas.virtual_mxu_accumulate"(%s547, %packed_1_17, %weight_handle_1_1_17, %acc_1_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s549, %packed_1_18 = "atlas.virtual_restore"(%s548, %packed_cache_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s550, %weight_0_18_m1 = "atlas.virtual_restore"(%s549, %weight_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s551, %weight_handle_1_0_18 = "atlas.virtual_mxu_load_weight"(%s550, %weight_0_18_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s552, %acc_1_0_18 = "atlas.virtual_mxu_accumulate"(%s551, %packed_1_18, %weight_handle_1_0_18, %acc_1_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s553, %weight_1_18_m1 = "atlas.virtual_restore"(%s552, %weight_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s554, %weight_handle_1_1_18 = "atlas.virtual_mxu_load_weight"(%s553, %weight_1_18_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s555, %acc_1_1_18 = "atlas.virtual_mxu_accumulate"(%s554, %packed_1_18, %weight_handle_1_1_18, %acc_1_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s556, %packed_1_19 = "atlas.virtual_restore"(%s555, %packed_cache_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s557, %weight_0_19_m1 = "atlas.virtual_restore"(%s556, %weight_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s558, %weight_handle_1_0_19 = "atlas.virtual_mxu_load_weight"(%s557, %weight_0_19_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s559, %acc_1_0_19 = "atlas.virtual_mxu_accumulate"(%s558, %packed_1_19, %weight_handle_1_0_19, %acc_1_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s560, %weight_1_19_m1 = "atlas.virtual_restore"(%s559, %weight_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s561, %weight_handle_1_1_19 = "atlas.virtual_mxu_load_weight"(%s560, %weight_1_19_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s562, %acc_1_1_19 = "atlas.virtual_mxu_accumulate"(%s561, %packed_1_19, %weight_handle_1_1_19, %acc_1_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s563, %packed_1_20 = "atlas.virtual_restore"(%s562, %packed_cache_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s564, %weight_0_20_m1 = "atlas.virtual_restore"(%s563, %weight_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s565, %weight_handle_1_0_20 = "atlas.virtual_mxu_load_weight"(%s564, %weight_0_20_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s566, %acc_1_0_20 = "atlas.virtual_mxu_accumulate"(%s565, %packed_1_20, %weight_handle_1_0_20, %acc_1_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s567, %weight_1_20_m1 = "atlas.virtual_restore"(%s566, %weight_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s568, %weight_handle_1_1_20 = "atlas.virtual_mxu_load_weight"(%s567, %weight_1_20_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s569, %acc_1_1_20 = "atlas.virtual_mxu_accumulate"(%s568, %packed_1_20, %weight_handle_1_1_20, %acc_1_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s570, %packed_1_21 = "atlas.virtual_restore"(%s569, %packed_cache_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s571, %weight_0_21_m1 = "atlas.virtual_restore"(%s570, %weight_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s572, %weight_handle_1_0_21 = "atlas.virtual_mxu_load_weight"(%s571, %weight_0_21_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s573, %acc_1_0_21 = "atlas.virtual_mxu_accumulate"(%s572, %packed_1_21, %weight_handle_1_0_21, %acc_1_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s574, %weight_1_21_m1 = "atlas.virtual_restore"(%s573, %weight_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s575, %weight_handle_1_1_21 = "atlas.virtual_mxu_load_weight"(%s574, %weight_1_21_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s576, %acc_1_1_21 = "atlas.virtual_mxu_accumulate"(%s575, %packed_1_21, %weight_handle_1_1_21, %acc_1_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s577, %packed_1_22 = "atlas.virtual_restore"(%s576, %packed_cache_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s578, %weight_0_22_m1 = "atlas.virtual_restore"(%s577, %weight_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s579, %weight_handle_1_0_22 = "atlas.virtual_mxu_load_weight"(%s578, %weight_0_22_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s580, %acc_1_0_22 = "atlas.virtual_mxu_accumulate"(%s579, %packed_1_22, %weight_handle_1_0_22, %acc_1_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s581, %weight_1_22_m1 = "atlas.virtual_restore"(%s580, %weight_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s582, %weight_handle_1_1_22 = "atlas.virtual_mxu_load_weight"(%s581, %weight_1_22_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s583, %acc_1_1_22 = "atlas.virtual_mxu_accumulate"(%s582, %packed_1_22, %weight_handle_1_1_22, %acc_1_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %scale_1 = "atlas.virtual_vpu_splat"() {bits = 13952 : i32} : () -> !atlas.virtual_bf16
    %s584, %raw_result_1_0 = "atlas.virtual_mxu_readout_bf16"(%s583, %acc_1_0_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_0 = "atlas.virtual_vpu_binary"(%raw_result_1_0, %scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s585 = "atlas.virtual_save"(%s584, %gate_output_1_0_slot, %gate_output_1_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s586, %raw_result_1_1 = "atlas.virtual_mxu_readout_bf16"(%s585, %acc_1_1_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_1 = "atlas.virtual_vpu_binary"(%raw_result_1_1, %scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s587 = "atlas.virtual_save"(%s586, %gate_output_1_1_slot, %gate_output_1_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s588, %packed_1_0_group2 = "atlas.virtual_restore"(%s587, %packed_cache_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s589, %weight_2_0_m1 = "atlas.virtual_restore"(%s588, %weight_2_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s590, %weight_handle_1_2_0 = "atlas.virtual_mxu_load_weight"(%s589, %weight_2_0_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s591, %acc_1_2_0 = "atlas.virtual_mxu_reset"(%s590, %packed_1_0_group2, %weight_handle_1_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s592, %weight_3_0_m1 = "atlas.virtual_restore"(%s591, %weight_3_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s593, %weight_handle_1_3_0 = "atlas.virtual_mxu_load_weight"(%s592, %weight_3_0_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s594, %acc_1_3_0 = "atlas.virtual_mxu_reset"(%s593, %packed_1_0_group2, %weight_handle_1_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s595, %packed_1_1_group2 = "atlas.virtual_restore"(%s594, %packed_cache_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s596, %weight_2_1_m1 = "atlas.virtual_restore"(%s595, %weight_2_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s597, %weight_handle_1_2_1 = "atlas.virtual_mxu_load_weight"(%s596, %weight_2_1_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s598, %acc_1_2_1 = "atlas.virtual_mxu_accumulate"(%s597, %packed_1_1_group2, %weight_handle_1_2_1, %acc_1_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s599, %weight_3_1_m1 = "atlas.virtual_restore"(%s598, %weight_3_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s600, %weight_handle_1_3_1 = "atlas.virtual_mxu_load_weight"(%s599, %weight_3_1_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s601, %acc_1_3_1 = "atlas.virtual_mxu_accumulate"(%s600, %packed_1_1_group2, %weight_handle_1_3_1, %acc_1_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s602, %packed_1_2_group2 = "atlas.virtual_restore"(%s601, %packed_cache_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s603, %weight_2_2_m1 = "atlas.virtual_restore"(%s602, %weight_2_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s604, %weight_handle_1_2_2 = "atlas.virtual_mxu_load_weight"(%s603, %weight_2_2_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s605, %acc_1_2_2 = "atlas.virtual_mxu_accumulate"(%s604, %packed_1_2_group2, %weight_handle_1_2_2, %acc_1_2_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s606, %weight_3_2_m1 = "atlas.virtual_restore"(%s605, %weight_3_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s607, %weight_handle_1_3_2 = "atlas.virtual_mxu_load_weight"(%s606, %weight_3_2_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s608, %acc_1_3_2 = "atlas.virtual_mxu_accumulate"(%s607, %packed_1_2_group2, %weight_handle_1_3_2, %acc_1_3_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s609, %packed_1_3_group2 = "atlas.virtual_restore"(%s608, %packed_cache_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s610, %weight_2_3_m1 = "atlas.virtual_restore"(%s609, %weight_2_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s611, %weight_handle_1_2_3 = "atlas.virtual_mxu_load_weight"(%s610, %weight_2_3_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s612, %acc_1_2_3 = "atlas.virtual_mxu_accumulate"(%s611, %packed_1_3_group2, %weight_handle_1_2_3, %acc_1_2_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s613, %weight_3_3_m1 = "atlas.virtual_restore"(%s612, %weight_3_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s614, %weight_handle_1_3_3 = "atlas.virtual_mxu_load_weight"(%s613, %weight_3_3_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s615, %acc_1_3_3 = "atlas.virtual_mxu_accumulate"(%s614, %packed_1_3_group2, %weight_handle_1_3_3, %acc_1_3_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s616, %packed_1_4_group2 = "atlas.virtual_restore"(%s615, %packed_cache_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s617, %weight_2_4_m1 = "atlas.virtual_restore"(%s616, %weight_2_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s618, %weight_handle_1_2_4 = "atlas.virtual_mxu_load_weight"(%s617, %weight_2_4_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s619, %acc_1_2_4 = "atlas.virtual_mxu_accumulate"(%s618, %packed_1_4_group2, %weight_handle_1_2_4, %acc_1_2_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s620, %weight_3_4_m1 = "atlas.virtual_restore"(%s619, %weight_3_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s621, %weight_handle_1_3_4 = "atlas.virtual_mxu_load_weight"(%s620, %weight_3_4_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s622, %acc_1_3_4 = "atlas.virtual_mxu_accumulate"(%s621, %packed_1_4_group2, %weight_handle_1_3_4, %acc_1_3_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s623, %packed_1_5_group2 = "atlas.virtual_restore"(%s622, %packed_cache_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s624, %weight_2_5_m1 = "atlas.virtual_restore"(%s623, %weight_2_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s625, %weight_handle_1_2_5 = "atlas.virtual_mxu_load_weight"(%s624, %weight_2_5_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s626, %acc_1_2_5 = "atlas.virtual_mxu_accumulate"(%s625, %packed_1_5_group2, %weight_handle_1_2_5, %acc_1_2_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s627, %weight_3_5_m1 = "atlas.virtual_restore"(%s626, %weight_3_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s628, %weight_handle_1_3_5 = "atlas.virtual_mxu_load_weight"(%s627, %weight_3_5_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s629, %acc_1_3_5 = "atlas.virtual_mxu_accumulate"(%s628, %packed_1_5_group2, %weight_handle_1_3_5, %acc_1_3_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s630, %packed_1_6_group2 = "atlas.virtual_restore"(%s629, %packed_cache_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s631, %weight_2_6_m1 = "atlas.virtual_restore"(%s630, %weight_2_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s632, %weight_handle_1_2_6 = "atlas.virtual_mxu_load_weight"(%s631, %weight_2_6_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s633, %acc_1_2_6 = "atlas.virtual_mxu_accumulate"(%s632, %packed_1_6_group2, %weight_handle_1_2_6, %acc_1_2_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s634, %weight_3_6_m1 = "atlas.virtual_restore"(%s633, %weight_3_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s635, %weight_handle_1_3_6 = "atlas.virtual_mxu_load_weight"(%s634, %weight_3_6_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s636, %acc_1_3_6 = "atlas.virtual_mxu_accumulate"(%s635, %packed_1_6_group2, %weight_handle_1_3_6, %acc_1_3_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s637, %packed_1_7_group2 = "atlas.virtual_restore"(%s636, %packed_cache_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s638, %weight_2_7_m1 = "atlas.virtual_restore"(%s637, %weight_2_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s639, %weight_handle_1_2_7 = "atlas.virtual_mxu_load_weight"(%s638, %weight_2_7_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s640, %acc_1_2_7 = "atlas.virtual_mxu_accumulate"(%s639, %packed_1_7_group2, %weight_handle_1_2_7, %acc_1_2_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s641, %weight_3_7_m1 = "atlas.virtual_restore"(%s640, %weight_3_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s642, %weight_handle_1_3_7 = "atlas.virtual_mxu_load_weight"(%s641, %weight_3_7_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s643, %acc_1_3_7 = "atlas.virtual_mxu_accumulate"(%s642, %packed_1_7_group2, %weight_handle_1_3_7, %acc_1_3_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s644, %packed_1_8_group2 = "atlas.virtual_restore"(%s643, %packed_cache_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s645, %weight_2_8_m1 = "atlas.virtual_restore"(%s644, %weight_2_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s646, %weight_handle_1_2_8 = "atlas.virtual_mxu_load_weight"(%s645, %weight_2_8_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s647, %acc_1_2_8 = "atlas.virtual_mxu_accumulate"(%s646, %packed_1_8_group2, %weight_handle_1_2_8, %acc_1_2_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s648, %weight_3_8_m1 = "atlas.virtual_restore"(%s647, %weight_3_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s649, %weight_handle_1_3_8 = "atlas.virtual_mxu_load_weight"(%s648, %weight_3_8_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s650, %acc_1_3_8 = "atlas.virtual_mxu_accumulate"(%s649, %packed_1_8_group2, %weight_handle_1_3_8, %acc_1_3_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s651, %packed_1_9_group2 = "atlas.virtual_restore"(%s650, %packed_cache_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s652, %weight_2_9_m1 = "atlas.virtual_restore"(%s651, %weight_2_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s653, %weight_handle_1_2_9 = "atlas.virtual_mxu_load_weight"(%s652, %weight_2_9_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s654, %acc_1_2_9 = "atlas.virtual_mxu_accumulate"(%s653, %packed_1_9_group2, %weight_handle_1_2_9, %acc_1_2_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s655, %weight_3_9_m1 = "atlas.virtual_restore"(%s654, %weight_3_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s656, %weight_handle_1_3_9 = "atlas.virtual_mxu_load_weight"(%s655, %weight_3_9_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s657, %acc_1_3_9 = "atlas.virtual_mxu_accumulate"(%s656, %packed_1_9_group2, %weight_handle_1_3_9, %acc_1_3_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s658, %packed_1_10_group2 = "atlas.virtual_restore"(%s657, %packed_cache_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s659, %weight_2_10_m1 = "atlas.virtual_restore"(%s658, %weight_2_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s660, %weight_handle_1_2_10 = "atlas.virtual_mxu_load_weight"(%s659, %weight_2_10_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s661, %acc_1_2_10 = "atlas.virtual_mxu_accumulate"(%s660, %packed_1_10_group2, %weight_handle_1_2_10, %acc_1_2_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s662, %weight_3_10_m1 = "atlas.virtual_restore"(%s661, %weight_3_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s663, %weight_handle_1_3_10 = "atlas.virtual_mxu_load_weight"(%s662, %weight_3_10_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s664, %acc_1_3_10 = "atlas.virtual_mxu_accumulate"(%s663, %packed_1_10_group2, %weight_handle_1_3_10, %acc_1_3_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s665, %packed_1_11_group2 = "atlas.virtual_restore"(%s664, %packed_cache_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s666, %weight_2_11_m1 = "atlas.virtual_restore"(%s665, %weight_2_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s667, %weight_handle_1_2_11 = "atlas.virtual_mxu_load_weight"(%s666, %weight_2_11_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s668, %acc_1_2_11 = "atlas.virtual_mxu_accumulate"(%s667, %packed_1_11_group2, %weight_handle_1_2_11, %acc_1_2_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s669, %weight_3_11_m1 = "atlas.virtual_restore"(%s668, %weight_3_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s670, %weight_handle_1_3_11 = "atlas.virtual_mxu_load_weight"(%s669, %weight_3_11_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s671, %acc_1_3_11 = "atlas.virtual_mxu_accumulate"(%s670, %packed_1_11_group2, %weight_handle_1_3_11, %acc_1_3_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s672, %packed_1_12_group2 = "atlas.virtual_restore"(%s671, %packed_cache_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s673, %weight_2_12_m1 = "atlas.virtual_restore"(%s672, %weight_2_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s674, %weight_handle_1_2_12 = "atlas.virtual_mxu_load_weight"(%s673, %weight_2_12_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s675, %acc_1_2_12 = "atlas.virtual_mxu_accumulate"(%s674, %packed_1_12_group2, %weight_handle_1_2_12, %acc_1_2_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s676, %weight_3_12_m1 = "atlas.virtual_restore"(%s675, %weight_3_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s677, %weight_handle_1_3_12 = "atlas.virtual_mxu_load_weight"(%s676, %weight_3_12_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s678, %acc_1_3_12 = "atlas.virtual_mxu_accumulate"(%s677, %packed_1_12_group2, %weight_handle_1_3_12, %acc_1_3_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s679, %packed_1_13_group2 = "atlas.virtual_restore"(%s678, %packed_cache_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s680, %weight_2_13_m1 = "atlas.virtual_restore"(%s679, %weight_2_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s681, %weight_handle_1_2_13 = "atlas.virtual_mxu_load_weight"(%s680, %weight_2_13_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s682, %acc_1_2_13 = "atlas.virtual_mxu_accumulate"(%s681, %packed_1_13_group2, %weight_handle_1_2_13, %acc_1_2_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s683, %weight_3_13_m1 = "atlas.virtual_restore"(%s682, %weight_3_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s684, %weight_handle_1_3_13 = "atlas.virtual_mxu_load_weight"(%s683, %weight_3_13_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s685, %acc_1_3_13 = "atlas.virtual_mxu_accumulate"(%s684, %packed_1_13_group2, %weight_handle_1_3_13, %acc_1_3_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s686, %packed_1_14_group2 = "atlas.virtual_restore"(%s685, %packed_cache_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s687, %weight_2_14_m1 = "atlas.virtual_restore"(%s686, %weight_2_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s688, %weight_handle_1_2_14 = "atlas.virtual_mxu_load_weight"(%s687, %weight_2_14_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s689, %acc_1_2_14 = "atlas.virtual_mxu_accumulate"(%s688, %packed_1_14_group2, %weight_handle_1_2_14, %acc_1_2_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s690, %weight_3_14_m1 = "atlas.virtual_restore"(%s689, %weight_3_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s691, %weight_handle_1_3_14 = "atlas.virtual_mxu_load_weight"(%s690, %weight_3_14_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s692, %acc_1_3_14 = "atlas.virtual_mxu_accumulate"(%s691, %packed_1_14_group2, %weight_handle_1_3_14, %acc_1_3_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s693, %packed_1_15_group2 = "atlas.virtual_restore"(%s692, %packed_cache_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s694, %weight_2_15_m1 = "atlas.virtual_restore"(%s693, %weight_2_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s695, %weight_handle_1_2_15 = "atlas.virtual_mxu_load_weight"(%s694, %weight_2_15_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s696, %acc_1_2_15 = "atlas.virtual_mxu_accumulate"(%s695, %packed_1_15_group2, %weight_handle_1_2_15, %acc_1_2_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s697, %weight_3_15_m1 = "atlas.virtual_restore"(%s696, %weight_3_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s698, %weight_handle_1_3_15 = "atlas.virtual_mxu_load_weight"(%s697, %weight_3_15_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s699, %acc_1_3_15 = "atlas.virtual_mxu_accumulate"(%s698, %packed_1_15_group2, %weight_handle_1_3_15, %acc_1_3_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s700, %packed_1_16_group2 = "atlas.virtual_restore"(%s699, %packed_cache_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s701, %weight_2_16_m1 = "atlas.virtual_restore"(%s700, %weight_2_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s702, %weight_handle_1_2_16 = "atlas.virtual_mxu_load_weight"(%s701, %weight_2_16_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s703, %acc_1_2_16 = "atlas.virtual_mxu_accumulate"(%s702, %packed_1_16_group2, %weight_handle_1_2_16, %acc_1_2_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s704, %weight_3_16_m1 = "atlas.virtual_restore"(%s703, %weight_3_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s705, %weight_handle_1_3_16 = "atlas.virtual_mxu_load_weight"(%s704, %weight_3_16_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s706, %acc_1_3_16 = "atlas.virtual_mxu_accumulate"(%s705, %packed_1_16_group2, %weight_handle_1_3_16, %acc_1_3_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s707, %packed_1_17_group2 = "atlas.virtual_restore"(%s706, %packed_cache_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s708, %weight_2_17_m1 = "atlas.virtual_restore"(%s707, %weight_2_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s709, %weight_handle_1_2_17 = "atlas.virtual_mxu_load_weight"(%s708, %weight_2_17_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s710, %acc_1_2_17 = "atlas.virtual_mxu_accumulate"(%s709, %packed_1_17_group2, %weight_handle_1_2_17, %acc_1_2_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s711, %weight_3_17_m1 = "atlas.virtual_restore"(%s710, %weight_3_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s712, %weight_handle_1_3_17 = "atlas.virtual_mxu_load_weight"(%s711, %weight_3_17_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s713, %acc_1_3_17 = "atlas.virtual_mxu_accumulate"(%s712, %packed_1_17_group2, %weight_handle_1_3_17, %acc_1_3_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s714, %packed_1_18_group2 = "atlas.virtual_restore"(%s713, %packed_cache_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s715, %weight_2_18_m1 = "atlas.virtual_restore"(%s714, %weight_2_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s716, %weight_handle_1_2_18 = "atlas.virtual_mxu_load_weight"(%s715, %weight_2_18_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s717, %acc_1_2_18 = "atlas.virtual_mxu_accumulate"(%s716, %packed_1_18_group2, %weight_handle_1_2_18, %acc_1_2_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s718, %weight_3_18_m1 = "atlas.virtual_restore"(%s717, %weight_3_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s719, %weight_handle_1_3_18 = "atlas.virtual_mxu_load_weight"(%s718, %weight_3_18_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s720, %acc_1_3_18 = "atlas.virtual_mxu_accumulate"(%s719, %packed_1_18_group2, %weight_handle_1_3_18, %acc_1_3_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s721, %packed_1_19_group2 = "atlas.virtual_restore"(%s720, %packed_cache_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s722, %weight_2_19_m1 = "atlas.virtual_restore"(%s721, %weight_2_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s723, %weight_handle_1_2_19 = "atlas.virtual_mxu_load_weight"(%s722, %weight_2_19_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s724, %acc_1_2_19 = "atlas.virtual_mxu_accumulate"(%s723, %packed_1_19_group2, %weight_handle_1_2_19, %acc_1_2_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s725, %weight_3_19_m1 = "atlas.virtual_restore"(%s724, %weight_3_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s726, %weight_handle_1_3_19 = "atlas.virtual_mxu_load_weight"(%s725, %weight_3_19_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s727, %acc_1_3_19 = "atlas.virtual_mxu_accumulate"(%s726, %packed_1_19_group2, %weight_handle_1_3_19, %acc_1_3_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s728, %packed_1_20_group2 = "atlas.virtual_restore"(%s727, %packed_cache_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s729, %weight_2_20_m1 = "atlas.virtual_restore"(%s728, %weight_2_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s730, %weight_handle_1_2_20 = "atlas.virtual_mxu_load_weight"(%s729, %weight_2_20_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s731, %acc_1_2_20 = "atlas.virtual_mxu_accumulate"(%s730, %packed_1_20_group2, %weight_handle_1_2_20, %acc_1_2_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s732, %weight_3_20_m1 = "atlas.virtual_restore"(%s731, %weight_3_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s733, %weight_handle_1_3_20 = "atlas.virtual_mxu_load_weight"(%s732, %weight_3_20_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s734, %acc_1_3_20 = "atlas.virtual_mxu_accumulate"(%s733, %packed_1_20_group2, %weight_handle_1_3_20, %acc_1_3_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s735, %packed_1_21_group2 = "atlas.virtual_restore"(%s734, %packed_cache_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s736, %weight_2_21_m1 = "atlas.virtual_restore"(%s735, %weight_2_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s737, %weight_handle_1_2_21 = "atlas.virtual_mxu_load_weight"(%s736, %weight_2_21_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s738, %acc_1_2_21 = "atlas.virtual_mxu_accumulate"(%s737, %packed_1_21_group2, %weight_handle_1_2_21, %acc_1_2_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s739, %weight_3_21_m1 = "atlas.virtual_restore"(%s738, %weight_3_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s740, %weight_handle_1_3_21 = "atlas.virtual_mxu_load_weight"(%s739, %weight_3_21_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s741, %acc_1_3_21 = "atlas.virtual_mxu_accumulate"(%s740, %packed_1_21_group2, %weight_handle_1_3_21, %acc_1_3_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s742, %packed_1_22_group2 = "atlas.virtual_restore"(%s741, %packed_cache_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s743, %weight_2_22_m1 = "atlas.virtual_restore"(%s742, %weight_2_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s744, %weight_handle_1_2_22 = "atlas.virtual_mxu_load_weight"(%s743, %weight_2_22_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s745, %acc_1_2_22 = "atlas.virtual_mxu_accumulate"(%s744, %packed_1_22_group2, %weight_handle_1_2_22, %acc_1_2_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s746, %weight_3_22_m1 = "atlas.virtual_restore"(%s745, %weight_3_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s747, %weight_handle_1_3_22 = "atlas.virtual_mxu_load_weight"(%s746, %weight_3_22_m1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s748, %acc_1_3_22 = "atlas.virtual_mxu_accumulate"(%s747, %packed_1_22_group2, %weight_handle_1_3_22, %acc_1_3_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %scale_1_group2 = "atlas.virtual_vpu_splat"() {bits = 13952 : i32} : () -> !atlas.virtual_bf16
    %s749, %raw_result_1_2 = "atlas.virtual_mxu_readout_bf16"(%s748, %acc_1_2_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_2 = "atlas.virtual_vpu_binary"(%raw_result_1_2, %scale_1_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s750 = "atlas.virtual_save"(%s749, %gate_output_1_2_slot, %gate_output_1_2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s751, %raw_result_1_3 = "atlas.virtual_mxu_readout_bf16"(%s750, %acc_1_3_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_3 = "atlas.virtual_vpu_binary"(%raw_result_1_3, %scale_1_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s752 = "atlas.virtual_save"(%s751, %gate_output_1_3_slot, %gate_output_1_3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s752 : !atlas.virtual_state
  }
}
