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
    %packed_0_0 = "atlas.virtual_pack_fp8"(%activation_0_0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s2, %weight_0_0_m0 = "atlas.virtual_restore"(%s1, %weight_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s3, %weight_handle_0_0_0 = "atlas.virtual_mxu_load_weight"(%s2, %weight_0_0_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %acc_0_0_0 = "atlas.virtual_mxu_reset"(%s3, %packed_0_0, %weight_handle_0_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %weight_1_0_m0 = "atlas.virtual_restore"(%s4, %weight_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s6, %weight_handle_0_1_0 = "atlas.virtual_mxu_load_weight"(%s5, %weight_1_0_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s7, %acc_0_1_0 = "atlas.virtual_mxu_reset"(%s6, %packed_0_0, %weight_handle_0_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s8, %activation_0_1 = "atlas.virtual_restore"(%s7, %activation_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_1 = "atlas.virtual_pack_fp8"(%activation_0_1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s9, %weight_0_1_m0 = "atlas.virtual_restore"(%s8, %weight_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s10, %weight_handle_0_0_1 = "atlas.virtual_mxu_load_weight"(%s9, %weight_0_1_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s11, %acc_0_0_1 = "atlas.virtual_mxu_accumulate"(%s10, %packed_0_1, %weight_handle_0_0_1, %acc_0_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s12, %weight_1_1_m0 = "atlas.virtual_restore"(%s11, %weight_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s13, %weight_handle_0_1_1 = "atlas.virtual_mxu_load_weight"(%s12, %weight_1_1_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s14, %acc_0_1_1 = "atlas.virtual_mxu_accumulate"(%s13, %packed_0_1, %weight_handle_0_1_1, %acc_0_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s15, %activation_0_2 = "atlas.virtual_restore"(%s14, %activation_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_2 = "atlas.virtual_pack_fp8"(%activation_0_2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s16, %weight_0_2_m0 = "atlas.virtual_restore"(%s15, %weight_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s17, %weight_handle_0_0_2 = "atlas.virtual_mxu_load_weight"(%s16, %weight_0_2_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s18, %acc_0_0_2 = "atlas.virtual_mxu_accumulate"(%s17, %packed_0_2, %weight_handle_0_0_2, %acc_0_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s19, %weight_1_2_m0 = "atlas.virtual_restore"(%s18, %weight_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s20, %weight_handle_0_1_2 = "atlas.virtual_mxu_load_weight"(%s19, %weight_1_2_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s21, %acc_0_1_2 = "atlas.virtual_mxu_accumulate"(%s20, %packed_0_2, %weight_handle_0_1_2, %acc_0_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s22, %activation_0_3 = "atlas.virtual_restore"(%s21, %activation_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_3 = "atlas.virtual_pack_fp8"(%activation_0_3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s23, %weight_0_3_m0 = "atlas.virtual_restore"(%s22, %weight_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s24, %weight_handle_0_0_3 = "atlas.virtual_mxu_load_weight"(%s23, %weight_0_3_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s25, %acc_0_0_3 = "atlas.virtual_mxu_accumulate"(%s24, %packed_0_3, %weight_handle_0_0_3, %acc_0_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s26, %weight_1_3_m0 = "atlas.virtual_restore"(%s25, %weight_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s27, %weight_handle_0_1_3 = "atlas.virtual_mxu_load_weight"(%s26, %weight_1_3_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s28, %acc_0_1_3 = "atlas.virtual_mxu_accumulate"(%s27, %packed_0_3, %weight_handle_0_1_3, %acc_0_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s29, %activation_0_4 = "atlas.virtual_restore"(%s28, %activation_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_4 = "atlas.virtual_pack_fp8"(%activation_0_4) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s30, %weight_0_4_m0 = "atlas.virtual_restore"(%s29, %weight_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s31, %weight_handle_0_0_4 = "atlas.virtual_mxu_load_weight"(%s30, %weight_0_4_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s32, %acc_0_0_4 = "atlas.virtual_mxu_accumulate"(%s31, %packed_0_4, %weight_handle_0_0_4, %acc_0_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s33, %weight_1_4_m0 = "atlas.virtual_restore"(%s32, %weight_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s34, %weight_handle_0_1_4 = "atlas.virtual_mxu_load_weight"(%s33, %weight_1_4_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s35, %acc_0_1_4 = "atlas.virtual_mxu_accumulate"(%s34, %packed_0_4, %weight_handle_0_1_4, %acc_0_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s36, %activation_0_5 = "atlas.virtual_restore"(%s35, %activation_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_5 = "atlas.virtual_pack_fp8"(%activation_0_5) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s37, %weight_0_5_m0 = "atlas.virtual_restore"(%s36, %weight_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s38, %weight_handle_0_0_5 = "atlas.virtual_mxu_load_weight"(%s37, %weight_0_5_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s39, %acc_0_0_5 = "atlas.virtual_mxu_accumulate"(%s38, %packed_0_5, %weight_handle_0_0_5, %acc_0_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s40, %weight_1_5_m0 = "atlas.virtual_restore"(%s39, %weight_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s41, %weight_handle_0_1_5 = "atlas.virtual_mxu_load_weight"(%s40, %weight_1_5_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s42, %acc_0_1_5 = "atlas.virtual_mxu_accumulate"(%s41, %packed_0_5, %weight_handle_0_1_5, %acc_0_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s43, %activation_0_6 = "atlas.virtual_restore"(%s42, %activation_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_6 = "atlas.virtual_pack_fp8"(%activation_0_6) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s44, %weight_0_6_m0 = "atlas.virtual_restore"(%s43, %weight_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s45, %weight_handle_0_0_6 = "atlas.virtual_mxu_load_weight"(%s44, %weight_0_6_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s46, %acc_0_0_6 = "atlas.virtual_mxu_accumulate"(%s45, %packed_0_6, %weight_handle_0_0_6, %acc_0_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s47, %weight_1_6_m0 = "atlas.virtual_restore"(%s46, %weight_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s48, %weight_handle_0_1_6 = "atlas.virtual_mxu_load_weight"(%s47, %weight_1_6_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s49, %acc_0_1_6 = "atlas.virtual_mxu_accumulate"(%s48, %packed_0_6, %weight_handle_0_1_6, %acc_0_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s50, %activation_0_7 = "atlas.virtual_restore"(%s49, %activation_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_7 = "atlas.virtual_pack_fp8"(%activation_0_7) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s51, %weight_0_7_m0 = "atlas.virtual_restore"(%s50, %weight_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s52, %weight_handle_0_0_7 = "atlas.virtual_mxu_load_weight"(%s51, %weight_0_7_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s53, %acc_0_0_7 = "atlas.virtual_mxu_accumulate"(%s52, %packed_0_7, %weight_handle_0_0_7, %acc_0_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s54, %weight_1_7_m0 = "atlas.virtual_restore"(%s53, %weight_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s55, %weight_handle_0_1_7 = "atlas.virtual_mxu_load_weight"(%s54, %weight_1_7_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s56, %acc_0_1_7 = "atlas.virtual_mxu_accumulate"(%s55, %packed_0_7, %weight_handle_0_1_7, %acc_0_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s57, %activation_0_8 = "atlas.virtual_restore"(%s56, %activation_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_8 = "atlas.virtual_pack_fp8"(%activation_0_8) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s58, %weight_0_8_m0 = "atlas.virtual_restore"(%s57, %weight_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s59, %weight_handle_0_0_8 = "atlas.virtual_mxu_load_weight"(%s58, %weight_0_8_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s60, %acc_0_0_8 = "atlas.virtual_mxu_accumulate"(%s59, %packed_0_8, %weight_handle_0_0_8, %acc_0_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s61, %weight_1_8_m0 = "atlas.virtual_restore"(%s60, %weight_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s62, %weight_handle_0_1_8 = "atlas.virtual_mxu_load_weight"(%s61, %weight_1_8_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s63, %acc_0_1_8 = "atlas.virtual_mxu_accumulate"(%s62, %packed_0_8, %weight_handle_0_1_8, %acc_0_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s64, %activation_0_9 = "atlas.virtual_restore"(%s63, %activation_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_9 = "atlas.virtual_pack_fp8"(%activation_0_9) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s65, %weight_0_9_m0 = "atlas.virtual_restore"(%s64, %weight_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s66, %weight_handle_0_0_9 = "atlas.virtual_mxu_load_weight"(%s65, %weight_0_9_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s67, %acc_0_0_9 = "atlas.virtual_mxu_accumulate"(%s66, %packed_0_9, %weight_handle_0_0_9, %acc_0_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s68, %weight_1_9_m0 = "atlas.virtual_restore"(%s67, %weight_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s69, %weight_handle_0_1_9 = "atlas.virtual_mxu_load_weight"(%s68, %weight_1_9_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s70, %acc_0_1_9 = "atlas.virtual_mxu_accumulate"(%s69, %packed_0_9, %weight_handle_0_1_9, %acc_0_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s71, %activation_0_10 = "atlas.virtual_restore"(%s70, %activation_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_10 = "atlas.virtual_pack_fp8"(%activation_0_10) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s72, %weight_0_10_m0 = "atlas.virtual_restore"(%s71, %weight_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s73, %weight_handle_0_0_10 = "atlas.virtual_mxu_load_weight"(%s72, %weight_0_10_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s74, %acc_0_0_10 = "atlas.virtual_mxu_accumulate"(%s73, %packed_0_10, %weight_handle_0_0_10, %acc_0_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s75, %weight_1_10_m0 = "atlas.virtual_restore"(%s74, %weight_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s76, %weight_handle_0_1_10 = "atlas.virtual_mxu_load_weight"(%s75, %weight_1_10_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s77, %acc_0_1_10 = "atlas.virtual_mxu_accumulate"(%s76, %packed_0_10, %weight_handle_0_1_10, %acc_0_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s78, %activation_0_11 = "atlas.virtual_restore"(%s77, %activation_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_11 = "atlas.virtual_pack_fp8"(%activation_0_11) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s79, %weight_0_11_m0 = "atlas.virtual_restore"(%s78, %weight_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s80, %weight_handle_0_0_11 = "atlas.virtual_mxu_load_weight"(%s79, %weight_0_11_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s81, %acc_0_0_11 = "atlas.virtual_mxu_accumulate"(%s80, %packed_0_11, %weight_handle_0_0_11, %acc_0_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s82, %weight_1_11_m0 = "atlas.virtual_restore"(%s81, %weight_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s83, %weight_handle_0_1_11 = "atlas.virtual_mxu_load_weight"(%s82, %weight_1_11_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s84, %acc_0_1_11 = "atlas.virtual_mxu_accumulate"(%s83, %packed_0_11, %weight_handle_0_1_11, %acc_0_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s85, %activation_0_12 = "atlas.virtual_restore"(%s84, %activation_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_12 = "atlas.virtual_pack_fp8"(%activation_0_12) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s86, %weight_0_12_m0 = "atlas.virtual_restore"(%s85, %weight_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s87, %weight_handle_0_0_12 = "atlas.virtual_mxu_load_weight"(%s86, %weight_0_12_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s88, %acc_0_0_12 = "atlas.virtual_mxu_accumulate"(%s87, %packed_0_12, %weight_handle_0_0_12, %acc_0_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s89, %weight_1_12_m0 = "atlas.virtual_restore"(%s88, %weight_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s90, %weight_handle_0_1_12 = "atlas.virtual_mxu_load_weight"(%s89, %weight_1_12_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s91, %acc_0_1_12 = "atlas.virtual_mxu_accumulate"(%s90, %packed_0_12, %weight_handle_0_1_12, %acc_0_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s92, %activation_0_13 = "atlas.virtual_restore"(%s91, %activation_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_13 = "atlas.virtual_pack_fp8"(%activation_0_13) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s93, %weight_0_13_m0 = "atlas.virtual_restore"(%s92, %weight_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s94, %weight_handle_0_0_13 = "atlas.virtual_mxu_load_weight"(%s93, %weight_0_13_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s95, %acc_0_0_13 = "atlas.virtual_mxu_accumulate"(%s94, %packed_0_13, %weight_handle_0_0_13, %acc_0_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s96, %weight_1_13_m0 = "atlas.virtual_restore"(%s95, %weight_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s97, %weight_handle_0_1_13 = "atlas.virtual_mxu_load_weight"(%s96, %weight_1_13_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s98, %acc_0_1_13 = "atlas.virtual_mxu_accumulate"(%s97, %packed_0_13, %weight_handle_0_1_13, %acc_0_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s99, %activation_0_14 = "atlas.virtual_restore"(%s98, %activation_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_14 = "atlas.virtual_pack_fp8"(%activation_0_14) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s100, %weight_0_14_m0 = "atlas.virtual_restore"(%s99, %weight_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s101, %weight_handle_0_0_14 = "atlas.virtual_mxu_load_weight"(%s100, %weight_0_14_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s102, %acc_0_0_14 = "atlas.virtual_mxu_accumulate"(%s101, %packed_0_14, %weight_handle_0_0_14, %acc_0_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s103, %weight_1_14_m0 = "atlas.virtual_restore"(%s102, %weight_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s104, %weight_handle_0_1_14 = "atlas.virtual_mxu_load_weight"(%s103, %weight_1_14_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s105, %acc_0_1_14 = "atlas.virtual_mxu_accumulate"(%s104, %packed_0_14, %weight_handle_0_1_14, %acc_0_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s106, %activation_0_15 = "atlas.virtual_restore"(%s105, %activation_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_15 = "atlas.virtual_pack_fp8"(%activation_0_15) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s107, %weight_0_15_m0 = "atlas.virtual_restore"(%s106, %weight_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s108, %weight_handle_0_0_15 = "atlas.virtual_mxu_load_weight"(%s107, %weight_0_15_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s109, %acc_0_0_15 = "atlas.virtual_mxu_accumulate"(%s108, %packed_0_15, %weight_handle_0_0_15, %acc_0_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s110, %weight_1_15_m0 = "atlas.virtual_restore"(%s109, %weight_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s111, %weight_handle_0_1_15 = "atlas.virtual_mxu_load_weight"(%s110, %weight_1_15_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s112, %acc_0_1_15 = "atlas.virtual_mxu_accumulate"(%s111, %packed_0_15, %weight_handle_0_1_15, %acc_0_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s113, %activation_0_16 = "atlas.virtual_restore"(%s112, %activation_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_16 = "atlas.virtual_pack_fp8"(%activation_0_16) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s114, %weight_0_16_m0 = "atlas.virtual_restore"(%s113, %weight_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s115, %weight_handle_0_0_16 = "atlas.virtual_mxu_load_weight"(%s114, %weight_0_16_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s116, %acc_0_0_16 = "atlas.virtual_mxu_accumulate"(%s115, %packed_0_16, %weight_handle_0_0_16, %acc_0_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s117, %weight_1_16_m0 = "atlas.virtual_restore"(%s116, %weight_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s118, %weight_handle_0_1_16 = "atlas.virtual_mxu_load_weight"(%s117, %weight_1_16_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s119, %acc_0_1_16 = "atlas.virtual_mxu_accumulate"(%s118, %packed_0_16, %weight_handle_0_1_16, %acc_0_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s120, %activation_0_17 = "atlas.virtual_restore"(%s119, %activation_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_17 = "atlas.virtual_pack_fp8"(%activation_0_17) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s121, %weight_0_17_m0 = "atlas.virtual_restore"(%s120, %weight_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s122, %weight_handle_0_0_17 = "atlas.virtual_mxu_load_weight"(%s121, %weight_0_17_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s123, %acc_0_0_17 = "atlas.virtual_mxu_accumulate"(%s122, %packed_0_17, %weight_handle_0_0_17, %acc_0_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s124, %weight_1_17_m0 = "atlas.virtual_restore"(%s123, %weight_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s125, %weight_handle_0_1_17 = "atlas.virtual_mxu_load_weight"(%s124, %weight_1_17_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s126, %acc_0_1_17 = "atlas.virtual_mxu_accumulate"(%s125, %packed_0_17, %weight_handle_0_1_17, %acc_0_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s127, %activation_0_18 = "atlas.virtual_restore"(%s126, %activation_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_18 = "atlas.virtual_pack_fp8"(%activation_0_18) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s128, %weight_0_18_m0 = "atlas.virtual_restore"(%s127, %weight_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s129, %weight_handle_0_0_18 = "atlas.virtual_mxu_load_weight"(%s128, %weight_0_18_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s130, %acc_0_0_18 = "atlas.virtual_mxu_accumulate"(%s129, %packed_0_18, %weight_handle_0_0_18, %acc_0_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s131, %weight_1_18_m0 = "atlas.virtual_restore"(%s130, %weight_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s132, %weight_handle_0_1_18 = "atlas.virtual_mxu_load_weight"(%s131, %weight_1_18_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s133, %acc_0_1_18 = "atlas.virtual_mxu_accumulate"(%s132, %packed_0_18, %weight_handle_0_1_18, %acc_0_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s134, %activation_0_19 = "atlas.virtual_restore"(%s133, %activation_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_19 = "atlas.virtual_pack_fp8"(%activation_0_19) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s135, %weight_0_19_m0 = "atlas.virtual_restore"(%s134, %weight_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s136, %weight_handle_0_0_19 = "atlas.virtual_mxu_load_weight"(%s135, %weight_0_19_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s137, %acc_0_0_19 = "atlas.virtual_mxu_accumulate"(%s136, %packed_0_19, %weight_handle_0_0_19, %acc_0_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s138, %weight_1_19_m0 = "atlas.virtual_restore"(%s137, %weight_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s139, %weight_handle_0_1_19 = "atlas.virtual_mxu_load_weight"(%s138, %weight_1_19_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s140, %acc_0_1_19 = "atlas.virtual_mxu_accumulate"(%s139, %packed_0_19, %weight_handle_0_1_19, %acc_0_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s141, %activation_0_20 = "atlas.virtual_restore"(%s140, %activation_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_20 = "atlas.virtual_pack_fp8"(%activation_0_20) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s142, %weight_0_20_m0 = "atlas.virtual_restore"(%s141, %weight_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s143, %weight_handle_0_0_20 = "atlas.virtual_mxu_load_weight"(%s142, %weight_0_20_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s144, %acc_0_0_20 = "atlas.virtual_mxu_accumulate"(%s143, %packed_0_20, %weight_handle_0_0_20, %acc_0_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s145, %weight_1_20_m0 = "atlas.virtual_restore"(%s144, %weight_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s146, %weight_handle_0_1_20 = "atlas.virtual_mxu_load_weight"(%s145, %weight_1_20_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s147, %acc_0_1_20 = "atlas.virtual_mxu_accumulate"(%s146, %packed_0_20, %weight_handle_0_1_20, %acc_0_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s148, %activation_0_21 = "atlas.virtual_restore"(%s147, %activation_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_21 = "atlas.virtual_pack_fp8"(%activation_0_21) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s149, %weight_0_21_m0 = "atlas.virtual_restore"(%s148, %weight_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s150, %weight_handle_0_0_21 = "atlas.virtual_mxu_load_weight"(%s149, %weight_0_21_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s151, %acc_0_0_21 = "atlas.virtual_mxu_accumulate"(%s150, %packed_0_21, %weight_handle_0_0_21, %acc_0_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s152, %weight_1_21_m0 = "atlas.virtual_restore"(%s151, %weight_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s153, %weight_handle_0_1_21 = "atlas.virtual_mxu_load_weight"(%s152, %weight_1_21_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s154, %acc_0_1_21 = "atlas.virtual_mxu_accumulate"(%s153, %packed_0_21, %weight_handle_0_1_21, %acc_0_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s155, %activation_0_22 = "atlas.virtual_restore"(%s154, %activation_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_22 = "atlas.virtual_pack_fp8"(%activation_0_22) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s156, %weight_0_22_m0 = "atlas.virtual_restore"(%s155, %weight_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s157, %weight_handle_0_0_22 = "atlas.virtual_mxu_load_weight"(%s156, %weight_0_22_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s158, %acc_0_0_22 = "atlas.virtual_mxu_accumulate"(%s157, %packed_0_22, %weight_handle_0_0_22, %acc_0_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s159, %weight_1_22_m0 = "atlas.virtual_restore"(%s158, %weight_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s160, %weight_handle_0_1_22 = "atlas.virtual_mxu_load_weight"(%s159, %weight_1_22_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s161, %acc_0_1_22 = "atlas.virtual_mxu_accumulate"(%s160, %packed_0_22, %weight_handle_0_1_22, %acc_0_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %scale_0 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s162, %raw_result_0_0 = "atlas.virtual_mxu_readout_bf16"(%s161, %acc_0_0_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_0 = "atlas.virtual_vpu_binary"(%raw_result_0_0, %scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s163 = "atlas.virtual_save"(%s162, %gate_output_0_0_slot, %gate_output_0_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s164, %raw_result_0_1 = "atlas.virtual_mxu_readout_bf16"(%s163, %acc_0_1_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_1 = "atlas.virtual_vpu_binary"(%raw_result_0_1, %scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s165 = "atlas.virtual_save"(%s164, %gate_output_0_1_slot, %gate_output_0_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s166, %activation_0_0_group2 = "atlas.virtual_restore"(%s165, %activation_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_0_group2 = "atlas.virtual_pack_fp8"(%activation_0_0_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s167, %weight_2_0_m0 = "atlas.virtual_restore"(%s166, %weight_2_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s168, %weight_handle_0_2_0 = "atlas.virtual_mxu_load_weight"(%s167, %weight_2_0_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s169, %acc_0_2_0 = "atlas.virtual_mxu_reset"(%s168, %packed_0_0_group2, %weight_handle_0_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s170, %weight_3_0_m0 = "atlas.virtual_restore"(%s169, %weight_3_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s171, %weight_handle_0_3_0 = "atlas.virtual_mxu_load_weight"(%s170, %weight_3_0_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s172, %acc_0_3_0 = "atlas.virtual_mxu_reset"(%s171, %packed_0_0_group2, %weight_handle_0_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s173, %activation_0_1_group2 = "atlas.virtual_restore"(%s172, %activation_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_1_group2 = "atlas.virtual_pack_fp8"(%activation_0_1_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s174, %weight_2_1_m0 = "atlas.virtual_restore"(%s173, %weight_2_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s175, %weight_handle_0_2_1 = "atlas.virtual_mxu_load_weight"(%s174, %weight_2_1_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s176, %acc_0_2_1 = "atlas.virtual_mxu_accumulate"(%s175, %packed_0_1_group2, %weight_handle_0_2_1, %acc_0_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s177, %weight_3_1_m0 = "atlas.virtual_restore"(%s176, %weight_3_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s178, %weight_handle_0_3_1 = "atlas.virtual_mxu_load_weight"(%s177, %weight_3_1_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s179, %acc_0_3_1 = "atlas.virtual_mxu_accumulate"(%s178, %packed_0_1_group2, %weight_handle_0_3_1, %acc_0_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s180, %activation_0_2_group2 = "atlas.virtual_restore"(%s179, %activation_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_2_group2 = "atlas.virtual_pack_fp8"(%activation_0_2_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s181, %weight_2_2_m0 = "atlas.virtual_restore"(%s180, %weight_2_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s182, %weight_handle_0_2_2 = "atlas.virtual_mxu_load_weight"(%s181, %weight_2_2_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s183, %acc_0_2_2 = "atlas.virtual_mxu_accumulate"(%s182, %packed_0_2_group2, %weight_handle_0_2_2, %acc_0_2_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s184, %weight_3_2_m0 = "atlas.virtual_restore"(%s183, %weight_3_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s185, %weight_handle_0_3_2 = "atlas.virtual_mxu_load_weight"(%s184, %weight_3_2_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s186, %acc_0_3_2 = "atlas.virtual_mxu_accumulate"(%s185, %packed_0_2_group2, %weight_handle_0_3_2, %acc_0_3_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s187, %activation_0_3_group2 = "atlas.virtual_restore"(%s186, %activation_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_3_group2 = "atlas.virtual_pack_fp8"(%activation_0_3_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s188, %weight_2_3_m0 = "atlas.virtual_restore"(%s187, %weight_2_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s189, %weight_handle_0_2_3 = "atlas.virtual_mxu_load_weight"(%s188, %weight_2_3_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s190, %acc_0_2_3 = "atlas.virtual_mxu_accumulate"(%s189, %packed_0_3_group2, %weight_handle_0_2_3, %acc_0_2_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s191, %weight_3_3_m0 = "atlas.virtual_restore"(%s190, %weight_3_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s192, %weight_handle_0_3_3 = "atlas.virtual_mxu_load_weight"(%s191, %weight_3_3_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s193, %acc_0_3_3 = "atlas.virtual_mxu_accumulate"(%s192, %packed_0_3_group2, %weight_handle_0_3_3, %acc_0_3_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s194, %activation_0_4_group2 = "atlas.virtual_restore"(%s193, %activation_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_4_group2 = "atlas.virtual_pack_fp8"(%activation_0_4_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s195, %weight_2_4_m0 = "atlas.virtual_restore"(%s194, %weight_2_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s196, %weight_handle_0_2_4 = "atlas.virtual_mxu_load_weight"(%s195, %weight_2_4_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s197, %acc_0_2_4 = "atlas.virtual_mxu_accumulate"(%s196, %packed_0_4_group2, %weight_handle_0_2_4, %acc_0_2_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s198, %weight_3_4_m0 = "atlas.virtual_restore"(%s197, %weight_3_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s199, %weight_handle_0_3_4 = "atlas.virtual_mxu_load_weight"(%s198, %weight_3_4_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s200, %acc_0_3_4 = "atlas.virtual_mxu_accumulate"(%s199, %packed_0_4_group2, %weight_handle_0_3_4, %acc_0_3_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s201, %activation_0_5_group2 = "atlas.virtual_restore"(%s200, %activation_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_5_group2 = "atlas.virtual_pack_fp8"(%activation_0_5_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s202, %weight_2_5_m0 = "atlas.virtual_restore"(%s201, %weight_2_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s203, %weight_handle_0_2_5 = "atlas.virtual_mxu_load_weight"(%s202, %weight_2_5_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s204, %acc_0_2_5 = "atlas.virtual_mxu_accumulate"(%s203, %packed_0_5_group2, %weight_handle_0_2_5, %acc_0_2_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s205, %weight_3_5_m0 = "atlas.virtual_restore"(%s204, %weight_3_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s206, %weight_handle_0_3_5 = "atlas.virtual_mxu_load_weight"(%s205, %weight_3_5_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s207, %acc_0_3_5 = "atlas.virtual_mxu_accumulate"(%s206, %packed_0_5_group2, %weight_handle_0_3_5, %acc_0_3_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s208, %activation_0_6_group2 = "atlas.virtual_restore"(%s207, %activation_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_6_group2 = "atlas.virtual_pack_fp8"(%activation_0_6_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s209, %weight_2_6_m0 = "atlas.virtual_restore"(%s208, %weight_2_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s210, %weight_handle_0_2_6 = "atlas.virtual_mxu_load_weight"(%s209, %weight_2_6_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s211, %acc_0_2_6 = "atlas.virtual_mxu_accumulate"(%s210, %packed_0_6_group2, %weight_handle_0_2_6, %acc_0_2_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s212, %weight_3_6_m0 = "atlas.virtual_restore"(%s211, %weight_3_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s213, %weight_handle_0_3_6 = "atlas.virtual_mxu_load_weight"(%s212, %weight_3_6_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s214, %acc_0_3_6 = "atlas.virtual_mxu_accumulate"(%s213, %packed_0_6_group2, %weight_handle_0_3_6, %acc_0_3_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s215, %activation_0_7_group2 = "atlas.virtual_restore"(%s214, %activation_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_7_group2 = "atlas.virtual_pack_fp8"(%activation_0_7_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s216, %weight_2_7_m0 = "atlas.virtual_restore"(%s215, %weight_2_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s217, %weight_handle_0_2_7 = "atlas.virtual_mxu_load_weight"(%s216, %weight_2_7_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s218, %acc_0_2_7 = "atlas.virtual_mxu_accumulate"(%s217, %packed_0_7_group2, %weight_handle_0_2_7, %acc_0_2_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s219, %weight_3_7_m0 = "atlas.virtual_restore"(%s218, %weight_3_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s220, %weight_handle_0_3_7 = "atlas.virtual_mxu_load_weight"(%s219, %weight_3_7_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s221, %acc_0_3_7 = "atlas.virtual_mxu_accumulate"(%s220, %packed_0_7_group2, %weight_handle_0_3_7, %acc_0_3_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s222, %activation_0_8_group2 = "atlas.virtual_restore"(%s221, %activation_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_8_group2 = "atlas.virtual_pack_fp8"(%activation_0_8_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s223, %weight_2_8_m0 = "atlas.virtual_restore"(%s222, %weight_2_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s224, %weight_handle_0_2_8 = "atlas.virtual_mxu_load_weight"(%s223, %weight_2_8_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s225, %acc_0_2_8 = "atlas.virtual_mxu_accumulate"(%s224, %packed_0_8_group2, %weight_handle_0_2_8, %acc_0_2_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s226, %weight_3_8_m0 = "atlas.virtual_restore"(%s225, %weight_3_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s227, %weight_handle_0_3_8 = "atlas.virtual_mxu_load_weight"(%s226, %weight_3_8_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s228, %acc_0_3_8 = "atlas.virtual_mxu_accumulate"(%s227, %packed_0_8_group2, %weight_handle_0_3_8, %acc_0_3_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s229, %activation_0_9_group2 = "atlas.virtual_restore"(%s228, %activation_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_9_group2 = "atlas.virtual_pack_fp8"(%activation_0_9_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s230, %weight_2_9_m0 = "atlas.virtual_restore"(%s229, %weight_2_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s231, %weight_handle_0_2_9 = "atlas.virtual_mxu_load_weight"(%s230, %weight_2_9_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s232, %acc_0_2_9 = "atlas.virtual_mxu_accumulate"(%s231, %packed_0_9_group2, %weight_handle_0_2_9, %acc_0_2_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s233, %weight_3_9_m0 = "atlas.virtual_restore"(%s232, %weight_3_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s234, %weight_handle_0_3_9 = "atlas.virtual_mxu_load_weight"(%s233, %weight_3_9_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s235, %acc_0_3_9 = "atlas.virtual_mxu_accumulate"(%s234, %packed_0_9_group2, %weight_handle_0_3_9, %acc_0_3_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s236, %activation_0_10_group2 = "atlas.virtual_restore"(%s235, %activation_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_10_group2 = "atlas.virtual_pack_fp8"(%activation_0_10_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s237, %weight_2_10_m0 = "atlas.virtual_restore"(%s236, %weight_2_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s238, %weight_handle_0_2_10 = "atlas.virtual_mxu_load_weight"(%s237, %weight_2_10_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s239, %acc_0_2_10 = "atlas.virtual_mxu_accumulate"(%s238, %packed_0_10_group2, %weight_handle_0_2_10, %acc_0_2_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s240, %weight_3_10_m0 = "atlas.virtual_restore"(%s239, %weight_3_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s241, %weight_handle_0_3_10 = "atlas.virtual_mxu_load_weight"(%s240, %weight_3_10_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s242, %acc_0_3_10 = "atlas.virtual_mxu_accumulate"(%s241, %packed_0_10_group2, %weight_handle_0_3_10, %acc_0_3_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s243, %activation_0_11_group2 = "atlas.virtual_restore"(%s242, %activation_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_11_group2 = "atlas.virtual_pack_fp8"(%activation_0_11_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s244, %weight_2_11_m0 = "atlas.virtual_restore"(%s243, %weight_2_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s245, %weight_handle_0_2_11 = "atlas.virtual_mxu_load_weight"(%s244, %weight_2_11_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s246, %acc_0_2_11 = "atlas.virtual_mxu_accumulate"(%s245, %packed_0_11_group2, %weight_handle_0_2_11, %acc_0_2_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s247, %weight_3_11_m0 = "atlas.virtual_restore"(%s246, %weight_3_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s248, %weight_handle_0_3_11 = "atlas.virtual_mxu_load_weight"(%s247, %weight_3_11_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s249, %acc_0_3_11 = "atlas.virtual_mxu_accumulate"(%s248, %packed_0_11_group2, %weight_handle_0_3_11, %acc_0_3_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s250, %activation_0_12_group2 = "atlas.virtual_restore"(%s249, %activation_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_12_group2 = "atlas.virtual_pack_fp8"(%activation_0_12_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s251, %weight_2_12_m0 = "atlas.virtual_restore"(%s250, %weight_2_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s252, %weight_handle_0_2_12 = "atlas.virtual_mxu_load_weight"(%s251, %weight_2_12_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s253, %acc_0_2_12 = "atlas.virtual_mxu_accumulate"(%s252, %packed_0_12_group2, %weight_handle_0_2_12, %acc_0_2_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s254, %weight_3_12_m0 = "atlas.virtual_restore"(%s253, %weight_3_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s255, %weight_handle_0_3_12 = "atlas.virtual_mxu_load_weight"(%s254, %weight_3_12_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s256, %acc_0_3_12 = "atlas.virtual_mxu_accumulate"(%s255, %packed_0_12_group2, %weight_handle_0_3_12, %acc_0_3_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s257, %activation_0_13_group2 = "atlas.virtual_restore"(%s256, %activation_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_13_group2 = "atlas.virtual_pack_fp8"(%activation_0_13_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s258, %weight_2_13_m0 = "atlas.virtual_restore"(%s257, %weight_2_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s259, %weight_handle_0_2_13 = "atlas.virtual_mxu_load_weight"(%s258, %weight_2_13_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s260, %acc_0_2_13 = "atlas.virtual_mxu_accumulate"(%s259, %packed_0_13_group2, %weight_handle_0_2_13, %acc_0_2_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s261, %weight_3_13_m0 = "atlas.virtual_restore"(%s260, %weight_3_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s262, %weight_handle_0_3_13 = "atlas.virtual_mxu_load_weight"(%s261, %weight_3_13_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s263, %acc_0_3_13 = "atlas.virtual_mxu_accumulate"(%s262, %packed_0_13_group2, %weight_handle_0_3_13, %acc_0_3_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s264, %activation_0_14_group2 = "atlas.virtual_restore"(%s263, %activation_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_14_group2 = "atlas.virtual_pack_fp8"(%activation_0_14_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s265, %weight_2_14_m0 = "atlas.virtual_restore"(%s264, %weight_2_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s266, %weight_handle_0_2_14 = "atlas.virtual_mxu_load_weight"(%s265, %weight_2_14_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s267, %acc_0_2_14 = "atlas.virtual_mxu_accumulate"(%s266, %packed_0_14_group2, %weight_handle_0_2_14, %acc_0_2_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s268, %weight_3_14_m0 = "atlas.virtual_restore"(%s267, %weight_3_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s269, %weight_handle_0_3_14 = "atlas.virtual_mxu_load_weight"(%s268, %weight_3_14_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s270, %acc_0_3_14 = "atlas.virtual_mxu_accumulate"(%s269, %packed_0_14_group2, %weight_handle_0_3_14, %acc_0_3_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s271, %activation_0_15_group2 = "atlas.virtual_restore"(%s270, %activation_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_15_group2 = "atlas.virtual_pack_fp8"(%activation_0_15_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s272, %weight_2_15_m0 = "atlas.virtual_restore"(%s271, %weight_2_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s273, %weight_handle_0_2_15 = "atlas.virtual_mxu_load_weight"(%s272, %weight_2_15_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s274, %acc_0_2_15 = "atlas.virtual_mxu_accumulate"(%s273, %packed_0_15_group2, %weight_handle_0_2_15, %acc_0_2_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s275, %weight_3_15_m0 = "atlas.virtual_restore"(%s274, %weight_3_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s276, %weight_handle_0_3_15 = "atlas.virtual_mxu_load_weight"(%s275, %weight_3_15_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s277, %acc_0_3_15 = "atlas.virtual_mxu_accumulate"(%s276, %packed_0_15_group2, %weight_handle_0_3_15, %acc_0_3_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s278, %activation_0_16_group2 = "atlas.virtual_restore"(%s277, %activation_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_16_group2 = "atlas.virtual_pack_fp8"(%activation_0_16_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s279, %weight_2_16_m0 = "atlas.virtual_restore"(%s278, %weight_2_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s280, %weight_handle_0_2_16 = "atlas.virtual_mxu_load_weight"(%s279, %weight_2_16_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s281, %acc_0_2_16 = "atlas.virtual_mxu_accumulate"(%s280, %packed_0_16_group2, %weight_handle_0_2_16, %acc_0_2_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s282, %weight_3_16_m0 = "atlas.virtual_restore"(%s281, %weight_3_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s283, %weight_handle_0_3_16 = "atlas.virtual_mxu_load_weight"(%s282, %weight_3_16_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s284, %acc_0_3_16 = "atlas.virtual_mxu_accumulate"(%s283, %packed_0_16_group2, %weight_handle_0_3_16, %acc_0_3_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s285, %activation_0_17_group2 = "atlas.virtual_restore"(%s284, %activation_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_17_group2 = "atlas.virtual_pack_fp8"(%activation_0_17_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s286, %weight_2_17_m0 = "atlas.virtual_restore"(%s285, %weight_2_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s287, %weight_handle_0_2_17 = "atlas.virtual_mxu_load_weight"(%s286, %weight_2_17_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s288, %acc_0_2_17 = "atlas.virtual_mxu_accumulate"(%s287, %packed_0_17_group2, %weight_handle_0_2_17, %acc_0_2_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s289, %weight_3_17_m0 = "atlas.virtual_restore"(%s288, %weight_3_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s290, %weight_handle_0_3_17 = "atlas.virtual_mxu_load_weight"(%s289, %weight_3_17_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s291, %acc_0_3_17 = "atlas.virtual_mxu_accumulate"(%s290, %packed_0_17_group2, %weight_handle_0_3_17, %acc_0_3_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s292, %activation_0_18_group2 = "atlas.virtual_restore"(%s291, %activation_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_18_group2 = "atlas.virtual_pack_fp8"(%activation_0_18_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s293, %weight_2_18_m0 = "atlas.virtual_restore"(%s292, %weight_2_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s294, %weight_handle_0_2_18 = "atlas.virtual_mxu_load_weight"(%s293, %weight_2_18_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s295, %acc_0_2_18 = "atlas.virtual_mxu_accumulate"(%s294, %packed_0_18_group2, %weight_handle_0_2_18, %acc_0_2_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s296, %weight_3_18_m0 = "atlas.virtual_restore"(%s295, %weight_3_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s297, %weight_handle_0_3_18 = "atlas.virtual_mxu_load_weight"(%s296, %weight_3_18_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s298, %acc_0_3_18 = "atlas.virtual_mxu_accumulate"(%s297, %packed_0_18_group2, %weight_handle_0_3_18, %acc_0_3_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s299, %activation_0_19_group2 = "atlas.virtual_restore"(%s298, %activation_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_19_group2 = "atlas.virtual_pack_fp8"(%activation_0_19_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s300, %weight_2_19_m0 = "atlas.virtual_restore"(%s299, %weight_2_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s301, %weight_handle_0_2_19 = "atlas.virtual_mxu_load_weight"(%s300, %weight_2_19_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s302, %acc_0_2_19 = "atlas.virtual_mxu_accumulate"(%s301, %packed_0_19_group2, %weight_handle_0_2_19, %acc_0_2_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s303, %weight_3_19_m0 = "atlas.virtual_restore"(%s302, %weight_3_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s304, %weight_handle_0_3_19 = "atlas.virtual_mxu_load_weight"(%s303, %weight_3_19_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s305, %acc_0_3_19 = "atlas.virtual_mxu_accumulate"(%s304, %packed_0_19_group2, %weight_handle_0_3_19, %acc_0_3_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s306, %activation_0_20_group2 = "atlas.virtual_restore"(%s305, %activation_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_20_group2 = "atlas.virtual_pack_fp8"(%activation_0_20_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s307, %weight_2_20_m0 = "atlas.virtual_restore"(%s306, %weight_2_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s308, %weight_handle_0_2_20 = "atlas.virtual_mxu_load_weight"(%s307, %weight_2_20_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s309, %acc_0_2_20 = "atlas.virtual_mxu_accumulate"(%s308, %packed_0_20_group2, %weight_handle_0_2_20, %acc_0_2_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s310, %weight_3_20_m0 = "atlas.virtual_restore"(%s309, %weight_3_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s311, %weight_handle_0_3_20 = "atlas.virtual_mxu_load_weight"(%s310, %weight_3_20_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s312, %acc_0_3_20 = "atlas.virtual_mxu_accumulate"(%s311, %packed_0_20_group2, %weight_handle_0_3_20, %acc_0_3_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s313, %activation_0_21_group2 = "atlas.virtual_restore"(%s312, %activation_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_21_group2 = "atlas.virtual_pack_fp8"(%activation_0_21_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s314, %weight_2_21_m0 = "atlas.virtual_restore"(%s313, %weight_2_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s315, %weight_handle_0_2_21 = "atlas.virtual_mxu_load_weight"(%s314, %weight_2_21_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s316, %acc_0_2_21 = "atlas.virtual_mxu_accumulate"(%s315, %packed_0_21_group2, %weight_handle_0_2_21, %acc_0_2_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s317, %weight_3_21_m0 = "atlas.virtual_restore"(%s316, %weight_3_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s318, %weight_handle_0_3_21 = "atlas.virtual_mxu_load_weight"(%s317, %weight_3_21_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s319, %acc_0_3_21 = "atlas.virtual_mxu_accumulate"(%s318, %packed_0_21_group2, %weight_handle_0_3_21, %acc_0_3_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s320, %activation_0_22_group2 = "atlas.virtual_restore"(%s319, %activation_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_22_group2 = "atlas.virtual_pack_fp8"(%activation_0_22_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s321, %weight_2_22_m0 = "atlas.virtual_restore"(%s320, %weight_2_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s322, %weight_handle_0_2_22 = "atlas.virtual_mxu_load_weight"(%s321, %weight_2_22_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s323, %acc_0_2_22 = "atlas.virtual_mxu_accumulate"(%s322, %packed_0_22_group2, %weight_handle_0_2_22, %acc_0_2_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s324, %weight_3_22_m0 = "atlas.virtual_restore"(%s323, %weight_3_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s325, %weight_handle_0_3_22 = "atlas.virtual_mxu_load_weight"(%s324, %weight_3_22_m0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s326, %acc_0_3_22 = "atlas.virtual_mxu_accumulate"(%s325, %packed_0_22_group2, %weight_handle_0_3_22, %acc_0_3_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %scale_0_group2 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s327, %raw_result_0_2 = "atlas.virtual_mxu_readout_bf16"(%s326, %acc_0_2_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_2 = "atlas.virtual_vpu_binary"(%raw_result_0_2, %scale_0_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s328 = "atlas.virtual_save"(%s327, %gate_output_0_2_slot, %gate_output_0_2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s329, %raw_result_0_3 = "atlas.virtual_mxu_readout_bf16"(%s328, %acc_0_3_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_3 = "atlas.virtual_vpu_binary"(%raw_result_0_3, %scale_0_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s330 = "atlas.virtual_save"(%s329, %gate_output_0_3_slot, %gate_output_0_3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s331, %activation_1_0 = "atlas.virtual_restore"(%s330, %activation_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_0 = "atlas.virtual_pack_fp8"(%activation_1_0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s332, %weight_0_0_m1 = "atlas.virtual_restore"(%s331, %weight_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s333, %weight_handle_1_0_0 = "atlas.virtual_mxu_load_weight"(%s332, %weight_0_0_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s334, %acc_1_0_0 = "atlas.virtual_mxu_reset"(%s333, %packed_1_0, %weight_handle_1_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s335, %weight_1_0_m1 = "atlas.virtual_restore"(%s334, %weight_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s336, %weight_handle_1_1_0 = "atlas.virtual_mxu_load_weight"(%s335, %weight_1_0_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s337, %acc_1_1_0 = "atlas.virtual_mxu_reset"(%s336, %packed_1_0, %weight_handle_1_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s338, %activation_1_1 = "atlas.virtual_restore"(%s337, %activation_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_1 = "atlas.virtual_pack_fp8"(%activation_1_1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s339, %weight_0_1_m1 = "atlas.virtual_restore"(%s338, %weight_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s340, %weight_handle_1_0_1 = "atlas.virtual_mxu_load_weight"(%s339, %weight_0_1_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s341, %acc_1_0_1 = "atlas.virtual_mxu_accumulate"(%s340, %packed_1_1, %weight_handle_1_0_1, %acc_1_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s342, %weight_1_1_m1 = "atlas.virtual_restore"(%s341, %weight_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s343, %weight_handle_1_1_1 = "atlas.virtual_mxu_load_weight"(%s342, %weight_1_1_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s344, %acc_1_1_1 = "atlas.virtual_mxu_accumulate"(%s343, %packed_1_1, %weight_handle_1_1_1, %acc_1_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s345, %activation_1_2 = "atlas.virtual_restore"(%s344, %activation_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_2 = "atlas.virtual_pack_fp8"(%activation_1_2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s346, %weight_0_2_m1 = "atlas.virtual_restore"(%s345, %weight_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s347, %weight_handle_1_0_2 = "atlas.virtual_mxu_load_weight"(%s346, %weight_0_2_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s348, %acc_1_0_2 = "atlas.virtual_mxu_accumulate"(%s347, %packed_1_2, %weight_handle_1_0_2, %acc_1_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s349, %weight_1_2_m1 = "atlas.virtual_restore"(%s348, %weight_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s350, %weight_handle_1_1_2 = "atlas.virtual_mxu_load_weight"(%s349, %weight_1_2_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s351, %acc_1_1_2 = "atlas.virtual_mxu_accumulate"(%s350, %packed_1_2, %weight_handle_1_1_2, %acc_1_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s352, %activation_1_3 = "atlas.virtual_restore"(%s351, %activation_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_3 = "atlas.virtual_pack_fp8"(%activation_1_3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s353, %weight_0_3_m1 = "atlas.virtual_restore"(%s352, %weight_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s354, %weight_handle_1_0_3 = "atlas.virtual_mxu_load_weight"(%s353, %weight_0_3_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s355, %acc_1_0_3 = "atlas.virtual_mxu_accumulate"(%s354, %packed_1_3, %weight_handle_1_0_3, %acc_1_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s356, %weight_1_3_m1 = "atlas.virtual_restore"(%s355, %weight_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s357, %weight_handle_1_1_3 = "atlas.virtual_mxu_load_weight"(%s356, %weight_1_3_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s358, %acc_1_1_3 = "atlas.virtual_mxu_accumulate"(%s357, %packed_1_3, %weight_handle_1_1_3, %acc_1_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s359, %activation_1_4 = "atlas.virtual_restore"(%s358, %activation_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_4 = "atlas.virtual_pack_fp8"(%activation_1_4) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s360, %weight_0_4_m1 = "atlas.virtual_restore"(%s359, %weight_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s361, %weight_handle_1_0_4 = "atlas.virtual_mxu_load_weight"(%s360, %weight_0_4_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s362, %acc_1_0_4 = "atlas.virtual_mxu_accumulate"(%s361, %packed_1_4, %weight_handle_1_0_4, %acc_1_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s363, %weight_1_4_m1 = "atlas.virtual_restore"(%s362, %weight_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s364, %weight_handle_1_1_4 = "atlas.virtual_mxu_load_weight"(%s363, %weight_1_4_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s365, %acc_1_1_4 = "atlas.virtual_mxu_accumulate"(%s364, %packed_1_4, %weight_handle_1_1_4, %acc_1_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s366, %activation_1_5 = "atlas.virtual_restore"(%s365, %activation_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_5 = "atlas.virtual_pack_fp8"(%activation_1_5) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s367, %weight_0_5_m1 = "atlas.virtual_restore"(%s366, %weight_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s368, %weight_handle_1_0_5 = "atlas.virtual_mxu_load_weight"(%s367, %weight_0_5_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s369, %acc_1_0_5 = "atlas.virtual_mxu_accumulate"(%s368, %packed_1_5, %weight_handle_1_0_5, %acc_1_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s370, %weight_1_5_m1 = "atlas.virtual_restore"(%s369, %weight_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s371, %weight_handle_1_1_5 = "atlas.virtual_mxu_load_weight"(%s370, %weight_1_5_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s372, %acc_1_1_5 = "atlas.virtual_mxu_accumulate"(%s371, %packed_1_5, %weight_handle_1_1_5, %acc_1_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s373, %activation_1_6 = "atlas.virtual_restore"(%s372, %activation_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_6 = "atlas.virtual_pack_fp8"(%activation_1_6) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s374, %weight_0_6_m1 = "atlas.virtual_restore"(%s373, %weight_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s375, %weight_handle_1_0_6 = "atlas.virtual_mxu_load_weight"(%s374, %weight_0_6_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s376, %acc_1_0_6 = "atlas.virtual_mxu_accumulate"(%s375, %packed_1_6, %weight_handle_1_0_6, %acc_1_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s377, %weight_1_6_m1 = "atlas.virtual_restore"(%s376, %weight_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s378, %weight_handle_1_1_6 = "atlas.virtual_mxu_load_weight"(%s377, %weight_1_6_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s379, %acc_1_1_6 = "atlas.virtual_mxu_accumulate"(%s378, %packed_1_6, %weight_handle_1_1_6, %acc_1_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s380, %activation_1_7 = "atlas.virtual_restore"(%s379, %activation_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_7 = "atlas.virtual_pack_fp8"(%activation_1_7) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s381, %weight_0_7_m1 = "atlas.virtual_restore"(%s380, %weight_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s382, %weight_handle_1_0_7 = "atlas.virtual_mxu_load_weight"(%s381, %weight_0_7_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s383, %acc_1_0_7 = "atlas.virtual_mxu_accumulate"(%s382, %packed_1_7, %weight_handle_1_0_7, %acc_1_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s384, %weight_1_7_m1 = "atlas.virtual_restore"(%s383, %weight_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s385, %weight_handle_1_1_7 = "atlas.virtual_mxu_load_weight"(%s384, %weight_1_7_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s386, %acc_1_1_7 = "atlas.virtual_mxu_accumulate"(%s385, %packed_1_7, %weight_handle_1_1_7, %acc_1_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s387, %activation_1_8 = "atlas.virtual_restore"(%s386, %activation_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_8 = "atlas.virtual_pack_fp8"(%activation_1_8) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s388, %weight_0_8_m1 = "atlas.virtual_restore"(%s387, %weight_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s389, %weight_handle_1_0_8 = "atlas.virtual_mxu_load_weight"(%s388, %weight_0_8_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s390, %acc_1_0_8 = "atlas.virtual_mxu_accumulate"(%s389, %packed_1_8, %weight_handle_1_0_8, %acc_1_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s391, %weight_1_8_m1 = "atlas.virtual_restore"(%s390, %weight_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s392, %weight_handle_1_1_8 = "atlas.virtual_mxu_load_weight"(%s391, %weight_1_8_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s393, %acc_1_1_8 = "atlas.virtual_mxu_accumulate"(%s392, %packed_1_8, %weight_handle_1_1_8, %acc_1_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s394, %activation_1_9 = "atlas.virtual_restore"(%s393, %activation_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_9 = "atlas.virtual_pack_fp8"(%activation_1_9) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s395, %weight_0_9_m1 = "atlas.virtual_restore"(%s394, %weight_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s396, %weight_handle_1_0_9 = "atlas.virtual_mxu_load_weight"(%s395, %weight_0_9_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s397, %acc_1_0_9 = "atlas.virtual_mxu_accumulate"(%s396, %packed_1_9, %weight_handle_1_0_9, %acc_1_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s398, %weight_1_9_m1 = "atlas.virtual_restore"(%s397, %weight_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s399, %weight_handle_1_1_9 = "atlas.virtual_mxu_load_weight"(%s398, %weight_1_9_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s400, %acc_1_1_9 = "atlas.virtual_mxu_accumulate"(%s399, %packed_1_9, %weight_handle_1_1_9, %acc_1_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s401, %activation_1_10 = "atlas.virtual_restore"(%s400, %activation_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_10 = "atlas.virtual_pack_fp8"(%activation_1_10) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s402, %weight_0_10_m1 = "atlas.virtual_restore"(%s401, %weight_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s403, %weight_handle_1_0_10 = "atlas.virtual_mxu_load_weight"(%s402, %weight_0_10_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s404, %acc_1_0_10 = "atlas.virtual_mxu_accumulate"(%s403, %packed_1_10, %weight_handle_1_0_10, %acc_1_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s405, %weight_1_10_m1 = "atlas.virtual_restore"(%s404, %weight_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s406, %weight_handle_1_1_10 = "atlas.virtual_mxu_load_weight"(%s405, %weight_1_10_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s407, %acc_1_1_10 = "atlas.virtual_mxu_accumulate"(%s406, %packed_1_10, %weight_handle_1_1_10, %acc_1_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s408, %activation_1_11 = "atlas.virtual_restore"(%s407, %activation_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_11 = "atlas.virtual_pack_fp8"(%activation_1_11) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s409, %weight_0_11_m1 = "atlas.virtual_restore"(%s408, %weight_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s410, %weight_handle_1_0_11 = "atlas.virtual_mxu_load_weight"(%s409, %weight_0_11_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s411, %acc_1_0_11 = "atlas.virtual_mxu_accumulate"(%s410, %packed_1_11, %weight_handle_1_0_11, %acc_1_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s412, %weight_1_11_m1 = "atlas.virtual_restore"(%s411, %weight_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s413, %weight_handle_1_1_11 = "atlas.virtual_mxu_load_weight"(%s412, %weight_1_11_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s414, %acc_1_1_11 = "atlas.virtual_mxu_accumulate"(%s413, %packed_1_11, %weight_handle_1_1_11, %acc_1_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s415, %activation_1_12 = "atlas.virtual_restore"(%s414, %activation_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_12 = "atlas.virtual_pack_fp8"(%activation_1_12) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s416, %weight_0_12_m1 = "atlas.virtual_restore"(%s415, %weight_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s417, %weight_handle_1_0_12 = "atlas.virtual_mxu_load_weight"(%s416, %weight_0_12_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s418, %acc_1_0_12 = "atlas.virtual_mxu_accumulate"(%s417, %packed_1_12, %weight_handle_1_0_12, %acc_1_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s419, %weight_1_12_m1 = "atlas.virtual_restore"(%s418, %weight_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s420, %weight_handle_1_1_12 = "atlas.virtual_mxu_load_weight"(%s419, %weight_1_12_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s421, %acc_1_1_12 = "atlas.virtual_mxu_accumulate"(%s420, %packed_1_12, %weight_handle_1_1_12, %acc_1_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s422, %activation_1_13 = "atlas.virtual_restore"(%s421, %activation_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_13 = "atlas.virtual_pack_fp8"(%activation_1_13) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s423, %weight_0_13_m1 = "atlas.virtual_restore"(%s422, %weight_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s424, %weight_handle_1_0_13 = "atlas.virtual_mxu_load_weight"(%s423, %weight_0_13_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s425, %acc_1_0_13 = "atlas.virtual_mxu_accumulate"(%s424, %packed_1_13, %weight_handle_1_0_13, %acc_1_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s426, %weight_1_13_m1 = "atlas.virtual_restore"(%s425, %weight_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s427, %weight_handle_1_1_13 = "atlas.virtual_mxu_load_weight"(%s426, %weight_1_13_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s428, %acc_1_1_13 = "atlas.virtual_mxu_accumulate"(%s427, %packed_1_13, %weight_handle_1_1_13, %acc_1_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s429, %activation_1_14 = "atlas.virtual_restore"(%s428, %activation_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_14 = "atlas.virtual_pack_fp8"(%activation_1_14) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s430, %weight_0_14_m1 = "atlas.virtual_restore"(%s429, %weight_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s431, %weight_handle_1_0_14 = "atlas.virtual_mxu_load_weight"(%s430, %weight_0_14_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s432, %acc_1_0_14 = "atlas.virtual_mxu_accumulate"(%s431, %packed_1_14, %weight_handle_1_0_14, %acc_1_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s433, %weight_1_14_m1 = "atlas.virtual_restore"(%s432, %weight_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s434, %weight_handle_1_1_14 = "atlas.virtual_mxu_load_weight"(%s433, %weight_1_14_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s435, %acc_1_1_14 = "atlas.virtual_mxu_accumulate"(%s434, %packed_1_14, %weight_handle_1_1_14, %acc_1_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s436, %activation_1_15 = "atlas.virtual_restore"(%s435, %activation_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_15 = "atlas.virtual_pack_fp8"(%activation_1_15) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s437, %weight_0_15_m1 = "atlas.virtual_restore"(%s436, %weight_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s438, %weight_handle_1_0_15 = "atlas.virtual_mxu_load_weight"(%s437, %weight_0_15_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s439, %acc_1_0_15 = "atlas.virtual_mxu_accumulate"(%s438, %packed_1_15, %weight_handle_1_0_15, %acc_1_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s440, %weight_1_15_m1 = "atlas.virtual_restore"(%s439, %weight_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s441, %weight_handle_1_1_15 = "atlas.virtual_mxu_load_weight"(%s440, %weight_1_15_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s442, %acc_1_1_15 = "atlas.virtual_mxu_accumulate"(%s441, %packed_1_15, %weight_handle_1_1_15, %acc_1_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s443, %activation_1_16 = "atlas.virtual_restore"(%s442, %activation_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_16 = "atlas.virtual_pack_fp8"(%activation_1_16) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s444, %weight_0_16_m1 = "atlas.virtual_restore"(%s443, %weight_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s445, %weight_handle_1_0_16 = "atlas.virtual_mxu_load_weight"(%s444, %weight_0_16_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s446, %acc_1_0_16 = "atlas.virtual_mxu_accumulate"(%s445, %packed_1_16, %weight_handle_1_0_16, %acc_1_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s447, %weight_1_16_m1 = "atlas.virtual_restore"(%s446, %weight_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s448, %weight_handle_1_1_16 = "atlas.virtual_mxu_load_weight"(%s447, %weight_1_16_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s449, %acc_1_1_16 = "atlas.virtual_mxu_accumulate"(%s448, %packed_1_16, %weight_handle_1_1_16, %acc_1_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s450, %activation_1_17 = "atlas.virtual_restore"(%s449, %activation_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_17 = "atlas.virtual_pack_fp8"(%activation_1_17) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s451, %weight_0_17_m1 = "atlas.virtual_restore"(%s450, %weight_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s452, %weight_handle_1_0_17 = "atlas.virtual_mxu_load_weight"(%s451, %weight_0_17_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s453, %acc_1_0_17 = "atlas.virtual_mxu_accumulate"(%s452, %packed_1_17, %weight_handle_1_0_17, %acc_1_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s454, %weight_1_17_m1 = "atlas.virtual_restore"(%s453, %weight_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s455, %weight_handle_1_1_17 = "atlas.virtual_mxu_load_weight"(%s454, %weight_1_17_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s456, %acc_1_1_17 = "atlas.virtual_mxu_accumulate"(%s455, %packed_1_17, %weight_handle_1_1_17, %acc_1_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s457, %activation_1_18 = "atlas.virtual_restore"(%s456, %activation_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_18 = "atlas.virtual_pack_fp8"(%activation_1_18) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s458, %weight_0_18_m1 = "atlas.virtual_restore"(%s457, %weight_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s459, %weight_handle_1_0_18 = "atlas.virtual_mxu_load_weight"(%s458, %weight_0_18_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s460, %acc_1_0_18 = "atlas.virtual_mxu_accumulate"(%s459, %packed_1_18, %weight_handle_1_0_18, %acc_1_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s461, %weight_1_18_m1 = "atlas.virtual_restore"(%s460, %weight_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s462, %weight_handle_1_1_18 = "atlas.virtual_mxu_load_weight"(%s461, %weight_1_18_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s463, %acc_1_1_18 = "atlas.virtual_mxu_accumulate"(%s462, %packed_1_18, %weight_handle_1_1_18, %acc_1_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s464, %activation_1_19 = "atlas.virtual_restore"(%s463, %activation_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_19 = "atlas.virtual_pack_fp8"(%activation_1_19) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s465, %weight_0_19_m1 = "atlas.virtual_restore"(%s464, %weight_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s466, %weight_handle_1_0_19 = "atlas.virtual_mxu_load_weight"(%s465, %weight_0_19_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s467, %acc_1_0_19 = "atlas.virtual_mxu_accumulate"(%s466, %packed_1_19, %weight_handle_1_0_19, %acc_1_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s468, %weight_1_19_m1 = "atlas.virtual_restore"(%s467, %weight_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s469, %weight_handle_1_1_19 = "atlas.virtual_mxu_load_weight"(%s468, %weight_1_19_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s470, %acc_1_1_19 = "atlas.virtual_mxu_accumulate"(%s469, %packed_1_19, %weight_handle_1_1_19, %acc_1_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s471, %activation_1_20 = "atlas.virtual_restore"(%s470, %activation_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_20 = "atlas.virtual_pack_fp8"(%activation_1_20) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s472, %weight_0_20_m1 = "atlas.virtual_restore"(%s471, %weight_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s473, %weight_handle_1_0_20 = "atlas.virtual_mxu_load_weight"(%s472, %weight_0_20_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s474, %acc_1_0_20 = "atlas.virtual_mxu_accumulate"(%s473, %packed_1_20, %weight_handle_1_0_20, %acc_1_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s475, %weight_1_20_m1 = "atlas.virtual_restore"(%s474, %weight_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s476, %weight_handle_1_1_20 = "atlas.virtual_mxu_load_weight"(%s475, %weight_1_20_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s477, %acc_1_1_20 = "atlas.virtual_mxu_accumulate"(%s476, %packed_1_20, %weight_handle_1_1_20, %acc_1_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s478, %activation_1_21 = "atlas.virtual_restore"(%s477, %activation_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_21 = "atlas.virtual_pack_fp8"(%activation_1_21) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s479, %weight_0_21_m1 = "atlas.virtual_restore"(%s478, %weight_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s480, %weight_handle_1_0_21 = "atlas.virtual_mxu_load_weight"(%s479, %weight_0_21_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s481, %acc_1_0_21 = "atlas.virtual_mxu_accumulate"(%s480, %packed_1_21, %weight_handle_1_0_21, %acc_1_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s482, %weight_1_21_m1 = "atlas.virtual_restore"(%s481, %weight_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s483, %weight_handle_1_1_21 = "atlas.virtual_mxu_load_weight"(%s482, %weight_1_21_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s484, %acc_1_1_21 = "atlas.virtual_mxu_accumulate"(%s483, %packed_1_21, %weight_handle_1_1_21, %acc_1_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s485, %activation_1_22 = "atlas.virtual_restore"(%s484, %activation_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_22 = "atlas.virtual_pack_fp8"(%activation_1_22) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s486, %weight_0_22_m1 = "atlas.virtual_restore"(%s485, %weight_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s487, %weight_handle_1_0_22 = "atlas.virtual_mxu_load_weight"(%s486, %weight_0_22_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s488, %acc_1_0_22 = "atlas.virtual_mxu_accumulate"(%s487, %packed_1_22, %weight_handle_1_0_22, %acc_1_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s489, %weight_1_22_m1 = "atlas.virtual_restore"(%s488, %weight_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s490, %weight_handle_1_1_22 = "atlas.virtual_mxu_load_weight"(%s489, %weight_1_22_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s491, %acc_1_1_22 = "atlas.virtual_mxu_accumulate"(%s490, %packed_1_22, %weight_handle_1_1_22, %acc_1_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %scale_1 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s492, %raw_result_1_0 = "atlas.virtual_mxu_readout_bf16"(%s491, %acc_1_0_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_0 = "atlas.virtual_vpu_binary"(%raw_result_1_0, %scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s493 = "atlas.virtual_save"(%s492, %gate_output_1_0_slot, %gate_output_1_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s494, %raw_result_1_1 = "atlas.virtual_mxu_readout_bf16"(%s493, %acc_1_1_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_1 = "atlas.virtual_vpu_binary"(%raw_result_1_1, %scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s495 = "atlas.virtual_save"(%s494, %gate_output_1_1_slot, %gate_output_1_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s496, %activation_1_0_group2 = "atlas.virtual_restore"(%s495, %activation_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_0_group2 = "atlas.virtual_pack_fp8"(%activation_1_0_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s497, %weight_2_0_m1 = "atlas.virtual_restore"(%s496, %weight_2_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s498, %weight_handle_1_2_0 = "atlas.virtual_mxu_load_weight"(%s497, %weight_2_0_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s499, %acc_1_2_0 = "atlas.virtual_mxu_reset"(%s498, %packed_1_0_group2, %weight_handle_1_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s500, %weight_3_0_m1 = "atlas.virtual_restore"(%s499, %weight_3_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s501, %weight_handle_1_3_0 = "atlas.virtual_mxu_load_weight"(%s500, %weight_3_0_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s502, %acc_1_3_0 = "atlas.virtual_mxu_reset"(%s501, %packed_1_0_group2, %weight_handle_1_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s503, %activation_1_1_group2 = "atlas.virtual_restore"(%s502, %activation_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_1_group2 = "atlas.virtual_pack_fp8"(%activation_1_1_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s504, %weight_2_1_m1 = "atlas.virtual_restore"(%s503, %weight_2_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s505, %weight_handle_1_2_1 = "atlas.virtual_mxu_load_weight"(%s504, %weight_2_1_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s506, %acc_1_2_1 = "atlas.virtual_mxu_accumulate"(%s505, %packed_1_1_group2, %weight_handle_1_2_1, %acc_1_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s507, %weight_3_1_m1 = "atlas.virtual_restore"(%s506, %weight_3_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s508, %weight_handle_1_3_1 = "atlas.virtual_mxu_load_weight"(%s507, %weight_3_1_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s509, %acc_1_3_1 = "atlas.virtual_mxu_accumulate"(%s508, %packed_1_1_group2, %weight_handle_1_3_1, %acc_1_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s510, %activation_1_2_group2 = "atlas.virtual_restore"(%s509, %activation_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_2_group2 = "atlas.virtual_pack_fp8"(%activation_1_2_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s511, %weight_2_2_m1 = "atlas.virtual_restore"(%s510, %weight_2_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s512, %weight_handle_1_2_2 = "atlas.virtual_mxu_load_weight"(%s511, %weight_2_2_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s513, %acc_1_2_2 = "atlas.virtual_mxu_accumulate"(%s512, %packed_1_2_group2, %weight_handle_1_2_2, %acc_1_2_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s514, %weight_3_2_m1 = "atlas.virtual_restore"(%s513, %weight_3_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s515, %weight_handle_1_3_2 = "atlas.virtual_mxu_load_weight"(%s514, %weight_3_2_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s516, %acc_1_3_2 = "atlas.virtual_mxu_accumulate"(%s515, %packed_1_2_group2, %weight_handle_1_3_2, %acc_1_3_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s517, %activation_1_3_group2 = "atlas.virtual_restore"(%s516, %activation_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_3_group2 = "atlas.virtual_pack_fp8"(%activation_1_3_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s518, %weight_2_3_m1 = "atlas.virtual_restore"(%s517, %weight_2_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s519, %weight_handle_1_2_3 = "atlas.virtual_mxu_load_weight"(%s518, %weight_2_3_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s520, %acc_1_2_3 = "atlas.virtual_mxu_accumulate"(%s519, %packed_1_3_group2, %weight_handle_1_2_3, %acc_1_2_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s521, %weight_3_3_m1 = "atlas.virtual_restore"(%s520, %weight_3_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s522, %weight_handle_1_3_3 = "atlas.virtual_mxu_load_weight"(%s521, %weight_3_3_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s523, %acc_1_3_3 = "atlas.virtual_mxu_accumulate"(%s522, %packed_1_3_group2, %weight_handle_1_3_3, %acc_1_3_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s524, %activation_1_4_group2 = "atlas.virtual_restore"(%s523, %activation_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_4_group2 = "atlas.virtual_pack_fp8"(%activation_1_4_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s525, %weight_2_4_m1 = "atlas.virtual_restore"(%s524, %weight_2_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s526, %weight_handle_1_2_4 = "atlas.virtual_mxu_load_weight"(%s525, %weight_2_4_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s527, %acc_1_2_4 = "atlas.virtual_mxu_accumulate"(%s526, %packed_1_4_group2, %weight_handle_1_2_4, %acc_1_2_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s528, %weight_3_4_m1 = "atlas.virtual_restore"(%s527, %weight_3_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s529, %weight_handle_1_3_4 = "atlas.virtual_mxu_load_weight"(%s528, %weight_3_4_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s530, %acc_1_3_4 = "atlas.virtual_mxu_accumulate"(%s529, %packed_1_4_group2, %weight_handle_1_3_4, %acc_1_3_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s531, %activation_1_5_group2 = "atlas.virtual_restore"(%s530, %activation_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_5_group2 = "atlas.virtual_pack_fp8"(%activation_1_5_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s532, %weight_2_5_m1 = "atlas.virtual_restore"(%s531, %weight_2_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s533, %weight_handle_1_2_5 = "atlas.virtual_mxu_load_weight"(%s532, %weight_2_5_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s534, %acc_1_2_5 = "atlas.virtual_mxu_accumulate"(%s533, %packed_1_5_group2, %weight_handle_1_2_5, %acc_1_2_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s535, %weight_3_5_m1 = "atlas.virtual_restore"(%s534, %weight_3_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s536, %weight_handle_1_3_5 = "atlas.virtual_mxu_load_weight"(%s535, %weight_3_5_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s537, %acc_1_3_5 = "atlas.virtual_mxu_accumulate"(%s536, %packed_1_5_group2, %weight_handle_1_3_5, %acc_1_3_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s538, %activation_1_6_group2 = "atlas.virtual_restore"(%s537, %activation_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_6_group2 = "atlas.virtual_pack_fp8"(%activation_1_6_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s539, %weight_2_6_m1 = "atlas.virtual_restore"(%s538, %weight_2_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s540, %weight_handle_1_2_6 = "atlas.virtual_mxu_load_weight"(%s539, %weight_2_6_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s541, %acc_1_2_6 = "atlas.virtual_mxu_accumulate"(%s540, %packed_1_6_group2, %weight_handle_1_2_6, %acc_1_2_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s542, %weight_3_6_m1 = "atlas.virtual_restore"(%s541, %weight_3_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s543, %weight_handle_1_3_6 = "atlas.virtual_mxu_load_weight"(%s542, %weight_3_6_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s544, %acc_1_3_6 = "atlas.virtual_mxu_accumulate"(%s543, %packed_1_6_group2, %weight_handle_1_3_6, %acc_1_3_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s545, %activation_1_7_group2 = "atlas.virtual_restore"(%s544, %activation_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_7_group2 = "atlas.virtual_pack_fp8"(%activation_1_7_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s546, %weight_2_7_m1 = "atlas.virtual_restore"(%s545, %weight_2_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s547, %weight_handle_1_2_7 = "atlas.virtual_mxu_load_weight"(%s546, %weight_2_7_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s548, %acc_1_2_7 = "atlas.virtual_mxu_accumulate"(%s547, %packed_1_7_group2, %weight_handle_1_2_7, %acc_1_2_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s549, %weight_3_7_m1 = "atlas.virtual_restore"(%s548, %weight_3_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s550, %weight_handle_1_3_7 = "atlas.virtual_mxu_load_weight"(%s549, %weight_3_7_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s551, %acc_1_3_7 = "atlas.virtual_mxu_accumulate"(%s550, %packed_1_7_group2, %weight_handle_1_3_7, %acc_1_3_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s552, %activation_1_8_group2 = "atlas.virtual_restore"(%s551, %activation_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_8_group2 = "atlas.virtual_pack_fp8"(%activation_1_8_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s553, %weight_2_8_m1 = "atlas.virtual_restore"(%s552, %weight_2_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s554, %weight_handle_1_2_8 = "atlas.virtual_mxu_load_weight"(%s553, %weight_2_8_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s555, %acc_1_2_8 = "atlas.virtual_mxu_accumulate"(%s554, %packed_1_8_group2, %weight_handle_1_2_8, %acc_1_2_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s556, %weight_3_8_m1 = "atlas.virtual_restore"(%s555, %weight_3_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s557, %weight_handle_1_3_8 = "atlas.virtual_mxu_load_weight"(%s556, %weight_3_8_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s558, %acc_1_3_8 = "atlas.virtual_mxu_accumulate"(%s557, %packed_1_8_group2, %weight_handle_1_3_8, %acc_1_3_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s559, %activation_1_9_group2 = "atlas.virtual_restore"(%s558, %activation_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_9_group2 = "atlas.virtual_pack_fp8"(%activation_1_9_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s560, %weight_2_9_m1 = "atlas.virtual_restore"(%s559, %weight_2_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s561, %weight_handle_1_2_9 = "atlas.virtual_mxu_load_weight"(%s560, %weight_2_9_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s562, %acc_1_2_9 = "atlas.virtual_mxu_accumulate"(%s561, %packed_1_9_group2, %weight_handle_1_2_9, %acc_1_2_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s563, %weight_3_9_m1 = "atlas.virtual_restore"(%s562, %weight_3_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s564, %weight_handle_1_3_9 = "atlas.virtual_mxu_load_weight"(%s563, %weight_3_9_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s565, %acc_1_3_9 = "atlas.virtual_mxu_accumulate"(%s564, %packed_1_9_group2, %weight_handle_1_3_9, %acc_1_3_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s566, %activation_1_10_group2 = "atlas.virtual_restore"(%s565, %activation_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_10_group2 = "atlas.virtual_pack_fp8"(%activation_1_10_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s567, %weight_2_10_m1 = "atlas.virtual_restore"(%s566, %weight_2_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s568, %weight_handle_1_2_10 = "atlas.virtual_mxu_load_weight"(%s567, %weight_2_10_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s569, %acc_1_2_10 = "atlas.virtual_mxu_accumulate"(%s568, %packed_1_10_group2, %weight_handle_1_2_10, %acc_1_2_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s570, %weight_3_10_m1 = "atlas.virtual_restore"(%s569, %weight_3_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s571, %weight_handle_1_3_10 = "atlas.virtual_mxu_load_weight"(%s570, %weight_3_10_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s572, %acc_1_3_10 = "atlas.virtual_mxu_accumulate"(%s571, %packed_1_10_group2, %weight_handle_1_3_10, %acc_1_3_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s573, %activation_1_11_group2 = "atlas.virtual_restore"(%s572, %activation_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_11_group2 = "atlas.virtual_pack_fp8"(%activation_1_11_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s574, %weight_2_11_m1 = "atlas.virtual_restore"(%s573, %weight_2_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s575, %weight_handle_1_2_11 = "atlas.virtual_mxu_load_weight"(%s574, %weight_2_11_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s576, %acc_1_2_11 = "atlas.virtual_mxu_accumulate"(%s575, %packed_1_11_group2, %weight_handle_1_2_11, %acc_1_2_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s577, %weight_3_11_m1 = "atlas.virtual_restore"(%s576, %weight_3_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s578, %weight_handle_1_3_11 = "atlas.virtual_mxu_load_weight"(%s577, %weight_3_11_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s579, %acc_1_3_11 = "atlas.virtual_mxu_accumulate"(%s578, %packed_1_11_group2, %weight_handle_1_3_11, %acc_1_3_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s580, %activation_1_12_group2 = "atlas.virtual_restore"(%s579, %activation_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_12_group2 = "atlas.virtual_pack_fp8"(%activation_1_12_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s581, %weight_2_12_m1 = "atlas.virtual_restore"(%s580, %weight_2_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s582, %weight_handle_1_2_12 = "atlas.virtual_mxu_load_weight"(%s581, %weight_2_12_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s583, %acc_1_2_12 = "atlas.virtual_mxu_accumulate"(%s582, %packed_1_12_group2, %weight_handle_1_2_12, %acc_1_2_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s584, %weight_3_12_m1 = "atlas.virtual_restore"(%s583, %weight_3_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s585, %weight_handle_1_3_12 = "atlas.virtual_mxu_load_weight"(%s584, %weight_3_12_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s586, %acc_1_3_12 = "atlas.virtual_mxu_accumulate"(%s585, %packed_1_12_group2, %weight_handle_1_3_12, %acc_1_3_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s587, %activation_1_13_group2 = "atlas.virtual_restore"(%s586, %activation_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_13_group2 = "atlas.virtual_pack_fp8"(%activation_1_13_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s588, %weight_2_13_m1 = "atlas.virtual_restore"(%s587, %weight_2_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s589, %weight_handle_1_2_13 = "atlas.virtual_mxu_load_weight"(%s588, %weight_2_13_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s590, %acc_1_2_13 = "atlas.virtual_mxu_accumulate"(%s589, %packed_1_13_group2, %weight_handle_1_2_13, %acc_1_2_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s591, %weight_3_13_m1 = "atlas.virtual_restore"(%s590, %weight_3_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s592, %weight_handle_1_3_13 = "atlas.virtual_mxu_load_weight"(%s591, %weight_3_13_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s593, %acc_1_3_13 = "atlas.virtual_mxu_accumulate"(%s592, %packed_1_13_group2, %weight_handle_1_3_13, %acc_1_3_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s594, %activation_1_14_group2 = "atlas.virtual_restore"(%s593, %activation_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_14_group2 = "atlas.virtual_pack_fp8"(%activation_1_14_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s595, %weight_2_14_m1 = "atlas.virtual_restore"(%s594, %weight_2_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s596, %weight_handle_1_2_14 = "atlas.virtual_mxu_load_weight"(%s595, %weight_2_14_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s597, %acc_1_2_14 = "atlas.virtual_mxu_accumulate"(%s596, %packed_1_14_group2, %weight_handle_1_2_14, %acc_1_2_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s598, %weight_3_14_m1 = "atlas.virtual_restore"(%s597, %weight_3_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s599, %weight_handle_1_3_14 = "atlas.virtual_mxu_load_weight"(%s598, %weight_3_14_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s600, %acc_1_3_14 = "atlas.virtual_mxu_accumulate"(%s599, %packed_1_14_group2, %weight_handle_1_3_14, %acc_1_3_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s601, %activation_1_15_group2 = "atlas.virtual_restore"(%s600, %activation_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_15_group2 = "atlas.virtual_pack_fp8"(%activation_1_15_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s602, %weight_2_15_m1 = "atlas.virtual_restore"(%s601, %weight_2_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s603, %weight_handle_1_2_15 = "atlas.virtual_mxu_load_weight"(%s602, %weight_2_15_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s604, %acc_1_2_15 = "atlas.virtual_mxu_accumulate"(%s603, %packed_1_15_group2, %weight_handle_1_2_15, %acc_1_2_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s605, %weight_3_15_m1 = "atlas.virtual_restore"(%s604, %weight_3_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s606, %weight_handle_1_3_15 = "atlas.virtual_mxu_load_weight"(%s605, %weight_3_15_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s607, %acc_1_3_15 = "atlas.virtual_mxu_accumulate"(%s606, %packed_1_15_group2, %weight_handle_1_3_15, %acc_1_3_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s608, %activation_1_16_group2 = "atlas.virtual_restore"(%s607, %activation_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_16_group2 = "atlas.virtual_pack_fp8"(%activation_1_16_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s609, %weight_2_16_m1 = "atlas.virtual_restore"(%s608, %weight_2_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s610, %weight_handle_1_2_16 = "atlas.virtual_mxu_load_weight"(%s609, %weight_2_16_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s611, %acc_1_2_16 = "atlas.virtual_mxu_accumulate"(%s610, %packed_1_16_group2, %weight_handle_1_2_16, %acc_1_2_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s612, %weight_3_16_m1 = "atlas.virtual_restore"(%s611, %weight_3_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s613, %weight_handle_1_3_16 = "atlas.virtual_mxu_load_weight"(%s612, %weight_3_16_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s614, %acc_1_3_16 = "atlas.virtual_mxu_accumulate"(%s613, %packed_1_16_group2, %weight_handle_1_3_16, %acc_1_3_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s615, %activation_1_17_group2 = "atlas.virtual_restore"(%s614, %activation_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_17_group2 = "atlas.virtual_pack_fp8"(%activation_1_17_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s616, %weight_2_17_m1 = "atlas.virtual_restore"(%s615, %weight_2_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s617, %weight_handle_1_2_17 = "atlas.virtual_mxu_load_weight"(%s616, %weight_2_17_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s618, %acc_1_2_17 = "atlas.virtual_mxu_accumulate"(%s617, %packed_1_17_group2, %weight_handle_1_2_17, %acc_1_2_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s619, %weight_3_17_m1 = "atlas.virtual_restore"(%s618, %weight_3_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s620, %weight_handle_1_3_17 = "atlas.virtual_mxu_load_weight"(%s619, %weight_3_17_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s621, %acc_1_3_17 = "atlas.virtual_mxu_accumulate"(%s620, %packed_1_17_group2, %weight_handle_1_3_17, %acc_1_3_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s622, %activation_1_18_group2 = "atlas.virtual_restore"(%s621, %activation_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_18_group2 = "atlas.virtual_pack_fp8"(%activation_1_18_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s623, %weight_2_18_m1 = "atlas.virtual_restore"(%s622, %weight_2_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s624, %weight_handle_1_2_18 = "atlas.virtual_mxu_load_weight"(%s623, %weight_2_18_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s625, %acc_1_2_18 = "atlas.virtual_mxu_accumulate"(%s624, %packed_1_18_group2, %weight_handle_1_2_18, %acc_1_2_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s626, %weight_3_18_m1 = "atlas.virtual_restore"(%s625, %weight_3_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s627, %weight_handle_1_3_18 = "atlas.virtual_mxu_load_weight"(%s626, %weight_3_18_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s628, %acc_1_3_18 = "atlas.virtual_mxu_accumulate"(%s627, %packed_1_18_group2, %weight_handle_1_3_18, %acc_1_3_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s629, %activation_1_19_group2 = "atlas.virtual_restore"(%s628, %activation_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_19_group2 = "atlas.virtual_pack_fp8"(%activation_1_19_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s630, %weight_2_19_m1 = "atlas.virtual_restore"(%s629, %weight_2_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s631, %weight_handle_1_2_19 = "atlas.virtual_mxu_load_weight"(%s630, %weight_2_19_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s632, %acc_1_2_19 = "atlas.virtual_mxu_accumulate"(%s631, %packed_1_19_group2, %weight_handle_1_2_19, %acc_1_2_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s633, %weight_3_19_m1 = "atlas.virtual_restore"(%s632, %weight_3_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s634, %weight_handle_1_3_19 = "atlas.virtual_mxu_load_weight"(%s633, %weight_3_19_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s635, %acc_1_3_19 = "atlas.virtual_mxu_accumulate"(%s634, %packed_1_19_group2, %weight_handle_1_3_19, %acc_1_3_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s636, %activation_1_20_group2 = "atlas.virtual_restore"(%s635, %activation_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_20_group2 = "atlas.virtual_pack_fp8"(%activation_1_20_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s637, %weight_2_20_m1 = "atlas.virtual_restore"(%s636, %weight_2_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s638, %weight_handle_1_2_20 = "atlas.virtual_mxu_load_weight"(%s637, %weight_2_20_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s639, %acc_1_2_20 = "atlas.virtual_mxu_accumulate"(%s638, %packed_1_20_group2, %weight_handle_1_2_20, %acc_1_2_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s640, %weight_3_20_m1 = "atlas.virtual_restore"(%s639, %weight_3_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s641, %weight_handle_1_3_20 = "atlas.virtual_mxu_load_weight"(%s640, %weight_3_20_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s642, %acc_1_3_20 = "atlas.virtual_mxu_accumulate"(%s641, %packed_1_20_group2, %weight_handle_1_3_20, %acc_1_3_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s643, %activation_1_21_group2 = "atlas.virtual_restore"(%s642, %activation_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_21_group2 = "atlas.virtual_pack_fp8"(%activation_1_21_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s644, %weight_2_21_m1 = "atlas.virtual_restore"(%s643, %weight_2_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s645, %weight_handle_1_2_21 = "atlas.virtual_mxu_load_weight"(%s644, %weight_2_21_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s646, %acc_1_2_21 = "atlas.virtual_mxu_accumulate"(%s645, %packed_1_21_group2, %weight_handle_1_2_21, %acc_1_2_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s647, %weight_3_21_m1 = "atlas.virtual_restore"(%s646, %weight_3_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s648, %weight_handle_1_3_21 = "atlas.virtual_mxu_load_weight"(%s647, %weight_3_21_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s649, %acc_1_3_21 = "atlas.virtual_mxu_accumulate"(%s648, %packed_1_21_group2, %weight_handle_1_3_21, %acc_1_3_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s650, %activation_1_22_group2 = "atlas.virtual_restore"(%s649, %activation_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_22_group2 = "atlas.virtual_pack_fp8"(%activation_1_22_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s651, %weight_2_22_m1 = "atlas.virtual_restore"(%s650, %weight_2_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s652, %weight_handle_1_2_22 = "atlas.virtual_mxu_load_weight"(%s651, %weight_2_22_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s653, %acc_1_2_22 = "atlas.virtual_mxu_accumulate"(%s652, %packed_1_22_group2, %weight_handle_1_2_22, %acc_1_2_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s654, %weight_3_22_m1 = "atlas.virtual_restore"(%s653, %weight_3_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s655, %weight_handle_1_3_22 = "atlas.virtual_mxu_load_weight"(%s654, %weight_3_22_m1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s656, %acc_1_3_22 = "atlas.virtual_mxu_accumulate"(%s655, %packed_1_22_group2, %weight_handle_1_3_22, %acc_1_3_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %scale_1_group2 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s657, %raw_result_1_2 = "atlas.virtual_mxu_readout_bf16"(%s656, %acc_1_2_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_2 = "atlas.virtual_vpu_binary"(%raw_result_1_2, %scale_1_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s658 = "atlas.virtual_save"(%s657, %gate_output_1_2_slot, %gate_output_1_2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s659, %raw_result_1_3 = "atlas.virtual_mxu_readout_bf16"(%s658, %acc_1_3_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_3 = "atlas.virtual_vpu_binary"(%raw_result_1_3, %scale_1_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s660 = "atlas.virtual_save"(%s659, %gate_output_1_3_slot, %gate_output_1_3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s660 : !atlas.virtual_state
  }
}
