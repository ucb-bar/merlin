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
    %s2, %activation_1_0 = "atlas.virtual_restore"(%s1, %activation_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_0 = "atlas.virtual_pack_fp8"(%activation_1_0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s3, %weight_0_0_group0 = "atlas.virtual_restore"(%s2, %weight_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s4, %weight_handle_group0_0_0 = "atlas.virtual_mxu_load_weight"(%s3, %weight_0_0_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s5, %acc_0_0_0 = "atlas.virtual_mxu_reset"(%s4, %packed_0_0, %weight_handle_group0_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s6, %acc_1_0_0 = "atlas.virtual_mxu_reset"(%s5, %packed_1_0, %weight_handle_group0_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s7, %activation_0_1 = "atlas.virtual_restore"(%s6, %activation_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_1 = "atlas.virtual_pack_fp8"(%activation_0_1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s8, %activation_1_1 = "atlas.virtual_restore"(%s7, %activation_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_1 = "atlas.virtual_pack_fp8"(%activation_1_1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s9, %weight_0_1_group0 = "atlas.virtual_restore"(%s8, %weight_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s10, %weight_handle_group0_0_1 = "atlas.virtual_mxu_load_weight"(%s9, %weight_0_1_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s11, %acc_0_0_1 = "atlas.virtual_mxu_accumulate"(%s10, %packed_0_1, %weight_handle_group0_0_1, %acc_0_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s12, %acc_1_0_1 = "atlas.virtual_mxu_accumulate"(%s11, %packed_1_1, %weight_handle_group0_0_1, %acc_1_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s13, %activation_0_2 = "atlas.virtual_restore"(%s12, %activation_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_2 = "atlas.virtual_pack_fp8"(%activation_0_2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s14, %activation_1_2 = "atlas.virtual_restore"(%s13, %activation_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_2 = "atlas.virtual_pack_fp8"(%activation_1_2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s15, %weight_0_2_group0 = "atlas.virtual_restore"(%s14, %weight_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s16, %weight_handle_group0_0_2 = "atlas.virtual_mxu_load_weight"(%s15, %weight_0_2_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s17, %acc_0_0_2 = "atlas.virtual_mxu_accumulate"(%s16, %packed_0_2, %weight_handle_group0_0_2, %acc_0_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s18, %acc_1_0_2 = "atlas.virtual_mxu_accumulate"(%s17, %packed_1_2, %weight_handle_group0_0_2, %acc_1_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s19, %activation_0_3 = "atlas.virtual_restore"(%s18, %activation_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_3 = "atlas.virtual_pack_fp8"(%activation_0_3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s20, %activation_1_3 = "atlas.virtual_restore"(%s19, %activation_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_3 = "atlas.virtual_pack_fp8"(%activation_1_3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s21, %weight_0_3_group0 = "atlas.virtual_restore"(%s20, %weight_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s22, %weight_handle_group0_0_3 = "atlas.virtual_mxu_load_weight"(%s21, %weight_0_3_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s23, %acc_0_0_3 = "atlas.virtual_mxu_accumulate"(%s22, %packed_0_3, %weight_handle_group0_0_3, %acc_0_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s24, %acc_1_0_3 = "atlas.virtual_mxu_accumulate"(%s23, %packed_1_3, %weight_handle_group0_0_3, %acc_1_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s25, %activation_0_4 = "atlas.virtual_restore"(%s24, %activation_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_4 = "atlas.virtual_pack_fp8"(%activation_0_4) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s26, %activation_1_4 = "atlas.virtual_restore"(%s25, %activation_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_4 = "atlas.virtual_pack_fp8"(%activation_1_4) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s27, %weight_0_4_group0 = "atlas.virtual_restore"(%s26, %weight_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s28, %weight_handle_group0_0_4 = "atlas.virtual_mxu_load_weight"(%s27, %weight_0_4_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s29, %acc_0_0_4 = "atlas.virtual_mxu_accumulate"(%s28, %packed_0_4, %weight_handle_group0_0_4, %acc_0_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s30, %acc_1_0_4 = "atlas.virtual_mxu_accumulate"(%s29, %packed_1_4, %weight_handle_group0_0_4, %acc_1_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s31, %activation_0_5 = "atlas.virtual_restore"(%s30, %activation_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_5 = "atlas.virtual_pack_fp8"(%activation_0_5) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s32, %activation_1_5 = "atlas.virtual_restore"(%s31, %activation_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_5 = "atlas.virtual_pack_fp8"(%activation_1_5) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s33, %weight_0_5_group0 = "atlas.virtual_restore"(%s32, %weight_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s34, %weight_handle_group0_0_5 = "atlas.virtual_mxu_load_weight"(%s33, %weight_0_5_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s35, %acc_0_0_5 = "atlas.virtual_mxu_accumulate"(%s34, %packed_0_5, %weight_handle_group0_0_5, %acc_0_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s36, %acc_1_0_5 = "atlas.virtual_mxu_accumulate"(%s35, %packed_1_5, %weight_handle_group0_0_5, %acc_1_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s37, %activation_0_6 = "atlas.virtual_restore"(%s36, %activation_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_6 = "atlas.virtual_pack_fp8"(%activation_0_6) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s38, %activation_1_6 = "atlas.virtual_restore"(%s37, %activation_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_6 = "atlas.virtual_pack_fp8"(%activation_1_6) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s39, %weight_0_6_group0 = "atlas.virtual_restore"(%s38, %weight_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s40, %weight_handle_group0_0_6 = "atlas.virtual_mxu_load_weight"(%s39, %weight_0_6_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s41, %acc_0_0_6 = "atlas.virtual_mxu_accumulate"(%s40, %packed_0_6, %weight_handle_group0_0_6, %acc_0_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s42, %acc_1_0_6 = "atlas.virtual_mxu_accumulate"(%s41, %packed_1_6, %weight_handle_group0_0_6, %acc_1_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s43, %activation_0_7 = "atlas.virtual_restore"(%s42, %activation_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_7 = "atlas.virtual_pack_fp8"(%activation_0_7) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s44, %activation_1_7 = "atlas.virtual_restore"(%s43, %activation_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_7 = "atlas.virtual_pack_fp8"(%activation_1_7) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s45, %weight_0_7_group0 = "atlas.virtual_restore"(%s44, %weight_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s46, %weight_handle_group0_0_7 = "atlas.virtual_mxu_load_weight"(%s45, %weight_0_7_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s47, %acc_0_0_7 = "atlas.virtual_mxu_accumulate"(%s46, %packed_0_7, %weight_handle_group0_0_7, %acc_0_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s48, %acc_1_0_7 = "atlas.virtual_mxu_accumulate"(%s47, %packed_1_7, %weight_handle_group0_0_7, %acc_1_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s49, %activation_0_8 = "atlas.virtual_restore"(%s48, %activation_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_8 = "atlas.virtual_pack_fp8"(%activation_0_8) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s50, %activation_1_8 = "atlas.virtual_restore"(%s49, %activation_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_8 = "atlas.virtual_pack_fp8"(%activation_1_8) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s51, %weight_0_8_group0 = "atlas.virtual_restore"(%s50, %weight_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s52, %weight_handle_group0_0_8 = "atlas.virtual_mxu_load_weight"(%s51, %weight_0_8_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s53, %acc_0_0_8 = "atlas.virtual_mxu_accumulate"(%s52, %packed_0_8, %weight_handle_group0_0_8, %acc_0_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s54, %acc_1_0_8 = "atlas.virtual_mxu_accumulate"(%s53, %packed_1_8, %weight_handle_group0_0_8, %acc_1_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s55, %activation_0_9 = "atlas.virtual_restore"(%s54, %activation_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_9 = "atlas.virtual_pack_fp8"(%activation_0_9) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s56, %activation_1_9 = "atlas.virtual_restore"(%s55, %activation_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_9 = "atlas.virtual_pack_fp8"(%activation_1_9) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s57, %weight_0_9_group0 = "atlas.virtual_restore"(%s56, %weight_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s58, %weight_handle_group0_0_9 = "atlas.virtual_mxu_load_weight"(%s57, %weight_0_9_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s59, %acc_0_0_9 = "atlas.virtual_mxu_accumulate"(%s58, %packed_0_9, %weight_handle_group0_0_9, %acc_0_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s60, %acc_1_0_9 = "atlas.virtual_mxu_accumulate"(%s59, %packed_1_9, %weight_handle_group0_0_9, %acc_1_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s61, %activation_0_10 = "atlas.virtual_restore"(%s60, %activation_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_10 = "atlas.virtual_pack_fp8"(%activation_0_10) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s62, %activation_1_10 = "atlas.virtual_restore"(%s61, %activation_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_10 = "atlas.virtual_pack_fp8"(%activation_1_10) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s63, %weight_0_10_group0 = "atlas.virtual_restore"(%s62, %weight_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s64, %weight_handle_group0_0_10 = "atlas.virtual_mxu_load_weight"(%s63, %weight_0_10_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s65, %acc_0_0_10 = "atlas.virtual_mxu_accumulate"(%s64, %packed_0_10, %weight_handle_group0_0_10, %acc_0_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s66, %acc_1_0_10 = "atlas.virtual_mxu_accumulate"(%s65, %packed_1_10, %weight_handle_group0_0_10, %acc_1_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s67, %activation_0_11 = "atlas.virtual_restore"(%s66, %activation_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_11 = "atlas.virtual_pack_fp8"(%activation_0_11) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s68, %activation_1_11 = "atlas.virtual_restore"(%s67, %activation_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_11 = "atlas.virtual_pack_fp8"(%activation_1_11) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s69, %weight_0_11_group0 = "atlas.virtual_restore"(%s68, %weight_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s70, %weight_handle_group0_0_11 = "atlas.virtual_mxu_load_weight"(%s69, %weight_0_11_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s71, %acc_0_0_11 = "atlas.virtual_mxu_accumulate"(%s70, %packed_0_11, %weight_handle_group0_0_11, %acc_0_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s72, %acc_1_0_11 = "atlas.virtual_mxu_accumulate"(%s71, %packed_1_11, %weight_handle_group0_0_11, %acc_1_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s73, %activation_0_12 = "atlas.virtual_restore"(%s72, %activation_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_12 = "atlas.virtual_pack_fp8"(%activation_0_12) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s74, %activation_1_12 = "atlas.virtual_restore"(%s73, %activation_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_12 = "atlas.virtual_pack_fp8"(%activation_1_12) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s75, %weight_0_12_group0 = "atlas.virtual_restore"(%s74, %weight_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s76, %weight_handle_group0_0_12 = "atlas.virtual_mxu_load_weight"(%s75, %weight_0_12_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s77, %acc_0_0_12 = "atlas.virtual_mxu_accumulate"(%s76, %packed_0_12, %weight_handle_group0_0_12, %acc_0_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s78, %acc_1_0_12 = "atlas.virtual_mxu_accumulate"(%s77, %packed_1_12, %weight_handle_group0_0_12, %acc_1_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s79, %activation_0_13 = "atlas.virtual_restore"(%s78, %activation_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_13 = "atlas.virtual_pack_fp8"(%activation_0_13) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s80, %activation_1_13 = "atlas.virtual_restore"(%s79, %activation_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_13 = "atlas.virtual_pack_fp8"(%activation_1_13) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s81, %weight_0_13_group0 = "atlas.virtual_restore"(%s80, %weight_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s82, %weight_handle_group0_0_13 = "atlas.virtual_mxu_load_weight"(%s81, %weight_0_13_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s83, %acc_0_0_13 = "atlas.virtual_mxu_accumulate"(%s82, %packed_0_13, %weight_handle_group0_0_13, %acc_0_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s84, %acc_1_0_13 = "atlas.virtual_mxu_accumulate"(%s83, %packed_1_13, %weight_handle_group0_0_13, %acc_1_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s85, %activation_0_14 = "atlas.virtual_restore"(%s84, %activation_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_14 = "atlas.virtual_pack_fp8"(%activation_0_14) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s86, %activation_1_14 = "atlas.virtual_restore"(%s85, %activation_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_14 = "atlas.virtual_pack_fp8"(%activation_1_14) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s87, %weight_0_14_group0 = "atlas.virtual_restore"(%s86, %weight_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s88, %weight_handle_group0_0_14 = "atlas.virtual_mxu_load_weight"(%s87, %weight_0_14_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s89, %acc_0_0_14 = "atlas.virtual_mxu_accumulate"(%s88, %packed_0_14, %weight_handle_group0_0_14, %acc_0_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s90, %acc_1_0_14 = "atlas.virtual_mxu_accumulate"(%s89, %packed_1_14, %weight_handle_group0_0_14, %acc_1_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s91, %activation_0_15 = "atlas.virtual_restore"(%s90, %activation_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_15 = "atlas.virtual_pack_fp8"(%activation_0_15) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s92, %activation_1_15 = "atlas.virtual_restore"(%s91, %activation_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_15 = "atlas.virtual_pack_fp8"(%activation_1_15) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s93, %weight_0_15_group0 = "atlas.virtual_restore"(%s92, %weight_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s94, %weight_handle_group0_0_15 = "atlas.virtual_mxu_load_weight"(%s93, %weight_0_15_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s95, %acc_0_0_15 = "atlas.virtual_mxu_accumulate"(%s94, %packed_0_15, %weight_handle_group0_0_15, %acc_0_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s96, %acc_1_0_15 = "atlas.virtual_mxu_accumulate"(%s95, %packed_1_15, %weight_handle_group0_0_15, %acc_1_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s97, %activation_0_16 = "atlas.virtual_restore"(%s96, %activation_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_16 = "atlas.virtual_pack_fp8"(%activation_0_16) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s98, %activation_1_16 = "atlas.virtual_restore"(%s97, %activation_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_16 = "atlas.virtual_pack_fp8"(%activation_1_16) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s99, %weight_0_16_group0 = "atlas.virtual_restore"(%s98, %weight_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s100, %weight_handle_group0_0_16 = "atlas.virtual_mxu_load_weight"(%s99, %weight_0_16_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s101, %acc_0_0_16 = "atlas.virtual_mxu_accumulate"(%s100, %packed_0_16, %weight_handle_group0_0_16, %acc_0_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s102, %acc_1_0_16 = "atlas.virtual_mxu_accumulate"(%s101, %packed_1_16, %weight_handle_group0_0_16, %acc_1_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s103, %activation_0_17 = "atlas.virtual_restore"(%s102, %activation_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_17 = "atlas.virtual_pack_fp8"(%activation_0_17) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s104, %activation_1_17 = "atlas.virtual_restore"(%s103, %activation_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_17 = "atlas.virtual_pack_fp8"(%activation_1_17) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s105, %weight_0_17_group0 = "atlas.virtual_restore"(%s104, %weight_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s106, %weight_handle_group0_0_17 = "atlas.virtual_mxu_load_weight"(%s105, %weight_0_17_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s107, %acc_0_0_17 = "atlas.virtual_mxu_accumulate"(%s106, %packed_0_17, %weight_handle_group0_0_17, %acc_0_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s108, %acc_1_0_17 = "atlas.virtual_mxu_accumulate"(%s107, %packed_1_17, %weight_handle_group0_0_17, %acc_1_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s109, %activation_0_18 = "atlas.virtual_restore"(%s108, %activation_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_18 = "atlas.virtual_pack_fp8"(%activation_0_18) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s110, %activation_1_18 = "atlas.virtual_restore"(%s109, %activation_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_18 = "atlas.virtual_pack_fp8"(%activation_1_18) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s111, %weight_0_18_group0 = "atlas.virtual_restore"(%s110, %weight_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s112, %weight_handle_group0_0_18 = "atlas.virtual_mxu_load_weight"(%s111, %weight_0_18_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s113, %acc_0_0_18 = "atlas.virtual_mxu_accumulate"(%s112, %packed_0_18, %weight_handle_group0_0_18, %acc_0_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s114, %acc_1_0_18 = "atlas.virtual_mxu_accumulate"(%s113, %packed_1_18, %weight_handle_group0_0_18, %acc_1_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s115, %activation_0_19 = "atlas.virtual_restore"(%s114, %activation_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_19 = "atlas.virtual_pack_fp8"(%activation_0_19) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s116, %activation_1_19 = "atlas.virtual_restore"(%s115, %activation_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_19 = "atlas.virtual_pack_fp8"(%activation_1_19) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s117, %weight_0_19_group0 = "atlas.virtual_restore"(%s116, %weight_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s118, %weight_handle_group0_0_19 = "atlas.virtual_mxu_load_weight"(%s117, %weight_0_19_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s119, %acc_0_0_19 = "atlas.virtual_mxu_accumulate"(%s118, %packed_0_19, %weight_handle_group0_0_19, %acc_0_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s120, %acc_1_0_19 = "atlas.virtual_mxu_accumulate"(%s119, %packed_1_19, %weight_handle_group0_0_19, %acc_1_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s121, %activation_0_20 = "atlas.virtual_restore"(%s120, %activation_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_20 = "atlas.virtual_pack_fp8"(%activation_0_20) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s122, %activation_1_20 = "atlas.virtual_restore"(%s121, %activation_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_20 = "atlas.virtual_pack_fp8"(%activation_1_20) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s123, %weight_0_20_group0 = "atlas.virtual_restore"(%s122, %weight_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s124, %weight_handle_group0_0_20 = "atlas.virtual_mxu_load_weight"(%s123, %weight_0_20_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s125, %acc_0_0_20 = "atlas.virtual_mxu_accumulate"(%s124, %packed_0_20, %weight_handle_group0_0_20, %acc_0_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s126, %acc_1_0_20 = "atlas.virtual_mxu_accumulate"(%s125, %packed_1_20, %weight_handle_group0_0_20, %acc_1_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s127, %activation_0_21 = "atlas.virtual_restore"(%s126, %activation_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_21 = "atlas.virtual_pack_fp8"(%activation_0_21) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s128, %activation_1_21 = "atlas.virtual_restore"(%s127, %activation_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_21 = "atlas.virtual_pack_fp8"(%activation_1_21) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s129, %weight_0_21_group0 = "atlas.virtual_restore"(%s128, %weight_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s130, %weight_handle_group0_0_21 = "atlas.virtual_mxu_load_weight"(%s129, %weight_0_21_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s131, %acc_0_0_21 = "atlas.virtual_mxu_accumulate"(%s130, %packed_0_21, %weight_handle_group0_0_21, %acc_0_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s132, %acc_1_0_21 = "atlas.virtual_mxu_accumulate"(%s131, %packed_1_21, %weight_handle_group0_0_21, %acc_1_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s133, %activation_0_22 = "atlas.virtual_restore"(%s132, %activation_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_22 = "atlas.virtual_pack_fp8"(%activation_0_22) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s134, %activation_1_22 = "atlas.virtual_restore"(%s133, %activation_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_22 = "atlas.virtual_pack_fp8"(%activation_1_22) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s135, %weight_0_22_group0 = "atlas.virtual_restore"(%s134, %weight_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s136, %weight_handle_group0_0_22 = "atlas.virtual_mxu_load_weight"(%s135, %weight_0_22_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s137, %acc_0_0_22 = "atlas.virtual_mxu_accumulate"(%s136, %packed_0_22, %weight_handle_group0_0_22, %acc_0_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s138, %acc_1_0_22 = "atlas.virtual_mxu_accumulate"(%s137, %packed_1_22, %weight_handle_group0_0_22, %acc_1_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %scale_0 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s139, %raw_result_0_0 = "atlas.virtual_mxu_readout_bf16"(%s138, %acc_0_0_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_0 = "atlas.virtual_vpu_binary"(%raw_result_0_0, %scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s140 = "atlas.virtual_save"(%s139, %gate_output_0_0_slot, %gate_output_0_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %scale_1 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s141, %raw_result_1_0 = "atlas.virtual_mxu_readout_bf16"(%s140, %acc_1_0_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_0 = "atlas.virtual_vpu_binary"(%raw_result_1_0, %scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s142 = "atlas.virtual_save"(%s141, %gate_output_1_0_slot, %gate_output_1_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s143, %activation_0_0_group1 = "atlas.virtual_restore"(%s142, %activation_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_0_group1 = "atlas.virtual_pack_fp8"(%activation_0_0_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s144, %activation_1_0_group1 = "atlas.virtual_restore"(%s143, %activation_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_0_group1 = "atlas.virtual_pack_fp8"(%activation_1_0_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s145, %weight_1_0_group1 = "atlas.virtual_restore"(%s144, %weight_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s146, %weight_handle_group1_1_0 = "atlas.virtual_mxu_load_weight"(%s145, %weight_1_0_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s147, %acc_0_1_0 = "atlas.virtual_mxu_reset"(%s146, %packed_0_0_group1, %weight_handle_group1_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s148, %acc_1_1_0 = "atlas.virtual_mxu_reset"(%s147, %packed_1_0_group1, %weight_handle_group1_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s149, %activation_0_1_group1 = "atlas.virtual_restore"(%s148, %activation_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_1_group1 = "atlas.virtual_pack_fp8"(%activation_0_1_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s150, %activation_1_1_group1 = "atlas.virtual_restore"(%s149, %activation_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_1_group1 = "atlas.virtual_pack_fp8"(%activation_1_1_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s151, %weight_1_1_group1 = "atlas.virtual_restore"(%s150, %weight_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s152, %weight_handle_group1_1_1 = "atlas.virtual_mxu_load_weight"(%s151, %weight_1_1_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s153, %acc_0_1_1 = "atlas.virtual_mxu_accumulate"(%s152, %packed_0_1_group1, %weight_handle_group1_1_1, %acc_0_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s154, %acc_1_1_1 = "atlas.virtual_mxu_accumulate"(%s153, %packed_1_1_group1, %weight_handle_group1_1_1, %acc_1_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s155, %activation_0_2_group1 = "atlas.virtual_restore"(%s154, %activation_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_2_group1 = "atlas.virtual_pack_fp8"(%activation_0_2_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s156, %activation_1_2_group1 = "atlas.virtual_restore"(%s155, %activation_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_2_group1 = "atlas.virtual_pack_fp8"(%activation_1_2_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s157, %weight_1_2_group1 = "atlas.virtual_restore"(%s156, %weight_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s158, %weight_handle_group1_1_2 = "atlas.virtual_mxu_load_weight"(%s157, %weight_1_2_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s159, %acc_0_1_2 = "atlas.virtual_mxu_accumulate"(%s158, %packed_0_2_group1, %weight_handle_group1_1_2, %acc_0_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s160, %acc_1_1_2 = "atlas.virtual_mxu_accumulate"(%s159, %packed_1_2_group1, %weight_handle_group1_1_2, %acc_1_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s161, %activation_0_3_group1 = "atlas.virtual_restore"(%s160, %activation_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_3_group1 = "atlas.virtual_pack_fp8"(%activation_0_3_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s162, %activation_1_3_group1 = "atlas.virtual_restore"(%s161, %activation_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_3_group1 = "atlas.virtual_pack_fp8"(%activation_1_3_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s163, %weight_1_3_group1 = "atlas.virtual_restore"(%s162, %weight_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s164, %weight_handle_group1_1_3 = "atlas.virtual_mxu_load_weight"(%s163, %weight_1_3_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s165, %acc_0_1_3 = "atlas.virtual_mxu_accumulate"(%s164, %packed_0_3_group1, %weight_handle_group1_1_3, %acc_0_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s166, %acc_1_1_3 = "atlas.virtual_mxu_accumulate"(%s165, %packed_1_3_group1, %weight_handle_group1_1_3, %acc_1_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s167, %activation_0_4_group1 = "atlas.virtual_restore"(%s166, %activation_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_4_group1 = "atlas.virtual_pack_fp8"(%activation_0_4_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s168, %activation_1_4_group1 = "atlas.virtual_restore"(%s167, %activation_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_4_group1 = "atlas.virtual_pack_fp8"(%activation_1_4_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s169, %weight_1_4_group1 = "atlas.virtual_restore"(%s168, %weight_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s170, %weight_handle_group1_1_4 = "atlas.virtual_mxu_load_weight"(%s169, %weight_1_4_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s171, %acc_0_1_4 = "atlas.virtual_mxu_accumulate"(%s170, %packed_0_4_group1, %weight_handle_group1_1_4, %acc_0_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s172, %acc_1_1_4 = "atlas.virtual_mxu_accumulate"(%s171, %packed_1_4_group1, %weight_handle_group1_1_4, %acc_1_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s173, %activation_0_5_group1 = "atlas.virtual_restore"(%s172, %activation_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_5_group1 = "atlas.virtual_pack_fp8"(%activation_0_5_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s174, %activation_1_5_group1 = "atlas.virtual_restore"(%s173, %activation_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_5_group1 = "atlas.virtual_pack_fp8"(%activation_1_5_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s175, %weight_1_5_group1 = "atlas.virtual_restore"(%s174, %weight_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s176, %weight_handle_group1_1_5 = "atlas.virtual_mxu_load_weight"(%s175, %weight_1_5_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s177, %acc_0_1_5 = "atlas.virtual_mxu_accumulate"(%s176, %packed_0_5_group1, %weight_handle_group1_1_5, %acc_0_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s178, %acc_1_1_5 = "atlas.virtual_mxu_accumulate"(%s177, %packed_1_5_group1, %weight_handle_group1_1_5, %acc_1_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s179, %activation_0_6_group1 = "atlas.virtual_restore"(%s178, %activation_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_6_group1 = "atlas.virtual_pack_fp8"(%activation_0_6_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s180, %activation_1_6_group1 = "atlas.virtual_restore"(%s179, %activation_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_6_group1 = "atlas.virtual_pack_fp8"(%activation_1_6_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s181, %weight_1_6_group1 = "atlas.virtual_restore"(%s180, %weight_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s182, %weight_handle_group1_1_6 = "atlas.virtual_mxu_load_weight"(%s181, %weight_1_6_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s183, %acc_0_1_6 = "atlas.virtual_mxu_accumulate"(%s182, %packed_0_6_group1, %weight_handle_group1_1_6, %acc_0_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s184, %acc_1_1_6 = "atlas.virtual_mxu_accumulate"(%s183, %packed_1_6_group1, %weight_handle_group1_1_6, %acc_1_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s185, %activation_0_7_group1 = "atlas.virtual_restore"(%s184, %activation_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_7_group1 = "atlas.virtual_pack_fp8"(%activation_0_7_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s186, %activation_1_7_group1 = "atlas.virtual_restore"(%s185, %activation_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_7_group1 = "atlas.virtual_pack_fp8"(%activation_1_7_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s187, %weight_1_7_group1 = "atlas.virtual_restore"(%s186, %weight_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s188, %weight_handle_group1_1_7 = "atlas.virtual_mxu_load_weight"(%s187, %weight_1_7_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s189, %acc_0_1_7 = "atlas.virtual_mxu_accumulate"(%s188, %packed_0_7_group1, %weight_handle_group1_1_7, %acc_0_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s190, %acc_1_1_7 = "atlas.virtual_mxu_accumulate"(%s189, %packed_1_7_group1, %weight_handle_group1_1_7, %acc_1_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s191, %activation_0_8_group1 = "atlas.virtual_restore"(%s190, %activation_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_8_group1 = "atlas.virtual_pack_fp8"(%activation_0_8_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s192, %activation_1_8_group1 = "atlas.virtual_restore"(%s191, %activation_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_8_group1 = "atlas.virtual_pack_fp8"(%activation_1_8_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s193, %weight_1_8_group1 = "atlas.virtual_restore"(%s192, %weight_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s194, %weight_handle_group1_1_8 = "atlas.virtual_mxu_load_weight"(%s193, %weight_1_8_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s195, %acc_0_1_8 = "atlas.virtual_mxu_accumulate"(%s194, %packed_0_8_group1, %weight_handle_group1_1_8, %acc_0_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s196, %acc_1_1_8 = "atlas.virtual_mxu_accumulate"(%s195, %packed_1_8_group1, %weight_handle_group1_1_8, %acc_1_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s197, %activation_0_9_group1 = "atlas.virtual_restore"(%s196, %activation_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_9_group1 = "atlas.virtual_pack_fp8"(%activation_0_9_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s198, %activation_1_9_group1 = "atlas.virtual_restore"(%s197, %activation_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_9_group1 = "atlas.virtual_pack_fp8"(%activation_1_9_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s199, %weight_1_9_group1 = "atlas.virtual_restore"(%s198, %weight_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s200, %weight_handle_group1_1_9 = "atlas.virtual_mxu_load_weight"(%s199, %weight_1_9_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s201, %acc_0_1_9 = "atlas.virtual_mxu_accumulate"(%s200, %packed_0_9_group1, %weight_handle_group1_1_9, %acc_0_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s202, %acc_1_1_9 = "atlas.virtual_mxu_accumulate"(%s201, %packed_1_9_group1, %weight_handle_group1_1_9, %acc_1_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s203, %activation_0_10_group1 = "atlas.virtual_restore"(%s202, %activation_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_10_group1 = "atlas.virtual_pack_fp8"(%activation_0_10_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s204, %activation_1_10_group1 = "atlas.virtual_restore"(%s203, %activation_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_10_group1 = "atlas.virtual_pack_fp8"(%activation_1_10_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s205, %weight_1_10_group1 = "atlas.virtual_restore"(%s204, %weight_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s206, %weight_handle_group1_1_10 = "atlas.virtual_mxu_load_weight"(%s205, %weight_1_10_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s207, %acc_0_1_10 = "atlas.virtual_mxu_accumulate"(%s206, %packed_0_10_group1, %weight_handle_group1_1_10, %acc_0_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s208, %acc_1_1_10 = "atlas.virtual_mxu_accumulate"(%s207, %packed_1_10_group1, %weight_handle_group1_1_10, %acc_1_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s209, %activation_0_11_group1 = "atlas.virtual_restore"(%s208, %activation_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_11_group1 = "atlas.virtual_pack_fp8"(%activation_0_11_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s210, %activation_1_11_group1 = "atlas.virtual_restore"(%s209, %activation_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_11_group1 = "atlas.virtual_pack_fp8"(%activation_1_11_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s211, %weight_1_11_group1 = "atlas.virtual_restore"(%s210, %weight_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s212, %weight_handle_group1_1_11 = "atlas.virtual_mxu_load_weight"(%s211, %weight_1_11_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s213, %acc_0_1_11 = "atlas.virtual_mxu_accumulate"(%s212, %packed_0_11_group1, %weight_handle_group1_1_11, %acc_0_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s214, %acc_1_1_11 = "atlas.virtual_mxu_accumulate"(%s213, %packed_1_11_group1, %weight_handle_group1_1_11, %acc_1_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s215, %activation_0_12_group1 = "atlas.virtual_restore"(%s214, %activation_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_12_group1 = "atlas.virtual_pack_fp8"(%activation_0_12_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s216, %activation_1_12_group1 = "atlas.virtual_restore"(%s215, %activation_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_12_group1 = "atlas.virtual_pack_fp8"(%activation_1_12_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s217, %weight_1_12_group1 = "atlas.virtual_restore"(%s216, %weight_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s218, %weight_handle_group1_1_12 = "atlas.virtual_mxu_load_weight"(%s217, %weight_1_12_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s219, %acc_0_1_12 = "atlas.virtual_mxu_accumulate"(%s218, %packed_0_12_group1, %weight_handle_group1_1_12, %acc_0_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s220, %acc_1_1_12 = "atlas.virtual_mxu_accumulate"(%s219, %packed_1_12_group1, %weight_handle_group1_1_12, %acc_1_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s221, %activation_0_13_group1 = "atlas.virtual_restore"(%s220, %activation_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_13_group1 = "atlas.virtual_pack_fp8"(%activation_0_13_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s222, %activation_1_13_group1 = "atlas.virtual_restore"(%s221, %activation_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_13_group1 = "atlas.virtual_pack_fp8"(%activation_1_13_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s223, %weight_1_13_group1 = "atlas.virtual_restore"(%s222, %weight_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s224, %weight_handle_group1_1_13 = "atlas.virtual_mxu_load_weight"(%s223, %weight_1_13_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s225, %acc_0_1_13 = "atlas.virtual_mxu_accumulate"(%s224, %packed_0_13_group1, %weight_handle_group1_1_13, %acc_0_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s226, %acc_1_1_13 = "atlas.virtual_mxu_accumulate"(%s225, %packed_1_13_group1, %weight_handle_group1_1_13, %acc_1_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s227, %activation_0_14_group1 = "atlas.virtual_restore"(%s226, %activation_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_14_group1 = "atlas.virtual_pack_fp8"(%activation_0_14_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s228, %activation_1_14_group1 = "atlas.virtual_restore"(%s227, %activation_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_14_group1 = "atlas.virtual_pack_fp8"(%activation_1_14_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s229, %weight_1_14_group1 = "atlas.virtual_restore"(%s228, %weight_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s230, %weight_handle_group1_1_14 = "atlas.virtual_mxu_load_weight"(%s229, %weight_1_14_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s231, %acc_0_1_14 = "atlas.virtual_mxu_accumulate"(%s230, %packed_0_14_group1, %weight_handle_group1_1_14, %acc_0_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s232, %acc_1_1_14 = "atlas.virtual_mxu_accumulate"(%s231, %packed_1_14_group1, %weight_handle_group1_1_14, %acc_1_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s233, %activation_0_15_group1 = "atlas.virtual_restore"(%s232, %activation_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_15_group1 = "atlas.virtual_pack_fp8"(%activation_0_15_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s234, %activation_1_15_group1 = "atlas.virtual_restore"(%s233, %activation_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_15_group1 = "atlas.virtual_pack_fp8"(%activation_1_15_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s235, %weight_1_15_group1 = "atlas.virtual_restore"(%s234, %weight_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s236, %weight_handle_group1_1_15 = "atlas.virtual_mxu_load_weight"(%s235, %weight_1_15_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s237, %acc_0_1_15 = "atlas.virtual_mxu_accumulate"(%s236, %packed_0_15_group1, %weight_handle_group1_1_15, %acc_0_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s238, %acc_1_1_15 = "atlas.virtual_mxu_accumulate"(%s237, %packed_1_15_group1, %weight_handle_group1_1_15, %acc_1_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s239, %activation_0_16_group1 = "atlas.virtual_restore"(%s238, %activation_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_16_group1 = "atlas.virtual_pack_fp8"(%activation_0_16_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s240, %activation_1_16_group1 = "atlas.virtual_restore"(%s239, %activation_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_16_group1 = "atlas.virtual_pack_fp8"(%activation_1_16_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s241, %weight_1_16_group1 = "atlas.virtual_restore"(%s240, %weight_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s242, %weight_handle_group1_1_16 = "atlas.virtual_mxu_load_weight"(%s241, %weight_1_16_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s243, %acc_0_1_16 = "atlas.virtual_mxu_accumulate"(%s242, %packed_0_16_group1, %weight_handle_group1_1_16, %acc_0_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s244, %acc_1_1_16 = "atlas.virtual_mxu_accumulate"(%s243, %packed_1_16_group1, %weight_handle_group1_1_16, %acc_1_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s245, %activation_0_17_group1 = "atlas.virtual_restore"(%s244, %activation_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_17_group1 = "atlas.virtual_pack_fp8"(%activation_0_17_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s246, %activation_1_17_group1 = "atlas.virtual_restore"(%s245, %activation_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_17_group1 = "atlas.virtual_pack_fp8"(%activation_1_17_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s247, %weight_1_17_group1 = "atlas.virtual_restore"(%s246, %weight_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s248, %weight_handle_group1_1_17 = "atlas.virtual_mxu_load_weight"(%s247, %weight_1_17_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s249, %acc_0_1_17 = "atlas.virtual_mxu_accumulate"(%s248, %packed_0_17_group1, %weight_handle_group1_1_17, %acc_0_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s250, %acc_1_1_17 = "atlas.virtual_mxu_accumulate"(%s249, %packed_1_17_group1, %weight_handle_group1_1_17, %acc_1_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s251, %activation_0_18_group1 = "atlas.virtual_restore"(%s250, %activation_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_18_group1 = "atlas.virtual_pack_fp8"(%activation_0_18_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s252, %activation_1_18_group1 = "atlas.virtual_restore"(%s251, %activation_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_18_group1 = "atlas.virtual_pack_fp8"(%activation_1_18_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s253, %weight_1_18_group1 = "atlas.virtual_restore"(%s252, %weight_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s254, %weight_handle_group1_1_18 = "atlas.virtual_mxu_load_weight"(%s253, %weight_1_18_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s255, %acc_0_1_18 = "atlas.virtual_mxu_accumulate"(%s254, %packed_0_18_group1, %weight_handle_group1_1_18, %acc_0_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s256, %acc_1_1_18 = "atlas.virtual_mxu_accumulate"(%s255, %packed_1_18_group1, %weight_handle_group1_1_18, %acc_1_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s257, %activation_0_19_group1 = "atlas.virtual_restore"(%s256, %activation_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_19_group1 = "atlas.virtual_pack_fp8"(%activation_0_19_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s258, %activation_1_19_group1 = "atlas.virtual_restore"(%s257, %activation_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_19_group1 = "atlas.virtual_pack_fp8"(%activation_1_19_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s259, %weight_1_19_group1 = "atlas.virtual_restore"(%s258, %weight_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s260, %weight_handle_group1_1_19 = "atlas.virtual_mxu_load_weight"(%s259, %weight_1_19_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s261, %acc_0_1_19 = "atlas.virtual_mxu_accumulate"(%s260, %packed_0_19_group1, %weight_handle_group1_1_19, %acc_0_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s262, %acc_1_1_19 = "atlas.virtual_mxu_accumulate"(%s261, %packed_1_19_group1, %weight_handle_group1_1_19, %acc_1_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s263, %activation_0_20_group1 = "atlas.virtual_restore"(%s262, %activation_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_20_group1 = "atlas.virtual_pack_fp8"(%activation_0_20_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s264, %activation_1_20_group1 = "atlas.virtual_restore"(%s263, %activation_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_20_group1 = "atlas.virtual_pack_fp8"(%activation_1_20_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s265, %weight_1_20_group1 = "atlas.virtual_restore"(%s264, %weight_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s266, %weight_handle_group1_1_20 = "atlas.virtual_mxu_load_weight"(%s265, %weight_1_20_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s267, %acc_0_1_20 = "atlas.virtual_mxu_accumulate"(%s266, %packed_0_20_group1, %weight_handle_group1_1_20, %acc_0_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s268, %acc_1_1_20 = "atlas.virtual_mxu_accumulate"(%s267, %packed_1_20_group1, %weight_handle_group1_1_20, %acc_1_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s269, %activation_0_21_group1 = "atlas.virtual_restore"(%s268, %activation_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_21_group1 = "atlas.virtual_pack_fp8"(%activation_0_21_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s270, %activation_1_21_group1 = "atlas.virtual_restore"(%s269, %activation_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_21_group1 = "atlas.virtual_pack_fp8"(%activation_1_21_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s271, %weight_1_21_group1 = "atlas.virtual_restore"(%s270, %weight_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s272, %weight_handle_group1_1_21 = "atlas.virtual_mxu_load_weight"(%s271, %weight_1_21_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s273, %acc_0_1_21 = "atlas.virtual_mxu_accumulate"(%s272, %packed_0_21_group1, %weight_handle_group1_1_21, %acc_0_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s274, %acc_1_1_21 = "atlas.virtual_mxu_accumulate"(%s273, %packed_1_21_group1, %weight_handle_group1_1_21, %acc_1_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s275, %activation_0_22_group1 = "atlas.virtual_restore"(%s274, %activation_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_22_group1 = "atlas.virtual_pack_fp8"(%activation_0_22_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s276, %activation_1_22_group1 = "atlas.virtual_restore"(%s275, %activation_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_22_group1 = "atlas.virtual_pack_fp8"(%activation_1_22_group1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s277, %weight_1_22_group1 = "atlas.virtual_restore"(%s276, %weight_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s278, %weight_handle_group1_1_22 = "atlas.virtual_mxu_load_weight"(%s277, %weight_1_22_group1) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s279, %acc_0_1_22 = "atlas.virtual_mxu_accumulate"(%s278, %packed_0_22_group1, %weight_handle_group1_1_22, %acc_0_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s280, %acc_1_1_22 = "atlas.virtual_mxu_accumulate"(%s279, %packed_1_22_group1, %weight_handle_group1_1_22, %acc_1_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %scale_0_group1 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s281, %raw_result_0_1 = "atlas.virtual_mxu_readout_bf16"(%s280, %acc_0_1_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_1 = "atlas.virtual_vpu_binary"(%raw_result_0_1, %scale_0_group1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s282 = "atlas.virtual_save"(%s281, %gate_output_0_1_slot, %gate_output_0_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %scale_1_group1 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s283, %raw_result_1_1 = "atlas.virtual_mxu_readout_bf16"(%s282, %acc_1_1_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_1 = "atlas.virtual_vpu_binary"(%raw_result_1_1, %scale_1_group1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s284 = "atlas.virtual_save"(%s283, %gate_output_1_1_slot, %gate_output_1_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s285, %activation_0_0_group2 = "atlas.virtual_restore"(%s284, %activation_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_0_group2 = "atlas.virtual_pack_fp8"(%activation_0_0_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s286, %activation_1_0_group2 = "atlas.virtual_restore"(%s285, %activation_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_0_group2 = "atlas.virtual_pack_fp8"(%activation_1_0_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s287, %weight_2_0_group2 = "atlas.virtual_restore"(%s286, %weight_2_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s288, %weight_handle_group2_2_0 = "atlas.virtual_mxu_load_weight"(%s287, %weight_2_0_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s289, %acc_0_2_0 = "atlas.virtual_mxu_reset"(%s288, %packed_0_0_group2, %weight_handle_group2_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s290, %acc_1_2_0 = "atlas.virtual_mxu_reset"(%s289, %packed_1_0_group2, %weight_handle_group2_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s291, %activation_0_1_group2 = "atlas.virtual_restore"(%s290, %activation_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_1_group2 = "atlas.virtual_pack_fp8"(%activation_0_1_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s292, %activation_1_1_group2 = "atlas.virtual_restore"(%s291, %activation_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_1_group2 = "atlas.virtual_pack_fp8"(%activation_1_1_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s293, %weight_2_1_group2 = "atlas.virtual_restore"(%s292, %weight_2_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s294, %weight_handle_group2_2_1 = "atlas.virtual_mxu_load_weight"(%s293, %weight_2_1_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s295, %acc_0_2_1 = "atlas.virtual_mxu_accumulate"(%s294, %packed_0_1_group2, %weight_handle_group2_2_1, %acc_0_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s296, %acc_1_2_1 = "atlas.virtual_mxu_accumulate"(%s295, %packed_1_1_group2, %weight_handle_group2_2_1, %acc_1_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s297, %activation_0_2_group2 = "atlas.virtual_restore"(%s296, %activation_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_2_group2 = "atlas.virtual_pack_fp8"(%activation_0_2_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s298, %activation_1_2_group2 = "atlas.virtual_restore"(%s297, %activation_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_2_group2 = "atlas.virtual_pack_fp8"(%activation_1_2_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s299, %weight_2_2_group2 = "atlas.virtual_restore"(%s298, %weight_2_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s300, %weight_handle_group2_2_2 = "atlas.virtual_mxu_load_weight"(%s299, %weight_2_2_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s301, %acc_0_2_2 = "atlas.virtual_mxu_accumulate"(%s300, %packed_0_2_group2, %weight_handle_group2_2_2, %acc_0_2_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s302, %acc_1_2_2 = "atlas.virtual_mxu_accumulate"(%s301, %packed_1_2_group2, %weight_handle_group2_2_2, %acc_1_2_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s303, %activation_0_3_group2 = "atlas.virtual_restore"(%s302, %activation_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_3_group2 = "atlas.virtual_pack_fp8"(%activation_0_3_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s304, %activation_1_3_group2 = "atlas.virtual_restore"(%s303, %activation_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_3_group2 = "atlas.virtual_pack_fp8"(%activation_1_3_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s305, %weight_2_3_group2 = "atlas.virtual_restore"(%s304, %weight_2_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s306, %weight_handle_group2_2_3 = "atlas.virtual_mxu_load_weight"(%s305, %weight_2_3_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s307, %acc_0_2_3 = "atlas.virtual_mxu_accumulate"(%s306, %packed_0_3_group2, %weight_handle_group2_2_3, %acc_0_2_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s308, %acc_1_2_3 = "atlas.virtual_mxu_accumulate"(%s307, %packed_1_3_group2, %weight_handle_group2_2_3, %acc_1_2_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s309, %activation_0_4_group2 = "atlas.virtual_restore"(%s308, %activation_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_4_group2 = "atlas.virtual_pack_fp8"(%activation_0_4_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s310, %activation_1_4_group2 = "atlas.virtual_restore"(%s309, %activation_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_4_group2 = "atlas.virtual_pack_fp8"(%activation_1_4_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s311, %weight_2_4_group2 = "atlas.virtual_restore"(%s310, %weight_2_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s312, %weight_handle_group2_2_4 = "atlas.virtual_mxu_load_weight"(%s311, %weight_2_4_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s313, %acc_0_2_4 = "atlas.virtual_mxu_accumulate"(%s312, %packed_0_4_group2, %weight_handle_group2_2_4, %acc_0_2_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s314, %acc_1_2_4 = "atlas.virtual_mxu_accumulate"(%s313, %packed_1_4_group2, %weight_handle_group2_2_4, %acc_1_2_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s315, %activation_0_5_group2 = "atlas.virtual_restore"(%s314, %activation_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_5_group2 = "atlas.virtual_pack_fp8"(%activation_0_5_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s316, %activation_1_5_group2 = "atlas.virtual_restore"(%s315, %activation_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_5_group2 = "atlas.virtual_pack_fp8"(%activation_1_5_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s317, %weight_2_5_group2 = "atlas.virtual_restore"(%s316, %weight_2_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s318, %weight_handle_group2_2_5 = "atlas.virtual_mxu_load_weight"(%s317, %weight_2_5_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s319, %acc_0_2_5 = "atlas.virtual_mxu_accumulate"(%s318, %packed_0_5_group2, %weight_handle_group2_2_5, %acc_0_2_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s320, %acc_1_2_5 = "atlas.virtual_mxu_accumulate"(%s319, %packed_1_5_group2, %weight_handle_group2_2_5, %acc_1_2_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s321, %activation_0_6_group2 = "atlas.virtual_restore"(%s320, %activation_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_6_group2 = "atlas.virtual_pack_fp8"(%activation_0_6_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s322, %activation_1_6_group2 = "atlas.virtual_restore"(%s321, %activation_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_6_group2 = "atlas.virtual_pack_fp8"(%activation_1_6_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s323, %weight_2_6_group2 = "atlas.virtual_restore"(%s322, %weight_2_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s324, %weight_handle_group2_2_6 = "atlas.virtual_mxu_load_weight"(%s323, %weight_2_6_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s325, %acc_0_2_6 = "atlas.virtual_mxu_accumulate"(%s324, %packed_0_6_group2, %weight_handle_group2_2_6, %acc_0_2_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s326, %acc_1_2_6 = "atlas.virtual_mxu_accumulate"(%s325, %packed_1_6_group2, %weight_handle_group2_2_6, %acc_1_2_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s327, %activation_0_7_group2 = "atlas.virtual_restore"(%s326, %activation_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_7_group2 = "atlas.virtual_pack_fp8"(%activation_0_7_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s328, %activation_1_7_group2 = "atlas.virtual_restore"(%s327, %activation_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_7_group2 = "atlas.virtual_pack_fp8"(%activation_1_7_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s329, %weight_2_7_group2 = "atlas.virtual_restore"(%s328, %weight_2_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s330, %weight_handle_group2_2_7 = "atlas.virtual_mxu_load_weight"(%s329, %weight_2_7_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s331, %acc_0_2_7 = "atlas.virtual_mxu_accumulate"(%s330, %packed_0_7_group2, %weight_handle_group2_2_7, %acc_0_2_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s332, %acc_1_2_7 = "atlas.virtual_mxu_accumulate"(%s331, %packed_1_7_group2, %weight_handle_group2_2_7, %acc_1_2_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s333, %activation_0_8_group2 = "atlas.virtual_restore"(%s332, %activation_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_8_group2 = "atlas.virtual_pack_fp8"(%activation_0_8_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s334, %activation_1_8_group2 = "atlas.virtual_restore"(%s333, %activation_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_8_group2 = "atlas.virtual_pack_fp8"(%activation_1_8_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s335, %weight_2_8_group2 = "atlas.virtual_restore"(%s334, %weight_2_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s336, %weight_handle_group2_2_8 = "atlas.virtual_mxu_load_weight"(%s335, %weight_2_8_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s337, %acc_0_2_8 = "atlas.virtual_mxu_accumulate"(%s336, %packed_0_8_group2, %weight_handle_group2_2_8, %acc_0_2_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s338, %acc_1_2_8 = "atlas.virtual_mxu_accumulate"(%s337, %packed_1_8_group2, %weight_handle_group2_2_8, %acc_1_2_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s339, %activation_0_9_group2 = "atlas.virtual_restore"(%s338, %activation_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_9_group2 = "atlas.virtual_pack_fp8"(%activation_0_9_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s340, %activation_1_9_group2 = "atlas.virtual_restore"(%s339, %activation_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_9_group2 = "atlas.virtual_pack_fp8"(%activation_1_9_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s341, %weight_2_9_group2 = "atlas.virtual_restore"(%s340, %weight_2_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s342, %weight_handle_group2_2_9 = "atlas.virtual_mxu_load_weight"(%s341, %weight_2_9_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s343, %acc_0_2_9 = "atlas.virtual_mxu_accumulate"(%s342, %packed_0_9_group2, %weight_handle_group2_2_9, %acc_0_2_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s344, %acc_1_2_9 = "atlas.virtual_mxu_accumulate"(%s343, %packed_1_9_group2, %weight_handle_group2_2_9, %acc_1_2_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s345, %activation_0_10_group2 = "atlas.virtual_restore"(%s344, %activation_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_10_group2 = "atlas.virtual_pack_fp8"(%activation_0_10_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s346, %activation_1_10_group2 = "atlas.virtual_restore"(%s345, %activation_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_10_group2 = "atlas.virtual_pack_fp8"(%activation_1_10_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s347, %weight_2_10_group2 = "atlas.virtual_restore"(%s346, %weight_2_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s348, %weight_handle_group2_2_10 = "atlas.virtual_mxu_load_weight"(%s347, %weight_2_10_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s349, %acc_0_2_10 = "atlas.virtual_mxu_accumulate"(%s348, %packed_0_10_group2, %weight_handle_group2_2_10, %acc_0_2_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s350, %acc_1_2_10 = "atlas.virtual_mxu_accumulate"(%s349, %packed_1_10_group2, %weight_handle_group2_2_10, %acc_1_2_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s351, %activation_0_11_group2 = "atlas.virtual_restore"(%s350, %activation_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_11_group2 = "atlas.virtual_pack_fp8"(%activation_0_11_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s352, %activation_1_11_group2 = "atlas.virtual_restore"(%s351, %activation_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_11_group2 = "atlas.virtual_pack_fp8"(%activation_1_11_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s353, %weight_2_11_group2 = "atlas.virtual_restore"(%s352, %weight_2_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s354, %weight_handle_group2_2_11 = "atlas.virtual_mxu_load_weight"(%s353, %weight_2_11_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s355, %acc_0_2_11 = "atlas.virtual_mxu_accumulate"(%s354, %packed_0_11_group2, %weight_handle_group2_2_11, %acc_0_2_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s356, %acc_1_2_11 = "atlas.virtual_mxu_accumulate"(%s355, %packed_1_11_group2, %weight_handle_group2_2_11, %acc_1_2_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s357, %activation_0_12_group2 = "atlas.virtual_restore"(%s356, %activation_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_12_group2 = "atlas.virtual_pack_fp8"(%activation_0_12_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s358, %activation_1_12_group2 = "atlas.virtual_restore"(%s357, %activation_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_12_group2 = "atlas.virtual_pack_fp8"(%activation_1_12_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s359, %weight_2_12_group2 = "atlas.virtual_restore"(%s358, %weight_2_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s360, %weight_handle_group2_2_12 = "atlas.virtual_mxu_load_weight"(%s359, %weight_2_12_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s361, %acc_0_2_12 = "atlas.virtual_mxu_accumulate"(%s360, %packed_0_12_group2, %weight_handle_group2_2_12, %acc_0_2_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s362, %acc_1_2_12 = "atlas.virtual_mxu_accumulate"(%s361, %packed_1_12_group2, %weight_handle_group2_2_12, %acc_1_2_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s363, %activation_0_13_group2 = "atlas.virtual_restore"(%s362, %activation_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_13_group2 = "atlas.virtual_pack_fp8"(%activation_0_13_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s364, %activation_1_13_group2 = "atlas.virtual_restore"(%s363, %activation_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_13_group2 = "atlas.virtual_pack_fp8"(%activation_1_13_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s365, %weight_2_13_group2 = "atlas.virtual_restore"(%s364, %weight_2_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s366, %weight_handle_group2_2_13 = "atlas.virtual_mxu_load_weight"(%s365, %weight_2_13_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s367, %acc_0_2_13 = "atlas.virtual_mxu_accumulate"(%s366, %packed_0_13_group2, %weight_handle_group2_2_13, %acc_0_2_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s368, %acc_1_2_13 = "atlas.virtual_mxu_accumulate"(%s367, %packed_1_13_group2, %weight_handle_group2_2_13, %acc_1_2_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s369, %activation_0_14_group2 = "atlas.virtual_restore"(%s368, %activation_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_14_group2 = "atlas.virtual_pack_fp8"(%activation_0_14_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s370, %activation_1_14_group2 = "atlas.virtual_restore"(%s369, %activation_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_14_group2 = "atlas.virtual_pack_fp8"(%activation_1_14_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s371, %weight_2_14_group2 = "atlas.virtual_restore"(%s370, %weight_2_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s372, %weight_handle_group2_2_14 = "atlas.virtual_mxu_load_weight"(%s371, %weight_2_14_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s373, %acc_0_2_14 = "atlas.virtual_mxu_accumulate"(%s372, %packed_0_14_group2, %weight_handle_group2_2_14, %acc_0_2_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s374, %acc_1_2_14 = "atlas.virtual_mxu_accumulate"(%s373, %packed_1_14_group2, %weight_handle_group2_2_14, %acc_1_2_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s375, %activation_0_15_group2 = "atlas.virtual_restore"(%s374, %activation_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_15_group2 = "atlas.virtual_pack_fp8"(%activation_0_15_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s376, %activation_1_15_group2 = "atlas.virtual_restore"(%s375, %activation_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_15_group2 = "atlas.virtual_pack_fp8"(%activation_1_15_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s377, %weight_2_15_group2 = "atlas.virtual_restore"(%s376, %weight_2_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s378, %weight_handle_group2_2_15 = "atlas.virtual_mxu_load_weight"(%s377, %weight_2_15_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s379, %acc_0_2_15 = "atlas.virtual_mxu_accumulate"(%s378, %packed_0_15_group2, %weight_handle_group2_2_15, %acc_0_2_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s380, %acc_1_2_15 = "atlas.virtual_mxu_accumulate"(%s379, %packed_1_15_group2, %weight_handle_group2_2_15, %acc_1_2_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s381, %activation_0_16_group2 = "atlas.virtual_restore"(%s380, %activation_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_16_group2 = "atlas.virtual_pack_fp8"(%activation_0_16_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s382, %activation_1_16_group2 = "atlas.virtual_restore"(%s381, %activation_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_16_group2 = "atlas.virtual_pack_fp8"(%activation_1_16_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s383, %weight_2_16_group2 = "atlas.virtual_restore"(%s382, %weight_2_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s384, %weight_handle_group2_2_16 = "atlas.virtual_mxu_load_weight"(%s383, %weight_2_16_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s385, %acc_0_2_16 = "atlas.virtual_mxu_accumulate"(%s384, %packed_0_16_group2, %weight_handle_group2_2_16, %acc_0_2_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s386, %acc_1_2_16 = "atlas.virtual_mxu_accumulate"(%s385, %packed_1_16_group2, %weight_handle_group2_2_16, %acc_1_2_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s387, %activation_0_17_group2 = "atlas.virtual_restore"(%s386, %activation_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_17_group2 = "atlas.virtual_pack_fp8"(%activation_0_17_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s388, %activation_1_17_group2 = "atlas.virtual_restore"(%s387, %activation_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_17_group2 = "atlas.virtual_pack_fp8"(%activation_1_17_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s389, %weight_2_17_group2 = "atlas.virtual_restore"(%s388, %weight_2_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s390, %weight_handle_group2_2_17 = "atlas.virtual_mxu_load_weight"(%s389, %weight_2_17_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s391, %acc_0_2_17 = "atlas.virtual_mxu_accumulate"(%s390, %packed_0_17_group2, %weight_handle_group2_2_17, %acc_0_2_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s392, %acc_1_2_17 = "atlas.virtual_mxu_accumulate"(%s391, %packed_1_17_group2, %weight_handle_group2_2_17, %acc_1_2_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s393, %activation_0_18_group2 = "atlas.virtual_restore"(%s392, %activation_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_18_group2 = "atlas.virtual_pack_fp8"(%activation_0_18_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s394, %activation_1_18_group2 = "atlas.virtual_restore"(%s393, %activation_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_18_group2 = "atlas.virtual_pack_fp8"(%activation_1_18_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s395, %weight_2_18_group2 = "atlas.virtual_restore"(%s394, %weight_2_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s396, %weight_handle_group2_2_18 = "atlas.virtual_mxu_load_weight"(%s395, %weight_2_18_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s397, %acc_0_2_18 = "atlas.virtual_mxu_accumulate"(%s396, %packed_0_18_group2, %weight_handle_group2_2_18, %acc_0_2_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s398, %acc_1_2_18 = "atlas.virtual_mxu_accumulate"(%s397, %packed_1_18_group2, %weight_handle_group2_2_18, %acc_1_2_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s399, %activation_0_19_group2 = "atlas.virtual_restore"(%s398, %activation_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_19_group2 = "atlas.virtual_pack_fp8"(%activation_0_19_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s400, %activation_1_19_group2 = "atlas.virtual_restore"(%s399, %activation_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_19_group2 = "atlas.virtual_pack_fp8"(%activation_1_19_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s401, %weight_2_19_group2 = "atlas.virtual_restore"(%s400, %weight_2_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s402, %weight_handle_group2_2_19 = "atlas.virtual_mxu_load_weight"(%s401, %weight_2_19_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s403, %acc_0_2_19 = "atlas.virtual_mxu_accumulate"(%s402, %packed_0_19_group2, %weight_handle_group2_2_19, %acc_0_2_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s404, %acc_1_2_19 = "atlas.virtual_mxu_accumulate"(%s403, %packed_1_19_group2, %weight_handle_group2_2_19, %acc_1_2_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s405, %activation_0_20_group2 = "atlas.virtual_restore"(%s404, %activation_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_20_group2 = "atlas.virtual_pack_fp8"(%activation_0_20_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s406, %activation_1_20_group2 = "atlas.virtual_restore"(%s405, %activation_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_20_group2 = "atlas.virtual_pack_fp8"(%activation_1_20_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s407, %weight_2_20_group2 = "atlas.virtual_restore"(%s406, %weight_2_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s408, %weight_handle_group2_2_20 = "atlas.virtual_mxu_load_weight"(%s407, %weight_2_20_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s409, %acc_0_2_20 = "atlas.virtual_mxu_accumulate"(%s408, %packed_0_20_group2, %weight_handle_group2_2_20, %acc_0_2_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s410, %acc_1_2_20 = "atlas.virtual_mxu_accumulate"(%s409, %packed_1_20_group2, %weight_handle_group2_2_20, %acc_1_2_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s411, %activation_0_21_group2 = "atlas.virtual_restore"(%s410, %activation_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_21_group2 = "atlas.virtual_pack_fp8"(%activation_0_21_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s412, %activation_1_21_group2 = "atlas.virtual_restore"(%s411, %activation_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_21_group2 = "atlas.virtual_pack_fp8"(%activation_1_21_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s413, %weight_2_21_group2 = "atlas.virtual_restore"(%s412, %weight_2_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s414, %weight_handle_group2_2_21 = "atlas.virtual_mxu_load_weight"(%s413, %weight_2_21_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s415, %acc_0_2_21 = "atlas.virtual_mxu_accumulate"(%s414, %packed_0_21_group2, %weight_handle_group2_2_21, %acc_0_2_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s416, %acc_1_2_21 = "atlas.virtual_mxu_accumulate"(%s415, %packed_1_21_group2, %weight_handle_group2_2_21, %acc_1_2_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s417, %activation_0_22_group2 = "atlas.virtual_restore"(%s416, %activation_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_22_group2 = "atlas.virtual_pack_fp8"(%activation_0_22_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s418, %activation_1_22_group2 = "atlas.virtual_restore"(%s417, %activation_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_22_group2 = "atlas.virtual_pack_fp8"(%activation_1_22_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s419, %weight_2_22_group2 = "atlas.virtual_restore"(%s418, %weight_2_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s420, %weight_handle_group2_2_22 = "atlas.virtual_mxu_load_weight"(%s419, %weight_2_22_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s421, %acc_0_2_22 = "atlas.virtual_mxu_accumulate"(%s420, %packed_0_22_group2, %weight_handle_group2_2_22, %acc_0_2_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s422, %acc_1_2_22 = "atlas.virtual_mxu_accumulate"(%s421, %packed_1_22_group2, %weight_handle_group2_2_22, %acc_1_2_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %scale_0_group2 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s423, %raw_result_0_2 = "atlas.virtual_mxu_readout_bf16"(%s422, %acc_0_2_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_2 = "atlas.virtual_vpu_binary"(%raw_result_0_2, %scale_0_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s424 = "atlas.virtual_save"(%s423, %gate_output_0_2_slot, %gate_output_0_2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %scale_1_group2 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s425, %raw_result_1_2 = "atlas.virtual_mxu_readout_bf16"(%s424, %acc_1_2_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_2 = "atlas.virtual_vpu_binary"(%raw_result_1_2, %scale_1_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s426 = "atlas.virtual_save"(%s425, %gate_output_1_2_slot, %gate_output_1_2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s427, %activation_0_0_group3 = "atlas.virtual_restore"(%s426, %activation_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_0_group3 = "atlas.virtual_pack_fp8"(%activation_0_0_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s428, %activation_1_0_group3 = "atlas.virtual_restore"(%s427, %activation_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_0_group3 = "atlas.virtual_pack_fp8"(%activation_1_0_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s429, %weight_3_0_group3 = "atlas.virtual_restore"(%s428, %weight_3_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s430, %weight_handle_group3_3_0 = "atlas.virtual_mxu_load_weight"(%s429, %weight_3_0_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s431, %acc_0_3_0 = "atlas.virtual_mxu_reset"(%s430, %packed_0_0_group3, %weight_handle_group3_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s432, %acc_1_3_0 = "atlas.virtual_mxu_reset"(%s431, %packed_1_0_group3, %weight_handle_group3_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s433, %activation_0_1_group3 = "atlas.virtual_restore"(%s432, %activation_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_1_group3 = "atlas.virtual_pack_fp8"(%activation_0_1_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s434, %activation_1_1_group3 = "atlas.virtual_restore"(%s433, %activation_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_1_group3 = "atlas.virtual_pack_fp8"(%activation_1_1_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s435, %weight_3_1_group3 = "atlas.virtual_restore"(%s434, %weight_3_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s436, %weight_handle_group3_3_1 = "atlas.virtual_mxu_load_weight"(%s435, %weight_3_1_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s437, %acc_0_3_1 = "atlas.virtual_mxu_accumulate"(%s436, %packed_0_1_group3, %weight_handle_group3_3_1, %acc_0_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s438, %acc_1_3_1 = "atlas.virtual_mxu_accumulate"(%s437, %packed_1_1_group3, %weight_handle_group3_3_1, %acc_1_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s439, %activation_0_2_group3 = "atlas.virtual_restore"(%s438, %activation_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_2_group3 = "atlas.virtual_pack_fp8"(%activation_0_2_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s440, %activation_1_2_group3 = "atlas.virtual_restore"(%s439, %activation_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_2_group3 = "atlas.virtual_pack_fp8"(%activation_1_2_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s441, %weight_3_2_group3 = "atlas.virtual_restore"(%s440, %weight_3_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s442, %weight_handle_group3_3_2 = "atlas.virtual_mxu_load_weight"(%s441, %weight_3_2_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s443, %acc_0_3_2 = "atlas.virtual_mxu_accumulate"(%s442, %packed_0_2_group3, %weight_handle_group3_3_2, %acc_0_3_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s444, %acc_1_3_2 = "atlas.virtual_mxu_accumulate"(%s443, %packed_1_2_group3, %weight_handle_group3_3_2, %acc_1_3_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s445, %activation_0_3_group3 = "atlas.virtual_restore"(%s444, %activation_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_3_group3 = "atlas.virtual_pack_fp8"(%activation_0_3_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s446, %activation_1_3_group3 = "atlas.virtual_restore"(%s445, %activation_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_3_group3 = "atlas.virtual_pack_fp8"(%activation_1_3_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s447, %weight_3_3_group3 = "atlas.virtual_restore"(%s446, %weight_3_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s448, %weight_handle_group3_3_3 = "atlas.virtual_mxu_load_weight"(%s447, %weight_3_3_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s449, %acc_0_3_3 = "atlas.virtual_mxu_accumulate"(%s448, %packed_0_3_group3, %weight_handle_group3_3_3, %acc_0_3_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s450, %acc_1_3_3 = "atlas.virtual_mxu_accumulate"(%s449, %packed_1_3_group3, %weight_handle_group3_3_3, %acc_1_3_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s451, %activation_0_4_group3 = "atlas.virtual_restore"(%s450, %activation_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_4_group3 = "atlas.virtual_pack_fp8"(%activation_0_4_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s452, %activation_1_4_group3 = "atlas.virtual_restore"(%s451, %activation_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_4_group3 = "atlas.virtual_pack_fp8"(%activation_1_4_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s453, %weight_3_4_group3 = "atlas.virtual_restore"(%s452, %weight_3_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s454, %weight_handle_group3_3_4 = "atlas.virtual_mxu_load_weight"(%s453, %weight_3_4_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s455, %acc_0_3_4 = "atlas.virtual_mxu_accumulate"(%s454, %packed_0_4_group3, %weight_handle_group3_3_4, %acc_0_3_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s456, %acc_1_3_4 = "atlas.virtual_mxu_accumulate"(%s455, %packed_1_4_group3, %weight_handle_group3_3_4, %acc_1_3_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s457, %activation_0_5_group3 = "atlas.virtual_restore"(%s456, %activation_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_5_group3 = "atlas.virtual_pack_fp8"(%activation_0_5_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s458, %activation_1_5_group3 = "atlas.virtual_restore"(%s457, %activation_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_5_group3 = "atlas.virtual_pack_fp8"(%activation_1_5_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s459, %weight_3_5_group3 = "atlas.virtual_restore"(%s458, %weight_3_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s460, %weight_handle_group3_3_5 = "atlas.virtual_mxu_load_weight"(%s459, %weight_3_5_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s461, %acc_0_3_5 = "atlas.virtual_mxu_accumulate"(%s460, %packed_0_5_group3, %weight_handle_group3_3_5, %acc_0_3_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s462, %acc_1_3_5 = "atlas.virtual_mxu_accumulate"(%s461, %packed_1_5_group3, %weight_handle_group3_3_5, %acc_1_3_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s463, %activation_0_6_group3 = "atlas.virtual_restore"(%s462, %activation_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_6_group3 = "atlas.virtual_pack_fp8"(%activation_0_6_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s464, %activation_1_6_group3 = "atlas.virtual_restore"(%s463, %activation_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_6_group3 = "atlas.virtual_pack_fp8"(%activation_1_6_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s465, %weight_3_6_group3 = "atlas.virtual_restore"(%s464, %weight_3_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s466, %weight_handle_group3_3_6 = "atlas.virtual_mxu_load_weight"(%s465, %weight_3_6_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s467, %acc_0_3_6 = "atlas.virtual_mxu_accumulate"(%s466, %packed_0_6_group3, %weight_handle_group3_3_6, %acc_0_3_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s468, %acc_1_3_6 = "atlas.virtual_mxu_accumulate"(%s467, %packed_1_6_group3, %weight_handle_group3_3_6, %acc_1_3_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s469, %activation_0_7_group3 = "atlas.virtual_restore"(%s468, %activation_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_7_group3 = "atlas.virtual_pack_fp8"(%activation_0_7_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s470, %activation_1_7_group3 = "atlas.virtual_restore"(%s469, %activation_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_7_group3 = "atlas.virtual_pack_fp8"(%activation_1_7_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s471, %weight_3_7_group3 = "atlas.virtual_restore"(%s470, %weight_3_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s472, %weight_handle_group3_3_7 = "atlas.virtual_mxu_load_weight"(%s471, %weight_3_7_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s473, %acc_0_3_7 = "atlas.virtual_mxu_accumulate"(%s472, %packed_0_7_group3, %weight_handle_group3_3_7, %acc_0_3_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s474, %acc_1_3_7 = "atlas.virtual_mxu_accumulate"(%s473, %packed_1_7_group3, %weight_handle_group3_3_7, %acc_1_3_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s475, %activation_0_8_group3 = "atlas.virtual_restore"(%s474, %activation_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_8_group3 = "atlas.virtual_pack_fp8"(%activation_0_8_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s476, %activation_1_8_group3 = "atlas.virtual_restore"(%s475, %activation_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_8_group3 = "atlas.virtual_pack_fp8"(%activation_1_8_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s477, %weight_3_8_group3 = "atlas.virtual_restore"(%s476, %weight_3_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s478, %weight_handle_group3_3_8 = "atlas.virtual_mxu_load_weight"(%s477, %weight_3_8_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s479, %acc_0_3_8 = "atlas.virtual_mxu_accumulate"(%s478, %packed_0_8_group3, %weight_handle_group3_3_8, %acc_0_3_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s480, %acc_1_3_8 = "atlas.virtual_mxu_accumulate"(%s479, %packed_1_8_group3, %weight_handle_group3_3_8, %acc_1_3_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s481, %activation_0_9_group3 = "atlas.virtual_restore"(%s480, %activation_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_9_group3 = "atlas.virtual_pack_fp8"(%activation_0_9_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s482, %activation_1_9_group3 = "atlas.virtual_restore"(%s481, %activation_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_9_group3 = "atlas.virtual_pack_fp8"(%activation_1_9_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s483, %weight_3_9_group3 = "atlas.virtual_restore"(%s482, %weight_3_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s484, %weight_handle_group3_3_9 = "atlas.virtual_mxu_load_weight"(%s483, %weight_3_9_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s485, %acc_0_3_9 = "atlas.virtual_mxu_accumulate"(%s484, %packed_0_9_group3, %weight_handle_group3_3_9, %acc_0_3_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s486, %acc_1_3_9 = "atlas.virtual_mxu_accumulate"(%s485, %packed_1_9_group3, %weight_handle_group3_3_9, %acc_1_3_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s487, %activation_0_10_group3 = "atlas.virtual_restore"(%s486, %activation_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_10_group3 = "atlas.virtual_pack_fp8"(%activation_0_10_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s488, %activation_1_10_group3 = "atlas.virtual_restore"(%s487, %activation_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_10_group3 = "atlas.virtual_pack_fp8"(%activation_1_10_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s489, %weight_3_10_group3 = "atlas.virtual_restore"(%s488, %weight_3_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s490, %weight_handle_group3_3_10 = "atlas.virtual_mxu_load_weight"(%s489, %weight_3_10_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s491, %acc_0_3_10 = "atlas.virtual_mxu_accumulate"(%s490, %packed_0_10_group3, %weight_handle_group3_3_10, %acc_0_3_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s492, %acc_1_3_10 = "atlas.virtual_mxu_accumulate"(%s491, %packed_1_10_group3, %weight_handle_group3_3_10, %acc_1_3_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s493, %activation_0_11_group3 = "atlas.virtual_restore"(%s492, %activation_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_11_group3 = "atlas.virtual_pack_fp8"(%activation_0_11_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s494, %activation_1_11_group3 = "atlas.virtual_restore"(%s493, %activation_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_11_group3 = "atlas.virtual_pack_fp8"(%activation_1_11_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s495, %weight_3_11_group3 = "atlas.virtual_restore"(%s494, %weight_3_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s496, %weight_handle_group3_3_11 = "atlas.virtual_mxu_load_weight"(%s495, %weight_3_11_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s497, %acc_0_3_11 = "atlas.virtual_mxu_accumulate"(%s496, %packed_0_11_group3, %weight_handle_group3_3_11, %acc_0_3_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s498, %acc_1_3_11 = "atlas.virtual_mxu_accumulate"(%s497, %packed_1_11_group3, %weight_handle_group3_3_11, %acc_1_3_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s499, %activation_0_12_group3 = "atlas.virtual_restore"(%s498, %activation_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_12_group3 = "atlas.virtual_pack_fp8"(%activation_0_12_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s500, %activation_1_12_group3 = "atlas.virtual_restore"(%s499, %activation_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_12_group3 = "atlas.virtual_pack_fp8"(%activation_1_12_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s501, %weight_3_12_group3 = "atlas.virtual_restore"(%s500, %weight_3_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s502, %weight_handle_group3_3_12 = "atlas.virtual_mxu_load_weight"(%s501, %weight_3_12_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s503, %acc_0_3_12 = "atlas.virtual_mxu_accumulate"(%s502, %packed_0_12_group3, %weight_handle_group3_3_12, %acc_0_3_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s504, %acc_1_3_12 = "atlas.virtual_mxu_accumulate"(%s503, %packed_1_12_group3, %weight_handle_group3_3_12, %acc_1_3_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s505, %activation_0_13_group3 = "atlas.virtual_restore"(%s504, %activation_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_13_group3 = "atlas.virtual_pack_fp8"(%activation_0_13_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s506, %activation_1_13_group3 = "atlas.virtual_restore"(%s505, %activation_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_13_group3 = "atlas.virtual_pack_fp8"(%activation_1_13_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s507, %weight_3_13_group3 = "atlas.virtual_restore"(%s506, %weight_3_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s508, %weight_handle_group3_3_13 = "atlas.virtual_mxu_load_weight"(%s507, %weight_3_13_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s509, %acc_0_3_13 = "atlas.virtual_mxu_accumulate"(%s508, %packed_0_13_group3, %weight_handle_group3_3_13, %acc_0_3_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s510, %acc_1_3_13 = "atlas.virtual_mxu_accumulate"(%s509, %packed_1_13_group3, %weight_handle_group3_3_13, %acc_1_3_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s511, %activation_0_14_group3 = "atlas.virtual_restore"(%s510, %activation_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_14_group3 = "atlas.virtual_pack_fp8"(%activation_0_14_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s512, %activation_1_14_group3 = "atlas.virtual_restore"(%s511, %activation_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_14_group3 = "atlas.virtual_pack_fp8"(%activation_1_14_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s513, %weight_3_14_group3 = "atlas.virtual_restore"(%s512, %weight_3_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s514, %weight_handle_group3_3_14 = "atlas.virtual_mxu_load_weight"(%s513, %weight_3_14_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s515, %acc_0_3_14 = "atlas.virtual_mxu_accumulate"(%s514, %packed_0_14_group3, %weight_handle_group3_3_14, %acc_0_3_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s516, %acc_1_3_14 = "atlas.virtual_mxu_accumulate"(%s515, %packed_1_14_group3, %weight_handle_group3_3_14, %acc_1_3_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s517, %activation_0_15_group3 = "atlas.virtual_restore"(%s516, %activation_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_15_group3 = "atlas.virtual_pack_fp8"(%activation_0_15_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s518, %activation_1_15_group3 = "atlas.virtual_restore"(%s517, %activation_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_15_group3 = "atlas.virtual_pack_fp8"(%activation_1_15_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s519, %weight_3_15_group3 = "atlas.virtual_restore"(%s518, %weight_3_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s520, %weight_handle_group3_3_15 = "atlas.virtual_mxu_load_weight"(%s519, %weight_3_15_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s521, %acc_0_3_15 = "atlas.virtual_mxu_accumulate"(%s520, %packed_0_15_group3, %weight_handle_group3_3_15, %acc_0_3_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s522, %acc_1_3_15 = "atlas.virtual_mxu_accumulate"(%s521, %packed_1_15_group3, %weight_handle_group3_3_15, %acc_1_3_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s523, %activation_0_16_group3 = "atlas.virtual_restore"(%s522, %activation_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_16_group3 = "atlas.virtual_pack_fp8"(%activation_0_16_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s524, %activation_1_16_group3 = "atlas.virtual_restore"(%s523, %activation_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_16_group3 = "atlas.virtual_pack_fp8"(%activation_1_16_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s525, %weight_3_16_group3 = "atlas.virtual_restore"(%s524, %weight_3_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s526, %weight_handle_group3_3_16 = "atlas.virtual_mxu_load_weight"(%s525, %weight_3_16_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s527, %acc_0_3_16 = "atlas.virtual_mxu_accumulate"(%s526, %packed_0_16_group3, %weight_handle_group3_3_16, %acc_0_3_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s528, %acc_1_3_16 = "atlas.virtual_mxu_accumulate"(%s527, %packed_1_16_group3, %weight_handle_group3_3_16, %acc_1_3_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s529, %activation_0_17_group3 = "atlas.virtual_restore"(%s528, %activation_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_17_group3 = "atlas.virtual_pack_fp8"(%activation_0_17_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s530, %activation_1_17_group3 = "atlas.virtual_restore"(%s529, %activation_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_17_group3 = "atlas.virtual_pack_fp8"(%activation_1_17_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s531, %weight_3_17_group3 = "atlas.virtual_restore"(%s530, %weight_3_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s532, %weight_handle_group3_3_17 = "atlas.virtual_mxu_load_weight"(%s531, %weight_3_17_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s533, %acc_0_3_17 = "atlas.virtual_mxu_accumulate"(%s532, %packed_0_17_group3, %weight_handle_group3_3_17, %acc_0_3_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s534, %acc_1_3_17 = "atlas.virtual_mxu_accumulate"(%s533, %packed_1_17_group3, %weight_handle_group3_3_17, %acc_1_3_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s535, %activation_0_18_group3 = "atlas.virtual_restore"(%s534, %activation_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_18_group3 = "atlas.virtual_pack_fp8"(%activation_0_18_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s536, %activation_1_18_group3 = "atlas.virtual_restore"(%s535, %activation_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_18_group3 = "atlas.virtual_pack_fp8"(%activation_1_18_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s537, %weight_3_18_group3 = "atlas.virtual_restore"(%s536, %weight_3_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s538, %weight_handle_group3_3_18 = "atlas.virtual_mxu_load_weight"(%s537, %weight_3_18_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s539, %acc_0_3_18 = "atlas.virtual_mxu_accumulate"(%s538, %packed_0_18_group3, %weight_handle_group3_3_18, %acc_0_3_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s540, %acc_1_3_18 = "atlas.virtual_mxu_accumulate"(%s539, %packed_1_18_group3, %weight_handle_group3_3_18, %acc_1_3_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s541, %activation_0_19_group3 = "atlas.virtual_restore"(%s540, %activation_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_19_group3 = "atlas.virtual_pack_fp8"(%activation_0_19_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s542, %activation_1_19_group3 = "atlas.virtual_restore"(%s541, %activation_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_19_group3 = "atlas.virtual_pack_fp8"(%activation_1_19_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s543, %weight_3_19_group3 = "atlas.virtual_restore"(%s542, %weight_3_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s544, %weight_handle_group3_3_19 = "atlas.virtual_mxu_load_weight"(%s543, %weight_3_19_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s545, %acc_0_3_19 = "atlas.virtual_mxu_accumulate"(%s544, %packed_0_19_group3, %weight_handle_group3_3_19, %acc_0_3_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s546, %acc_1_3_19 = "atlas.virtual_mxu_accumulate"(%s545, %packed_1_19_group3, %weight_handle_group3_3_19, %acc_1_3_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s547, %activation_0_20_group3 = "atlas.virtual_restore"(%s546, %activation_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_20_group3 = "atlas.virtual_pack_fp8"(%activation_0_20_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s548, %activation_1_20_group3 = "atlas.virtual_restore"(%s547, %activation_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_20_group3 = "atlas.virtual_pack_fp8"(%activation_1_20_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s549, %weight_3_20_group3 = "atlas.virtual_restore"(%s548, %weight_3_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s550, %weight_handle_group3_3_20 = "atlas.virtual_mxu_load_weight"(%s549, %weight_3_20_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s551, %acc_0_3_20 = "atlas.virtual_mxu_accumulate"(%s550, %packed_0_20_group3, %weight_handle_group3_3_20, %acc_0_3_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s552, %acc_1_3_20 = "atlas.virtual_mxu_accumulate"(%s551, %packed_1_20_group3, %weight_handle_group3_3_20, %acc_1_3_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s553, %activation_0_21_group3 = "atlas.virtual_restore"(%s552, %activation_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_21_group3 = "atlas.virtual_pack_fp8"(%activation_0_21_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s554, %activation_1_21_group3 = "atlas.virtual_restore"(%s553, %activation_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_21_group3 = "atlas.virtual_pack_fp8"(%activation_1_21_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s555, %weight_3_21_group3 = "atlas.virtual_restore"(%s554, %weight_3_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s556, %weight_handle_group3_3_21 = "atlas.virtual_mxu_load_weight"(%s555, %weight_3_21_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s557, %acc_0_3_21 = "atlas.virtual_mxu_accumulate"(%s556, %packed_0_21_group3, %weight_handle_group3_3_21, %acc_0_3_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s558, %acc_1_3_21 = "atlas.virtual_mxu_accumulate"(%s557, %packed_1_21_group3, %weight_handle_group3_3_21, %acc_1_3_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s559, %activation_0_22_group3 = "atlas.virtual_restore"(%s558, %activation_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_22_group3 = "atlas.virtual_pack_fp8"(%activation_0_22_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s560, %activation_1_22_group3 = "atlas.virtual_restore"(%s559, %activation_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_22_group3 = "atlas.virtual_pack_fp8"(%activation_1_22_group3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s561, %weight_3_22_group3 = "atlas.virtual_restore"(%s560, %weight_3_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s562, %weight_handle_group3_3_22 = "atlas.virtual_mxu_load_weight"(%s561, %weight_3_22_group3) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s563, %acc_0_3_22 = "atlas.virtual_mxu_accumulate"(%s562, %packed_0_22_group3, %weight_handle_group3_3_22, %acc_0_3_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s564, %acc_1_3_22 = "atlas.virtual_mxu_accumulate"(%s563, %packed_1_22_group3, %weight_handle_group3_3_22, %acc_1_3_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %scale_0_group3 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s565, %raw_result_0_3 = "atlas.virtual_mxu_readout_bf16"(%s564, %acc_0_3_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_3 = "atlas.virtual_vpu_binary"(%raw_result_0_3, %scale_0_group3) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s566 = "atlas.virtual_save"(%s565, %gate_output_0_3_slot, %gate_output_0_3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %scale_1_group3 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s567, %raw_result_1_3 = "atlas.virtual_mxu_readout_bf16"(%s566, %acc_1_3_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_3 = "atlas.virtual_vpu_binary"(%raw_result_1_3, %scale_1_group3) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s568 = "atlas.virtual_save"(%s567, %gate_output_1_3_slot, %gate_output_1_3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s568 : !atlas.virtual_state
  }
}
