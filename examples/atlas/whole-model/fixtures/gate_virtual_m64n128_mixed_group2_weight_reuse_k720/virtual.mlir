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
    %s7, %weight_1_0_group0 = "atlas.virtual_restore"(%s6, %weight_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s8, %weight_handle_group0_1_0 = "atlas.virtual_mxu_load_weight"(%s7, %weight_1_0_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s9, %acc_0_1_0 = "atlas.virtual_mxu_reset"(%s8, %packed_0_0, %weight_handle_group0_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s10, %acc_1_1_0 = "atlas.virtual_mxu_reset"(%s9, %packed_1_0, %weight_handle_group0_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s11, %activation_0_1 = "atlas.virtual_restore"(%s10, %activation_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_1 = "atlas.virtual_pack_fp8"(%activation_0_1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s12, %activation_1_1 = "atlas.virtual_restore"(%s11, %activation_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_1 = "atlas.virtual_pack_fp8"(%activation_1_1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s13, %weight_0_1_group0 = "atlas.virtual_restore"(%s12, %weight_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s14, %weight_handle_group0_0_1 = "atlas.virtual_mxu_load_weight"(%s13, %weight_0_1_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s15, %acc_0_0_1 = "atlas.virtual_mxu_accumulate"(%s14, %packed_0_1, %weight_handle_group0_0_1, %acc_0_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s16, %acc_1_0_1 = "atlas.virtual_mxu_accumulate"(%s15, %packed_1_1, %weight_handle_group0_0_1, %acc_1_0_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s17, %weight_1_1_group0 = "atlas.virtual_restore"(%s16, %weight_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s18, %weight_handle_group0_1_1 = "atlas.virtual_mxu_load_weight"(%s17, %weight_1_1_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s19, %acc_0_1_1 = "atlas.virtual_mxu_accumulate"(%s18, %packed_0_1, %weight_handle_group0_1_1, %acc_0_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s20, %acc_1_1_1 = "atlas.virtual_mxu_accumulate"(%s19, %packed_1_1, %weight_handle_group0_1_1, %acc_1_1_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s21, %activation_0_2 = "atlas.virtual_restore"(%s20, %activation_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_2 = "atlas.virtual_pack_fp8"(%activation_0_2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s22, %activation_1_2 = "atlas.virtual_restore"(%s21, %activation_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_2 = "atlas.virtual_pack_fp8"(%activation_1_2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s23, %weight_0_2_group0 = "atlas.virtual_restore"(%s22, %weight_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s24, %weight_handle_group0_0_2 = "atlas.virtual_mxu_load_weight"(%s23, %weight_0_2_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s25, %acc_0_0_2 = "atlas.virtual_mxu_accumulate"(%s24, %packed_0_2, %weight_handle_group0_0_2, %acc_0_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s26, %acc_1_0_2 = "atlas.virtual_mxu_accumulate"(%s25, %packed_1_2, %weight_handle_group0_0_2, %acc_1_0_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s27, %weight_1_2_group0 = "atlas.virtual_restore"(%s26, %weight_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s28, %weight_handle_group0_1_2 = "atlas.virtual_mxu_load_weight"(%s27, %weight_1_2_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s29, %acc_0_1_2 = "atlas.virtual_mxu_accumulate"(%s28, %packed_0_2, %weight_handle_group0_1_2, %acc_0_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s30, %acc_1_1_2 = "atlas.virtual_mxu_accumulate"(%s29, %packed_1_2, %weight_handle_group0_1_2, %acc_1_1_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s31, %activation_0_3 = "atlas.virtual_restore"(%s30, %activation_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_3 = "atlas.virtual_pack_fp8"(%activation_0_3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s32, %activation_1_3 = "atlas.virtual_restore"(%s31, %activation_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_3 = "atlas.virtual_pack_fp8"(%activation_1_3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s33, %weight_0_3_group0 = "atlas.virtual_restore"(%s32, %weight_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s34, %weight_handle_group0_0_3 = "atlas.virtual_mxu_load_weight"(%s33, %weight_0_3_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s35, %acc_0_0_3 = "atlas.virtual_mxu_accumulate"(%s34, %packed_0_3, %weight_handle_group0_0_3, %acc_0_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s36, %acc_1_0_3 = "atlas.virtual_mxu_accumulate"(%s35, %packed_1_3, %weight_handle_group0_0_3, %acc_1_0_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s37, %weight_1_3_group0 = "atlas.virtual_restore"(%s36, %weight_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s38, %weight_handle_group0_1_3 = "atlas.virtual_mxu_load_weight"(%s37, %weight_1_3_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s39, %acc_0_1_3 = "atlas.virtual_mxu_accumulate"(%s38, %packed_0_3, %weight_handle_group0_1_3, %acc_0_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s40, %acc_1_1_3 = "atlas.virtual_mxu_accumulate"(%s39, %packed_1_3, %weight_handle_group0_1_3, %acc_1_1_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s41, %activation_0_4 = "atlas.virtual_restore"(%s40, %activation_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_4 = "atlas.virtual_pack_fp8"(%activation_0_4) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s42, %activation_1_4 = "atlas.virtual_restore"(%s41, %activation_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_4 = "atlas.virtual_pack_fp8"(%activation_1_4) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s43, %weight_0_4_group0 = "atlas.virtual_restore"(%s42, %weight_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s44, %weight_handle_group0_0_4 = "atlas.virtual_mxu_load_weight"(%s43, %weight_0_4_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s45, %acc_0_0_4 = "atlas.virtual_mxu_accumulate"(%s44, %packed_0_4, %weight_handle_group0_0_4, %acc_0_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s46, %acc_1_0_4 = "atlas.virtual_mxu_accumulate"(%s45, %packed_1_4, %weight_handle_group0_0_4, %acc_1_0_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s47, %weight_1_4_group0 = "atlas.virtual_restore"(%s46, %weight_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s48, %weight_handle_group0_1_4 = "atlas.virtual_mxu_load_weight"(%s47, %weight_1_4_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s49, %acc_0_1_4 = "atlas.virtual_mxu_accumulate"(%s48, %packed_0_4, %weight_handle_group0_1_4, %acc_0_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s50, %acc_1_1_4 = "atlas.virtual_mxu_accumulate"(%s49, %packed_1_4, %weight_handle_group0_1_4, %acc_1_1_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s51, %activation_0_5 = "atlas.virtual_restore"(%s50, %activation_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_5 = "atlas.virtual_pack_fp8"(%activation_0_5) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s52, %activation_1_5 = "atlas.virtual_restore"(%s51, %activation_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_5 = "atlas.virtual_pack_fp8"(%activation_1_5) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s53, %weight_0_5_group0 = "atlas.virtual_restore"(%s52, %weight_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s54, %weight_handle_group0_0_5 = "atlas.virtual_mxu_load_weight"(%s53, %weight_0_5_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s55, %acc_0_0_5 = "atlas.virtual_mxu_accumulate"(%s54, %packed_0_5, %weight_handle_group0_0_5, %acc_0_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s56, %acc_1_0_5 = "atlas.virtual_mxu_accumulate"(%s55, %packed_1_5, %weight_handle_group0_0_5, %acc_1_0_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s57, %weight_1_5_group0 = "atlas.virtual_restore"(%s56, %weight_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s58, %weight_handle_group0_1_5 = "atlas.virtual_mxu_load_weight"(%s57, %weight_1_5_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s59, %acc_0_1_5 = "atlas.virtual_mxu_accumulate"(%s58, %packed_0_5, %weight_handle_group0_1_5, %acc_0_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s60, %acc_1_1_5 = "atlas.virtual_mxu_accumulate"(%s59, %packed_1_5, %weight_handle_group0_1_5, %acc_1_1_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s61, %activation_0_6 = "atlas.virtual_restore"(%s60, %activation_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_6 = "atlas.virtual_pack_fp8"(%activation_0_6) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s62, %activation_1_6 = "atlas.virtual_restore"(%s61, %activation_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_6 = "atlas.virtual_pack_fp8"(%activation_1_6) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s63, %weight_0_6_group0 = "atlas.virtual_restore"(%s62, %weight_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s64, %weight_handle_group0_0_6 = "atlas.virtual_mxu_load_weight"(%s63, %weight_0_6_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s65, %acc_0_0_6 = "atlas.virtual_mxu_accumulate"(%s64, %packed_0_6, %weight_handle_group0_0_6, %acc_0_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s66, %acc_1_0_6 = "atlas.virtual_mxu_accumulate"(%s65, %packed_1_6, %weight_handle_group0_0_6, %acc_1_0_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s67, %weight_1_6_group0 = "atlas.virtual_restore"(%s66, %weight_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s68, %weight_handle_group0_1_6 = "atlas.virtual_mxu_load_weight"(%s67, %weight_1_6_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s69, %acc_0_1_6 = "atlas.virtual_mxu_accumulate"(%s68, %packed_0_6, %weight_handle_group0_1_6, %acc_0_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s70, %acc_1_1_6 = "atlas.virtual_mxu_accumulate"(%s69, %packed_1_6, %weight_handle_group0_1_6, %acc_1_1_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s71, %activation_0_7 = "atlas.virtual_restore"(%s70, %activation_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_7 = "atlas.virtual_pack_fp8"(%activation_0_7) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s72, %activation_1_7 = "atlas.virtual_restore"(%s71, %activation_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_7 = "atlas.virtual_pack_fp8"(%activation_1_7) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s73, %weight_0_7_group0 = "atlas.virtual_restore"(%s72, %weight_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s74, %weight_handle_group0_0_7 = "atlas.virtual_mxu_load_weight"(%s73, %weight_0_7_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s75, %acc_0_0_7 = "atlas.virtual_mxu_accumulate"(%s74, %packed_0_7, %weight_handle_group0_0_7, %acc_0_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s76, %acc_1_0_7 = "atlas.virtual_mxu_accumulate"(%s75, %packed_1_7, %weight_handle_group0_0_7, %acc_1_0_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s77, %weight_1_7_group0 = "atlas.virtual_restore"(%s76, %weight_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s78, %weight_handle_group0_1_7 = "atlas.virtual_mxu_load_weight"(%s77, %weight_1_7_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s79, %acc_0_1_7 = "atlas.virtual_mxu_accumulate"(%s78, %packed_0_7, %weight_handle_group0_1_7, %acc_0_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s80, %acc_1_1_7 = "atlas.virtual_mxu_accumulate"(%s79, %packed_1_7, %weight_handle_group0_1_7, %acc_1_1_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s81, %activation_0_8 = "atlas.virtual_restore"(%s80, %activation_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_8 = "atlas.virtual_pack_fp8"(%activation_0_8) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s82, %activation_1_8 = "atlas.virtual_restore"(%s81, %activation_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_8 = "atlas.virtual_pack_fp8"(%activation_1_8) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s83, %weight_0_8_group0 = "atlas.virtual_restore"(%s82, %weight_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s84, %weight_handle_group0_0_8 = "atlas.virtual_mxu_load_weight"(%s83, %weight_0_8_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s85, %acc_0_0_8 = "atlas.virtual_mxu_accumulate"(%s84, %packed_0_8, %weight_handle_group0_0_8, %acc_0_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s86, %acc_1_0_8 = "atlas.virtual_mxu_accumulate"(%s85, %packed_1_8, %weight_handle_group0_0_8, %acc_1_0_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s87, %weight_1_8_group0 = "atlas.virtual_restore"(%s86, %weight_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s88, %weight_handle_group0_1_8 = "atlas.virtual_mxu_load_weight"(%s87, %weight_1_8_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s89, %acc_0_1_8 = "atlas.virtual_mxu_accumulate"(%s88, %packed_0_8, %weight_handle_group0_1_8, %acc_0_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s90, %acc_1_1_8 = "atlas.virtual_mxu_accumulate"(%s89, %packed_1_8, %weight_handle_group0_1_8, %acc_1_1_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s91, %activation_0_9 = "atlas.virtual_restore"(%s90, %activation_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_9 = "atlas.virtual_pack_fp8"(%activation_0_9) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s92, %activation_1_9 = "atlas.virtual_restore"(%s91, %activation_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_9 = "atlas.virtual_pack_fp8"(%activation_1_9) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s93, %weight_0_9_group0 = "atlas.virtual_restore"(%s92, %weight_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s94, %weight_handle_group0_0_9 = "atlas.virtual_mxu_load_weight"(%s93, %weight_0_9_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s95, %acc_0_0_9 = "atlas.virtual_mxu_accumulate"(%s94, %packed_0_9, %weight_handle_group0_0_9, %acc_0_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s96, %acc_1_0_9 = "atlas.virtual_mxu_accumulate"(%s95, %packed_1_9, %weight_handle_group0_0_9, %acc_1_0_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s97, %weight_1_9_group0 = "atlas.virtual_restore"(%s96, %weight_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s98, %weight_handle_group0_1_9 = "atlas.virtual_mxu_load_weight"(%s97, %weight_1_9_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s99, %acc_0_1_9 = "atlas.virtual_mxu_accumulate"(%s98, %packed_0_9, %weight_handle_group0_1_9, %acc_0_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s100, %acc_1_1_9 = "atlas.virtual_mxu_accumulate"(%s99, %packed_1_9, %weight_handle_group0_1_9, %acc_1_1_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s101, %activation_0_10 = "atlas.virtual_restore"(%s100, %activation_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_10 = "atlas.virtual_pack_fp8"(%activation_0_10) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s102, %activation_1_10 = "atlas.virtual_restore"(%s101, %activation_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_10 = "atlas.virtual_pack_fp8"(%activation_1_10) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s103, %weight_0_10_group0 = "atlas.virtual_restore"(%s102, %weight_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s104, %weight_handle_group0_0_10 = "atlas.virtual_mxu_load_weight"(%s103, %weight_0_10_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s105, %acc_0_0_10 = "atlas.virtual_mxu_accumulate"(%s104, %packed_0_10, %weight_handle_group0_0_10, %acc_0_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s106, %acc_1_0_10 = "atlas.virtual_mxu_accumulate"(%s105, %packed_1_10, %weight_handle_group0_0_10, %acc_1_0_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s107, %weight_1_10_group0 = "atlas.virtual_restore"(%s106, %weight_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s108, %weight_handle_group0_1_10 = "atlas.virtual_mxu_load_weight"(%s107, %weight_1_10_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s109, %acc_0_1_10 = "atlas.virtual_mxu_accumulate"(%s108, %packed_0_10, %weight_handle_group0_1_10, %acc_0_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s110, %acc_1_1_10 = "atlas.virtual_mxu_accumulate"(%s109, %packed_1_10, %weight_handle_group0_1_10, %acc_1_1_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s111, %activation_0_11 = "atlas.virtual_restore"(%s110, %activation_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_11 = "atlas.virtual_pack_fp8"(%activation_0_11) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s112, %activation_1_11 = "atlas.virtual_restore"(%s111, %activation_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_11 = "atlas.virtual_pack_fp8"(%activation_1_11) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s113, %weight_0_11_group0 = "atlas.virtual_restore"(%s112, %weight_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s114, %weight_handle_group0_0_11 = "atlas.virtual_mxu_load_weight"(%s113, %weight_0_11_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s115, %acc_0_0_11 = "atlas.virtual_mxu_accumulate"(%s114, %packed_0_11, %weight_handle_group0_0_11, %acc_0_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s116, %acc_1_0_11 = "atlas.virtual_mxu_accumulate"(%s115, %packed_1_11, %weight_handle_group0_0_11, %acc_1_0_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s117, %weight_1_11_group0 = "atlas.virtual_restore"(%s116, %weight_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s118, %weight_handle_group0_1_11 = "atlas.virtual_mxu_load_weight"(%s117, %weight_1_11_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s119, %acc_0_1_11 = "atlas.virtual_mxu_accumulate"(%s118, %packed_0_11, %weight_handle_group0_1_11, %acc_0_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s120, %acc_1_1_11 = "atlas.virtual_mxu_accumulate"(%s119, %packed_1_11, %weight_handle_group0_1_11, %acc_1_1_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s121, %activation_0_12 = "atlas.virtual_restore"(%s120, %activation_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_12 = "atlas.virtual_pack_fp8"(%activation_0_12) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s122, %activation_1_12 = "atlas.virtual_restore"(%s121, %activation_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_12 = "atlas.virtual_pack_fp8"(%activation_1_12) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s123, %weight_0_12_group0 = "atlas.virtual_restore"(%s122, %weight_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s124, %weight_handle_group0_0_12 = "atlas.virtual_mxu_load_weight"(%s123, %weight_0_12_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s125, %acc_0_0_12 = "atlas.virtual_mxu_accumulate"(%s124, %packed_0_12, %weight_handle_group0_0_12, %acc_0_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s126, %acc_1_0_12 = "atlas.virtual_mxu_accumulate"(%s125, %packed_1_12, %weight_handle_group0_0_12, %acc_1_0_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s127, %weight_1_12_group0 = "atlas.virtual_restore"(%s126, %weight_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s128, %weight_handle_group0_1_12 = "atlas.virtual_mxu_load_weight"(%s127, %weight_1_12_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s129, %acc_0_1_12 = "atlas.virtual_mxu_accumulate"(%s128, %packed_0_12, %weight_handle_group0_1_12, %acc_0_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s130, %acc_1_1_12 = "atlas.virtual_mxu_accumulate"(%s129, %packed_1_12, %weight_handle_group0_1_12, %acc_1_1_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s131, %activation_0_13 = "atlas.virtual_restore"(%s130, %activation_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_13 = "atlas.virtual_pack_fp8"(%activation_0_13) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s132, %activation_1_13 = "atlas.virtual_restore"(%s131, %activation_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_13 = "atlas.virtual_pack_fp8"(%activation_1_13) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s133, %weight_0_13_group0 = "atlas.virtual_restore"(%s132, %weight_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s134, %weight_handle_group0_0_13 = "atlas.virtual_mxu_load_weight"(%s133, %weight_0_13_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s135, %acc_0_0_13 = "atlas.virtual_mxu_accumulate"(%s134, %packed_0_13, %weight_handle_group0_0_13, %acc_0_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s136, %acc_1_0_13 = "atlas.virtual_mxu_accumulate"(%s135, %packed_1_13, %weight_handle_group0_0_13, %acc_1_0_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s137, %weight_1_13_group0 = "atlas.virtual_restore"(%s136, %weight_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s138, %weight_handle_group0_1_13 = "atlas.virtual_mxu_load_weight"(%s137, %weight_1_13_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s139, %acc_0_1_13 = "atlas.virtual_mxu_accumulate"(%s138, %packed_0_13, %weight_handle_group0_1_13, %acc_0_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s140, %acc_1_1_13 = "atlas.virtual_mxu_accumulate"(%s139, %packed_1_13, %weight_handle_group0_1_13, %acc_1_1_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s141, %activation_0_14 = "atlas.virtual_restore"(%s140, %activation_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_14 = "atlas.virtual_pack_fp8"(%activation_0_14) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s142, %activation_1_14 = "atlas.virtual_restore"(%s141, %activation_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_14 = "atlas.virtual_pack_fp8"(%activation_1_14) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s143, %weight_0_14_group0 = "atlas.virtual_restore"(%s142, %weight_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s144, %weight_handle_group0_0_14 = "atlas.virtual_mxu_load_weight"(%s143, %weight_0_14_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s145, %acc_0_0_14 = "atlas.virtual_mxu_accumulate"(%s144, %packed_0_14, %weight_handle_group0_0_14, %acc_0_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s146, %acc_1_0_14 = "atlas.virtual_mxu_accumulate"(%s145, %packed_1_14, %weight_handle_group0_0_14, %acc_1_0_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s147, %weight_1_14_group0 = "atlas.virtual_restore"(%s146, %weight_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s148, %weight_handle_group0_1_14 = "atlas.virtual_mxu_load_weight"(%s147, %weight_1_14_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s149, %acc_0_1_14 = "atlas.virtual_mxu_accumulate"(%s148, %packed_0_14, %weight_handle_group0_1_14, %acc_0_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s150, %acc_1_1_14 = "atlas.virtual_mxu_accumulate"(%s149, %packed_1_14, %weight_handle_group0_1_14, %acc_1_1_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s151, %activation_0_15 = "atlas.virtual_restore"(%s150, %activation_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_15 = "atlas.virtual_pack_fp8"(%activation_0_15) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s152, %activation_1_15 = "atlas.virtual_restore"(%s151, %activation_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_15 = "atlas.virtual_pack_fp8"(%activation_1_15) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s153, %weight_0_15_group0 = "atlas.virtual_restore"(%s152, %weight_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s154, %weight_handle_group0_0_15 = "atlas.virtual_mxu_load_weight"(%s153, %weight_0_15_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s155, %acc_0_0_15 = "atlas.virtual_mxu_accumulate"(%s154, %packed_0_15, %weight_handle_group0_0_15, %acc_0_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s156, %acc_1_0_15 = "atlas.virtual_mxu_accumulate"(%s155, %packed_1_15, %weight_handle_group0_0_15, %acc_1_0_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s157, %weight_1_15_group0 = "atlas.virtual_restore"(%s156, %weight_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s158, %weight_handle_group0_1_15 = "atlas.virtual_mxu_load_weight"(%s157, %weight_1_15_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s159, %acc_0_1_15 = "atlas.virtual_mxu_accumulate"(%s158, %packed_0_15, %weight_handle_group0_1_15, %acc_0_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s160, %acc_1_1_15 = "atlas.virtual_mxu_accumulate"(%s159, %packed_1_15, %weight_handle_group0_1_15, %acc_1_1_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s161, %activation_0_16 = "atlas.virtual_restore"(%s160, %activation_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_16 = "atlas.virtual_pack_fp8"(%activation_0_16) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s162, %activation_1_16 = "atlas.virtual_restore"(%s161, %activation_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_16 = "atlas.virtual_pack_fp8"(%activation_1_16) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s163, %weight_0_16_group0 = "atlas.virtual_restore"(%s162, %weight_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s164, %weight_handle_group0_0_16 = "atlas.virtual_mxu_load_weight"(%s163, %weight_0_16_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s165, %acc_0_0_16 = "atlas.virtual_mxu_accumulate"(%s164, %packed_0_16, %weight_handle_group0_0_16, %acc_0_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s166, %acc_1_0_16 = "atlas.virtual_mxu_accumulate"(%s165, %packed_1_16, %weight_handle_group0_0_16, %acc_1_0_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s167, %weight_1_16_group0 = "atlas.virtual_restore"(%s166, %weight_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s168, %weight_handle_group0_1_16 = "atlas.virtual_mxu_load_weight"(%s167, %weight_1_16_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s169, %acc_0_1_16 = "atlas.virtual_mxu_accumulate"(%s168, %packed_0_16, %weight_handle_group0_1_16, %acc_0_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s170, %acc_1_1_16 = "atlas.virtual_mxu_accumulate"(%s169, %packed_1_16, %weight_handle_group0_1_16, %acc_1_1_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s171, %activation_0_17 = "atlas.virtual_restore"(%s170, %activation_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_17 = "atlas.virtual_pack_fp8"(%activation_0_17) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s172, %activation_1_17 = "atlas.virtual_restore"(%s171, %activation_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_17 = "atlas.virtual_pack_fp8"(%activation_1_17) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s173, %weight_0_17_group0 = "atlas.virtual_restore"(%s172, %weight_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s174, %weight_handle_group0_0_17 = "atlas.virtual_mxu_load_weight"(%s173, %weight_0_17_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s175, %acc_0_0_17 = "atlas.virtual_mxu_accumulate"(%s174, %packed_0_17, %weight_handle_group0_0_17, %acc_0_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s176, %acc_1_0_17 = "atlas.virtual_mxu_accumulate"(%s175, %packed_1_17, %weight_handle_group0_0_17, %acc_1_0_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s177, %weight_1_17_group0 = "atlas.virtual_restore"(%s176, %weight_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s178, %weight_handle_group0_1_17 = "atlas.virtual_mxu_load_weight"(%s177, %weight_1_17_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s179, %acc_0_1_17 = "atlas.virtual_mxu_accumulate"(%s178, %packed_0_17, %weight_handle_group0_1_17, %acc_0_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s180, %acc_1_1_17 = "atlas.virtual_mxu_accumulate"(%s179, %packed_1_17, %weight_handle_group0_1_17, %acc_1_1_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s181, %activation_0_18 = "atlas.virtual_restore"(%s180, %activation_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_18 = "atlas.virtual_pack_fp8"(%activation_0_18) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s182, %activation_1_18 = "atlas.virtual_restore"(%s181, %activation_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_18 = "atlas.virtual_pack_fp8"(%activation_1_18) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s183, %weight_0_18_group0 = "atlas.virtual_restore"(%s182, %weight_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s184, %weight_handle_group0_0_18 = "atlas.virtual_mxu_load_weight"(%s183, %weight_0_18_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s185, %acc_0_0_18 = "atlas.virtual_mxu_accumulate"(%s184, %packed_0_18, %weight_handle_group0_0_18, %acc_0_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s186, %acc_1_0_18 = "atlas.virtual_mxu_accumulate"(%s185, %packed_1_18, %weight_handle_group0_0_18, %acc_1_0_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s187, %weight_1_18_group0 = "atlas.virtual_restore"(%s186, %weight_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s188, %weight_handle_group0_1_18 = "atlas.virtual_mxu_load_weight"(%s187, %weight_1_18_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s189, %acc_0_1_18 = "atlas.virtual_mxu_accumulate"(%s188, %packed_0_18, %weight_handle_group0_1_18, %acc_0_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s190, %acc_1_1_18 = "atlas.virtual_mxu_accumulate"(%s189, %packed_1_18, %weight_handle_group0_1_18, %acc_1_1_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s191, %activation_0_19 = "atlas.virtual_restore"(%s190, %activation_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_19 = "atlas.virtual_pack_fp8"(%activation_0_19) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s192, %activation_1_19 = "atlas.virtual_restore"(%s191, %activation_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_19 = "atlas.virtual_pack_fp8"(%activation_1_19) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s193, %weight_0_19_group0 = "atlas.virtual_restore"(%s192, %weight_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s194, %weight_handle_group0_0_19 = "atlas.virtual_mxu_load_weight"(%s193, %weight_0_19_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s195, %acc_0_0_19 = "atlas.virtual_mxu_accumulate"(%s194, %packed_0_19, %weight_handle_group0_0_19, %acc_0_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s196, %acc_1_0_19 = "atlas.virtual_mxu_accumulate"(%s195, %packed_1_19, %weight_handle_group0_0_19, %acc_1_0_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s197, %weight_1_19_group0 = "atlas.virtual_restore"(%s196, %weight_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s198, %weight_handle_group0_1_19 = "atlas.virtual_mxu_load_weight"(%s197, %weight_1_19_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s199, %acc_0_1_19 = "atlas.virtual_mxu_accumulate"(%s198, %packed_0_19, %weight_handle_group0_1_19, %acc_0_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s200, %acc_1_1_19 = "atlas.virtual_mxu_accumulate"(%s199, %packed_1_19, %weight_handle_group0_1_19, %acc_1_1_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s201, %activation_0_20 = "atlas.virtual_restore"(%s200, %activation_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_20 = "atlas.virtual_pack_fp8"(%activation_0_20) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s202, %activation_1_20 = "atlas.virtual_restore"(%s201, %activation_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_20 = "atlas.virtual_pack_fp8"(%activation_1_20) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s203, %weight_0_20_group0 = "atlas.virtual_restore"(%s202, %weight_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s204, %weight_handle_group0_0_20 = "atlas.virtual_mxu_load_weight"(%s203, %weight_0_20_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s205, %acc_0_0_20 = "atlas.virtual_mxu_accumulate"(%s204, %packed_0_20, %weight_handle_group0_0_20, %acc_0_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s206, %acc_1_0_20 = "atlas.virtual_mxu_accumulate"(%s205, %packed_1_20, %weight_handle_group0_0_20, %acc_1_0_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s207, %weight_1_20_group0 = "atlas.virtual_restore"(%s206, %weight_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s208, %weight_handle_group0_1_20 = "atlas.virtual_mxu_load_weight"(%s207, %weight_1_20_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s209, %acc_0_1_20 = "atlas.virtual_mxu_accumulate"(%s208, %packed_0_20, %weight_handle_group0_1_20, %acc_0_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s210, %acc_1_1_20 = "atlas.virtual_mxu_accumulate"(%s209, %packed_1_20, %weight_handle_group0_1_20, %acc_1_1_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s211, %activation_0_21 = "atlas.virtual_restore"(%s210, %activation_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_21 = "atlas.virtual_pack_fp8"(%activation_0_21) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s212, %activation_1_21 = "atlas.virtual_restore"(%s211, %activation_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_21 = "atlas.virtual_pack_fp8"(%activation_1_21) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s213, %weight_0_21_group0 = "atlas.virtual_restore"(%s212, %weight_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s214, %weight_handle_group0_0_21 = "atlas.virtual_mxu_load_weight"(%s213, %weight_0_21_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s215, %acc_0_0_21 = "atlas.virtual_mxu_accumulate"(%s214, %packed_0_21, %weight_handle_group0_0_21, %acc_0_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s216, %acc_1_0_21 = "atlas.virtual_mxu_accumulate"(%s215, %packed_1_21, %weight_handle_group0_0_21, %acc_1_0_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s217, %weight_1_21_group0 = "atlas.virtual_restore"(%s216, %weight_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s218, %weight_handle_group0_1_21 = "atlas.virtual_mxu_load_weight"(%s217, %weight_1_21_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s219, %acc_0_1_21 = "atlas.virtual_mxu_accumulate"(%s218, %packed_0_21, %weight_handle_group0_1_21, %acc_0_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s220, %acc_1_1_21 = "atlas.virtual_mxu_accumulate"(%s219, %packed_1_21, %weight_handle_group0_1_21, %acc_1_1_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s221, %activation_0_22 = "atlas.virtual_restore"(%s220, %activation_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_22 = "atlas.virtual_pack_fp8"(%activation_0_22) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s222, %activation_1_22 = "atlas.virtual_restore"(%s221, %activation_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_22 = "atlas.virtual_pack_fp8"(%activation_1_22) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s223, %weight_0_22_group0 = "atlas.virtual_restore"(%s222, %weight_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s224, %weight_handle_group0_0_22 = "atlas.virtual_mxu_load_weight"(%s223, %weight_0_22_group0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s225, %acc_0_0_22 = "atlas.virtual_mxu_accumulate"(%s224, %packed_0_22, %weight_handle_group0_0_22, %acc_0_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s226, %acc_1_0_22 = "atlas.virtual_mxu_accumulate"(%s225, %packed_1_22, %weight_handle_group0_0_22, %acc_1_0_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s227, %weight_1_22_group0 = "atlas.virtual_restore"(%s226, %weight_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s228, %weight_handle_group0_1_22 = "atlas.virtual_mxu_load_weight"(%s227, %weight_1_22_group0) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s229, %acc_0_1_22 = "atlas.virtual_mxu_accumulate"(%s228, %packed_0_22, %weight_handle_group0_1_22, %acc_0_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s230, %acc_1_1_22 = "atlas.virtual_mxu_accumulate"(%s229, %packed_1_22, %weight_handle_group0_1_22, %acc_1_1_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %scale_0 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s231, %raw_result_0_0 = "atlas.virtual_mxu_readout_bf16"(%s230, %acc_0_0_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_0 = "atlas.virtual_vpu_binary"(%raw_result_0_0, %scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s232 = "atlas.virtual_save"(%s231, %gate_output_0_0_slot, %gate_output_0_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s233, %raw_result_0_1 = "atlas.virtual_mxu_readout_bf16"(%s232, %acc_0_1_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_1 = "atlas.virtual_vpu_binary"(%raw_result_0_1, %scale_0) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s234 = "atlas.virtual_save"(%s233, %gate_output_0_1_slot, %gate_output_0_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %scale_1 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s235, %raw_result_1_0 = "atlas.virtual_mxu_readout_bf16"(%s234, %acc_1_0_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_0 = "atlas.virtual_vpu_binary"(%raw_result_1_0, %scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s236 = "atlas.virtual_save"(%s235, %gate_output_1_0_slot, %gate_output_1_0) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s237, %raw_result_1_1 = "atlas.virtual_mxu_readout_bf16"(%s236, %acc_1_1_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_1 = "atlas.virtual_vpu_binary"(%raw_result_1_1, %scale_1) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s238 = "atlas.virtual_save"(%s237, %gate_output_1_1_slot, %gate_output_1_1) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s239, %activation_0_0_group2 = "atlas.virtual_restore"(%s238, %activation_0_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_0_group2 = "atlas.virtual_pack_fp8"(%activation_0_0_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s240, %activation_1_0_group2 = "atlas.virtual_restore"(%s239, %activation_1_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_0_group2 = "atlas.virtual_pack_fp8"(%activation_1_0_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s241, %weight_2_0_group2 = "atlas.virtual_restore"(%s240, %weight_2_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s242, %weight_handle_group2_2_0 = "atlas.virtual_mxu_load_weight"(%s241, %weight_2_0_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s243, %acc_0_2_0 = "atlas.virtual_mxu_reset"(%s242, %packed_0_0_group2, %weight_handle_group2_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s244, %acc_1_2_0 = "atlas.virtual_mxu_reset"(%s243, %packed_1_0_group2, %weight_handle_group2_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s245, %weight_3_0_group2 = "atlas.virtual_restore"(%s244, %weight_3_0_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s246, %weight_handle_group2_3_0 = "atlas.virtual_mxu_load_weight"(%s245, %weight_3_0_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s247, %acc_0_3_0 = "atlas.virtual_mxu_reset"(%s246, %packed_0_0_group2, %weight_handle_group2_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s248, %acc_1_3_0 = "atlas.virtual_mxu_reset"(%s247, %packed_1_0_group2, %weight_handle_group2_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s249, %activation_0_1_group2 = "atlas.virtual_restore"(%s248, %activation_0_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_1_group2 = "atlas.virtual_pack_fp8"(%activation_0_1_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s250, %activation_1_1_group2 = "atlas.virtual_restore"(%s249, %activation_1_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_1_group2 = "atlas.virtual_pack_fp8"(%activation_1_1_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s251, %weight_2_1_group2 = "atlas.virtual_restore"(%s250, %weight_2_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s252, %weight_handle_group2_2_1 = "atlas.virtual_mxu_load_weight"(%s251, %weight_2_1_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s253, %acc_0_2_1 = "atlas.virtual_mxu_accumulate"(%s252, %packed_0_1_group2, %weight_handle_group2_2_1, %acc_0_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s254, %acc_1_2_1 = "atlas.virtual_mxu_accumulate"(%s253, %packed_1_1_group2, %weight_handle_group2_2_1, %acc_1_2_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s255, %weight_3_1_group2 = "atlas.virtual_restore"(%s254, %weight_3_1_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s256, %weight_handle_group2_3_1 = "atlas.virtual_mxu_load_weight"(%s255, %weight_3_1_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s257, %acc_0_3_1 = "atlas.virtual_mxu_accumulate"(%s256, %packed_0_1_group2, %weight_handle_group2_3_1, %acc_0_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s258, %acc_1_3_1 = "atlas.virtual_mxu_accumulate"(%s257, %packed_1_1_group2, %weight_handle_group2_3_1, %acc_1_3_0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s259, %activation_0_2_group2 = "atlas.virtual_restore"(%s258, %activation_0_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_2_group2 = "atlas.virtual_pack_fp8"(%activation_0_2_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s260, %activation_1_2_group2 = "atlas.virtual_restore"(%s259, %activation_1_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_2_group2 = "atlas.virtual_pack_fp8"(%activation_1_2_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s261, %weight_2_2_group2 = "atlas.virtual_restore"(%s260, %weight_2_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s262, %weight_handle_group2_2_2 = "atlas.virtual_mxu_load_weight"(%s261, %weight_2_2_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s263, %acc_0_2_2 = "atlas.virtual_mxu_accumulate"(%s262, %packed_0_2_group2, %weight_handle_group2_2_2, %acc_0_2_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s264, %acc_1_2_2 = "atlas.virtual_mxu_accumulate"(%s263, %packed_1_2_group2, %weight_handle_group2_2_2, %acc_1_2_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s265, %weight_3_2_group2 = "atlas.virtual_restore"(%s264, %weight_3_2_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s266, %weight_handle_group2_3_2 = "atlas.virtual_mxu_load_weight"(%s265, %weight_3_2_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s267, %acc_0_3_2 = "atlas.virtual_mxu_accumulate"(%s266, %packed_0_2_group2, %weight_handle_group2_3_2, %acc_0_3_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s268, %acc_1_3_2 = "atlas.virtual_mxu_accumulate"(%s267, %packed_1_2_group2, %weight_handle_group2_3_2, %acc_1_3_1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s269, %activation_0_3_group2 = "atlas.virtual_restore"(%s268, %activation_0_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_3_group2 = "atlas.virtual_pack_fp8"(%activation_0_3_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s270, %activation_1_3_group2 = "atlas.virtual_restore"(%s269, %activation_1_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_3_group2 = "atlas.virtual_pack_fp8"(%activation_1_3_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s271, %weight_2_3_group2 = "atlas.virtual_restore"(%s270, %weight_2_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s272, %weight_handle_group2_2_3 = "atlas.virtual_mxu_load_weight"(%s271, %weight_2_3_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s273, %acc_0_2_3 = "atlas.virtual_mxu_accumulate"(%s272, %packed_0_3_group2, %weight_handle_group2_2_3, %acc_0_2_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s274, %acc_1_2_3 = "atlas.virtual_mxu_accumulate"(%s273, %packed_1_3_group2, %weight_handle_group2_2_3, %acc_1_2_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s275, %weight_3_3_group2 = "atlas.virtual_restore"(%s274, %weight_3_3_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s276, %weight_handle_group2_3_3 = "atlas.virtual_mxu_load_weight"(%s275, %weight_3_3_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s277, %acc_0_3_3 = "atlas.virtual_mxu_accumulate"(%s276, %packed_0_3_group2, %weight_handle_group2_3_3, %acc_0_3_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s278, %acc_1_3_3 = "atlas.virtual_mxu_accumulate"(%s277, %packed_1_3_group2, %weight_handle_group2_3_3, %acc_1_3_2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s279, %activation_0_4_group2 = "atlas.virtual_restore"(%s278, %activation_0_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_4_group2 = "atlas.virtual_pack_fp8"(%activation_0_4_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s280, %activation_1_4_group2 = "atlas.virtual_restore"(%s279, %activation_1_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_4_group2 = "atlas.virtual_pack_fp8"(%activation_1_4_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s281, %weight_2_4_group2 = "atlas.virtual_restore"(%s280, %weight_2_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s282, %weight_handle_group2_2_4 = "atlas.virtual_mxu_load_weight"(%s281, %weight_2_4_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s283, %acc_0_2_4 = "atlas.virtual_mxu_accumulate"(%s282, %packed_0_4_group2, %weight_handle_group2_2_4, %acc_0_2_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s284, %acc_1_2_4 = "atlas.virtual_mxu_accumulate"(%s283, %packed_1_4_group2, %weight_handle_group2_2_4, %acc_1_2_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s285, %weight_3_4_group2 = "atlas.virtual_restore"(%s284, %weight_3_4_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s286, %weight_handle_group2_3_4 = "atlas.virtual_mxu_load_weight"(%s285, %weight_3_4_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s287, %acc_0_3_4 = "atlas.virtual_mxu_accumulate"(%s286, %packed_0_4_group2, %weight_handle_group2_3_4, %acc_0_3_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s288, %acc_1_3_4 = "atlas.virtual_mxu_accumulate"(%s287, %packed_1_4_group2, %weight_handle_group2_3_4, %acc_1_3_3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s289, %activation_0_5_group2 = "atlas.virtual_restore"(%s288, %activation_0_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_5_group2 = "atlas.virtual_pack_fp8"(%activation_0_5_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s290, %activation_1_5_group2 = "atlas.virtual_restore"(%s289, %activation_1_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_5_group2 = "atlas.virtual_pack_fp8"(%activation_1_5_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s291, %weight_2_5_group2 = "atlas.virtual_restore"(%s290, %weight_2_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s292, %weight_handle_group2_2_5 = "atlas.virtual_mxu_load_weight"(%s291, %weight_2_5_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s293, %acc_0_2_5 = "atlas.virtual_mxu_accumulate"(%s292, %packed_0_5_group2, %weight_handle_group2_2_5, %acc_0_2_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s294, %acc_1_2_5 = "atlas.virtual_mxu_accumulate"(%s293, %packed_1_5_group2, %weight_handle_group2_2_5, %acc_1_2_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s295, %weight_3_5_group2 = "atlas.virtual_restore"(%s294, %weight_3_5_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s296, %weight_handle_group2_3_5 = "atlas.virtual_mxu_load_weight"(%s295, %weight_3_5_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s297, %acc_0_3_5 = "atlas.virtual_mxu_accumulate"(%s296, %packed_0_5_group2, %weight_handle_group2_3_5, %acc_0_3_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s298, %acc_1_3_5 = "atlas.virtual_mxu_accumulate"(%s297, %packed_1_5_group2, %weight_handle_group2_3_5, %acc_1_3_4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s299, %activation_0_6_group2 = "atlas.virtual_restore"(%s298, %activation_0_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_6_group2 = "atlas.virtual_pack_fp8"(%activation_0_6_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s300, %activation_1_6_group2 = "atlas.virtual_restore"(%s299, %activation_1_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_6_group2 = "atlas.virtual_pack_fp8"(%activation_1_6_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s301, %weight_2_6_group2 = "atlas.virtual_restore"(%s300, %weight_2_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s302, %weight_handle_group2_2_6 = "atlas.virtual_mxu_load_weight"(%s301, %weight_2_6_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s303, %acc_0_2_6 = "atlas.virtual_mxu_accumulate"(%s302, %packed_0_6_group2, %weight_handle_group2_2_6, %acc_0_2_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s304, %acc_1_2_6 = "atlas.virtual_mxu_accumulate"(%s303, %packed_1_6_group2, %weight_handle_group2_2_6, %acc_1_2_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s305, %weight_3_6_group2 = "atlas.virtual_restore"(%s304, %weight_3_6_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s306, %weight_handle_group2_3_6 = "atlas.virtual_mxu_load_weight"(%s305, %weight_3_6_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s307, %acc_0_3_6 = "atlas.virtual_mxu_accumulate"(%s306, %packed_0_6_group2, %weight_handle_group2_3_6, %acc_0_3_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s308, %acc_1_3_6 = "atlas.virtual_mxu_accumulate"(%s307, %packed_1_6_group2, %weight_handle_group2_3_6, %acc_1_3_5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s309, %activation_0_7_group2 = "atlas.virtual_restore"(%s308, %activation_0_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_7_group2 = "atlas.virtual_pack_fp8"(%activation_0_7_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s310, %activation_1_7_group2 = "atlas.virtual_restore"(%s309, %activation_1_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_7_group2 = "atlas.virtual_pack_fp8"(%activation_1_7_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s311, %weight_2_7_group2 = "atlas.virtual_restore"(%s310, %weight_2_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s312, %weight_handle_group2_2_7 = "atlas.virtual_mxu_load_weight"(%s311, %weight_2_7_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s313, %acc_0_2_7 = "atlas.virtual_mxu_accumulate"(%s312, %packed_0_7_group2, %weight_handle_group2_2_7, %acc_0_2_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s314, %acc_1_2_7 = "atlas.virtual_mxu_accumulate"(%s313, %packed_1_7_group2, %weight_handle_group2_2_7, %acc_1_2_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s315, %weight_3_7_group2 = "atlas.virtual_restore"(%s314, %weight_3_7_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s316, %weight_handle_group2_3_7 = "atlas.virtual_mxu_load_weight"(%s315, %weight_3_7_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s317, %acc_0_3_7 = "atlas.virtual_mxu_accumulate"(%s316, %packed_0_7_group2, %weight_handle_group2_3_7, %acc_0_3_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s318, %acc_1_3_7 = "atlas.virtual_mxu_accumulate"(%s317, %packed_1_7_group2, %weight_handle_group2_3_7, %acc_1_3_6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s319, %activation_0_8_group2 = "atlas.virtual_restore"(%s318, %activation_0_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_8_group2 = "atlas.virtual_pack_fp8"(%activation_0_8_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s320, %activation_1_8_group2 = "atlas.virtual_restore"(%s319, %activation_1_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_8_group2 = "atlas.virtual_pack_fp8"(%activation_1_8_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s321, %weight_2_8_group2 = "atlas.virtual_restore"(%s320, %weight_2_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s322, %weight_handle_group2_2_8 = "atlas.virtual_mxu_load_weight"(%s321, %weight_2_8_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s323, %acc_0_2_8 = "atlas.virtual_mxu_accumulate"(%s322, %packed_0_8_group2, %weight_handle_group2_2_8, %acc_0_2_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s324, %acc_1_2_8 = "atlas.virtual_mxu_accumulate"(%s323, %packed_1_8_group2, %weight_handle_group2_2_8, %acc_1_2_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s325, %weight_3_8_group2 = "atlas.virtual_restore"(%s324, %weight_3_8_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s326, %weight_handle_group2_3_8 = "atlas.virtual_mxu_load_weight"(%s325, %weight_3_8_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s327, %acc_0_3_8 = "atlas.virtual_mxu_accumulate"(%s326, %packed_0_8_group2, %weight_handle_group2_3_8, %acc_0_3_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s328, %acc_1_3_8 = "atlas.virtual_mxu_accumulate"(%s327, %packed_1_8_group2, %weight_handle_group2_3_8, %acc_1_3_7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s329, %activation_0_9_group2 = "atlas.virtual_restore"(%s328, %activation_0_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_9_group2 = "atlas.virtual_pack_fp8"(%activation_0_9_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s330, %activation_1_9_group2 = "atlas.virtual_restore"(%s329, %activation_1_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_9_group2 = "atlas.virtual_pack_fp8"(%activation_1_9_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s331, %weight_2_9_group2 = "atlas.virtual_restore"(%s330, %weight_2_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s332, %weight_handle_group2_2_9 = "atlas.virtual_mxu_load_weight"(%s331, %weight_2_9_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s333, %acc_0_2_9 = "atlas.virtual_mxu_accumulate"(%s332, %packed_0_9_group2, %weight_handle_group2_2_9, %acc_0_2_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s334, %acc_1_2_9 = "atlas.virtual_mxu_accumulate"(%s333, %packed_1_9_group2, %weight_handle_group2_2_9, %acc_1_2_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s335, %weight_3_9_group2 = "atlas.virtual_restore"(%s334, %weight_3_9_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s336, %weight_handle_group2_3_9 = "atlas.virtual_mxu_load_weight"(%s335, %weight_3_9_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s337, %acc_0_3_9 = "atlas.virtual_mxu_accumulate"(%s336, %packed_0_9_group2, %weight_handle_group2_3_9, %acc_0_3_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s338, %acc_1_3_9 = "atlas.virtual_mxu_accumulate"(%s337, %packed_1_9_group2, %weight_handle_group2_3_9, %acc_1_3_8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s339, %activation_0_10_group2 = "atlas.virtual_restore"(%s338, %activation_0_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_10_group2 = "atlas.virtual_pack_fp8"(%activation_0_10_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s340, %activation_1_10_group2 = "atlas.virtual_restore"(%s339, %activation_1_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_10_group2 = "atlas.virtual_pack_fp8"(%activation_1_10_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s341, %weight_2_10_group2 = "atlas.virtual_restore"(%s340, %weight_2_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s342, %weight_handle_group2_2_10 = "atlas.virtual_mxu_load_weight"(%s341, %weight_2_10_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s343, %acc_0_2_10 = "atlas.virtual_mxu_accumulate"(%s342, %packed_0_10_group2, %weight_handle_group2_2_10, %acc_0_2_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s344, %acc_1_2_10 = "atlas.virtual_mxu_accumulate"(%s343, %packed_1_10_group2, %weight_handle_group2_2_10, %acc_1_2_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s345, %weight_3_10_group2 = "atlas.virtual_restore"(%s344, %weight_3_10_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s346, %weight_handle_group2_3_10 = "atlas.virtual_mxu_load_weight"(%s345, %weight_3_10_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s347, %acc_0_3_10 = "atlas.virtual_mxu_accumulate"(%s346, %packed_0_10_group2, %weight_handle_group2_3_10, %acc_0_3_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s348, %acc_1_3_10 = "atlas.virtual_mxu_accumulate"(%s347, %packed_1_10_group2, %weight_handle_group2_3_10, %acc_1_3_9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s349, %activation_0_11_group2 = "atlas.virtual_restore"(%s348, %activation_0_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_11_group2 = "atlas.virtual_pack_fp8"(%activation_0_11_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s350, %activation_1_11_group2 = "atlas.virtual_restore"(%s349, %activation_1_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_11_group2 = "atlas.virtual_pack_fp8"(%activation_1_11_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s351, %weight_2_11_group2 = "atlas.virtual_restore"(%s350, %weight_2_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s352, %weight_handle_group2_2_11 = "atlas.virtual_mxu_load_weight"(%s351, %weight_2_11_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s353, %acc_0_2_11 = "atlas.virtual_mxu_accumulate"(%s352, %packed_0_11_group2, %weight_handle_group2_2_11, %acc_0_2_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s354, %acc_1_2_11 = "atlas.virtual_mxu_accumulate"(%s353, %packed_1_11_group2, %weight_handle_group2_2_11, %acc_1_2_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s355, %weight_3_11_group2 = "atlas.virtual_restore"(%s354, %weight_3_11_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s356, %weight_handle_group2_3_11 = "atlas.virtual_mxu_load_weight"(%s355, %weight_3_11_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s357, %acc_0_3_11 = "atlas.virtual_mxu_accumulate"(%s356, %packed_0_11_group2, %weight_handle_group2_3_11, %acc_0_3_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s358, %acc_1_3_11 = "atlas.virtual_mxu_accumulate"(%s357, %packed_1_11_group2, %weight_handle_group2_3_11, %acc_1_3_10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s359, %activation_0_12_group2 = "atlas.virtual_restore"(%s358, %activation_0_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_12_group2 = "atlas.virtual_pack_fp8"(%activation_0_12_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s360, %activation_1_12_group2 = "atlas.virtual_restore"(%s359, %activation_1_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_12_group2 = "atlas.virtual_pack_fp8"(%activation_1_12_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s361, %weight_2_12_group2 = "atlas.virtual_restore"(%s360, %weight_2_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s362, %weight_handle_group2_2_12 = "atlas.virtual_mxu_load_weight"(%s361, %weight_2_12_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s363, %acc_0_2_12 = "atlas.virtual_mxu_accumulate"(%s362, %packed_0_12_group2, %weight_handle_group2_2_12, %acc_0_2_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s364, %acc_1_2_12 = "atlas.virtual_mxu_accumulate"(%s363, %packed_1_12_group2, %weight_handle_group2_2_12, %acc_1_2_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s365, %weight_3_12_group2 = "atlas.virtual_restore"(%s364, %weight_3_12_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s366, %weight_handle_group2_3_12 = "atlas.virtual_mxu_load_weight"(%s365, %weight_3_12_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s367, %acc_0_3_12 = "atlas.virtual_mxu_accumulate"(%s366, %packed_0_12_group2, %weight_handle_group2_3_12, %acc_0_3_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s368, %acc_1_3_12 = "atlas.virtual_mxu_accumulate"(%s367, %packed_1_12_group2, %weight_handle_group2_3_12, %acc_1_3_11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s369, %activation_0_13_group2 = "atlas.virtual_restore"(%s368, %activation_0_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_13_group2 = "atlas.virtual_pack_fp8"(%activation_0_13_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s370, %activation_1_13_group2 = "atlas.virtual_restore"(%s369, %activation_1_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_13_group2 = "atlas.virtual_pack_fp8"(%activation_1_13_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s371, %weight_2_13_group2 = "atlas.virtual_restore"(%s370, %weight_2_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s372, %weight_handle_group2_2_13 = "atlas.virtual_mxu_load_weight"(%s371, %weight_2_13_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s373, %acc_0_2_13 = "atlas.virtual_mxu_accumulate"(%s372, %packed_0_13_group2, %weight_handle_group2_2_13, %acc_0_2_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s374, %acc_1_2_13 = "atlas.virtual_mxu_accumulate"(%s373, %packed_1_13_group2, %weight_handle_group2_2_13, %acc_1_2_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s375, %weight_3_13_group2 = "atlas.virtual_restore"(%s374, %weight_3_13_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s376, %weight_handle_group2_3_13 = "atlas.virtual_mxu_load_weight"(%s375, %weight_3_13_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s377, %acc_0_3_13 = "atlas.virtual_mxu_accumulate"(%s376, %packed_0_13_group2, %weight_handle_group2_3_13, %acc_0_3_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s378, %acc_1_3_13 = "atlas.virtual_mxu_accumulate"(%s377, %packed_1_13_group2, %weight_handle_group2_3_13, %acc_1_3_12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s379, %activation_0_14_group2 = "atlas.virtual_restore"(%s378, %activation_0_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_14_group2 = "atlas.virtual_pack_fp8"(%activation_0_14_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s380, %activation_1_14_group2 = "atlas.virtual_restore"(%s379, %activation_1_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_14_group2 = "atlas.virtual_pack_fp8"(%activation_1_14_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s381, %weight_2_14_group2 = "atlas.virtual_restore"(%s380, %weight_2_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s382, %weight_handle_group2_2_14 = "atlas.virtual_mxu_load_weight"(%s381, %weight_2_14_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s383, %acc_0_2_14 = "atlas.virtual_mxu_accumulate"(%s382, %packed_0_14_group2, %weight_handle_group2_2_14, %acc_0_2_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s384, %acc_1_2_14 = "atlas.virtual_mxu_accumulate"(%s383, %packed_1_14_group2, %weight_handle_group2_2_14, %acc_1_2_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s385, %weight_3_14_group2 = "atlas.virtual_restore"(%s384, %weight_3_14_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s386, %weight_handle_group2_3_14 = "atlas.virtual_mxu_load_weight"(%s385, %weight_3_14_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s387, %acc_0_3_14 = "atlas.virtual_mxu_accumulate"(%s386, %packed_0_14_group2, %weight_handle_group2_3_14, %acc_0_3_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s388, %acc_1_3_14 = "atlas.virtual_mxu_accumulate"(%s387, %packed_1_14_group2, %weight_handle_group2_3_14, %acc_1_3_13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s389, %activation_0_15_group2 = "atlas.virtual_restore"(%s388, %activation_0_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_15_group2 = "atlas.virtual_pack_fp8"(%activation_0_15_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s390, %activation_1_15_group2 = "atlas.virtual_restore"(%s389, %activation_1_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_15_group2 = "atlas.virtual_pack_fp8"(%activation_1_15_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s391, %weight_2_15_group2 = "atlas.virtual_restore"(%s390, %weight_2_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s392, %weight_handle_group2_2_15 = "atlas.virtual_mxu_load_weight"(%s391, %weight_2_15_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s393, %acc_0_2_15 = "atlas.virtual_mxu_accumulate"(%s392, %packed_0_15_group2, %weight_handle_group2_2_15, %acc_0_2_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s394, %acc_1_2_15 = "atlas.virtual_mxu_accumulate"(%s393, %packed_1_15_group2, %weight_handle_group2_2_15, %acc_1_2_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s395, %weight_3_15_group2 = "atlas.virtual_restore"(%s394, %weight_3_15_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s396, %weight_handle_group2_3_15 = "atlas.virtual_mxu_load_weight"(%s395, %weight_3_15_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s397, %acc_0_3_15 = "atlas.virtual_mxu_accumulate"(%s396, %packed_0_15_group2, %weight_handle_group2_3_15, %acc_0_3_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s398, %acc_1_3_15 = "atlas.virtual_mxu_accumulate"(%s397, %packed_1_15_group2, %weight_handle_group2_3_15, %acc_1_3_14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s399, %activation_0_16_group2 = "atlas.virtual_restore"(%s398, %activation_0_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_16_group2 = "atlas.virtual_pack_fp8"(%activation_0_16_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s400, %activation_1_16_group2 = "atlas.virtual_restore"(%s399, %activation_1_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_16_group2 = "atlas.virtual_pack_fp8"(%activation_1_16_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s401, %weight_2_16_group2 = "atlas.virtual_restore"(%s400, %weight_2_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s402, %weight_handle_group2_2_16 = "atlas.virtual_mxu_load_weight"(%s401, %weight_2_16_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s403, %acc_0_2_16 = "atlas.virtual_mxu_accumulate"(%s402, %packed_0_16_group2, %weight_handle_group2_2_16, %acc_0_2_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s404, %acc_1_2_16 = "atlas.virtual_mxu_accumulate"(%s403, %packed_1_16_group2, %weight_handle_group2_2_16, %acc_1_2_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s405, %weight_3_16_group2 = "atlas.virtual_restore"(%s404, %weight_3_16_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s406, %weight_handle_group2_3_16 = "atlas.virtual_mxu_load_weight"(%s405, %weight_3_16_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s407, %acc_0_3_16 = "atlas.virtual_mxu_accumulate"(%s406, %packed_0_16_group2, %weight_handle_group2_3_16, %acc_0_3_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s408, %acc_1_3_16 = "atlas.virtual_mxu_accumulate"(%s407, %packed_1_16_group2, %weight_handle_group2_3_16, %acc_1_3_15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s409, %activation_0_17_group2 = "atlas.virtual_restore"(%s408, %activation_0_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_17_group2 = "atlas.virtual_pack_fp8"(%activation_0_17_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s410, %activation_1_17_group2 = "atlas.virtual_restore"(%s409, %activation_1_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_17_group2 = "atlas.virtual_pack_fp8"(%activation_1_17_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s411, %weight_2_17_group2 = "atlas.virtual_restore"(%s410, %weight_2_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s412, %weight_handle_group2_2_17 = "atlas.virtual_mxu_load_weight"(%s411, %weight_2_17_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s413, %acc_0_2_17 = "atlas.virtual_mxu_accumulate"(%s412, %packed_0_17_group2, %weight_handle_group2_2_17, %acc_0_2_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s414, %acc_1_2_17 = "atlas.virtual_mxu_accumulate"(%s413, %packed_1_17_group2, %weight_handle_group2_2_17, %acc_1_2_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s415, %weight_3_17_group2 = "atlas.virtual_restore"(%s414, %weight_3_17_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s416, %weight_handle_group2_3_17 = "atlas.virtual_mxu_load_weight"(%s415, %weight_3_17_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s417, %acc_0_3_17 = "atlas.virtual_mxu_accumulate"(%s416, %packed_0_17_group2, %weight_handle_group2_3_17, %acc_0_3_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s418, %acc_1_3_17 = "atlas.virtual_mxu_accumulate"(%s417, %packed_1_17_group2, %weight_handle_group2_3_17, %acc_1_3_16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s419, %activation_0_18_group2 = "atlas.virtual_restore"(%s418, %activation_0_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_18_group2 = "atlas.virtual_pack_fp8"(%activation_0_18_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s420, %activation_1_18_group2 = "atlas.virtual_restore"(%s419, %activation_1_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_18_group2 = "atlas.virtual_pack_fp8"(%activation_1_18_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s421, %weight_2_18_group2 = "atlas.virtual_restore"(%s420, %weight_2_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s422, %weight_handle_group2_2_18 = "atlas.virtual_mxu_load_weight"(%s421, %weight_2_18_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s423, %acc_0_2_18 = "atlas.virtual_mxu_accumulate"(%s422, %packed_0_18_group2, %weight_handle_group2_2_18, %acc_0_2_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s424, %acc_1_2_18 = "atlas.virtual_mxu_accumulate"(%s423, %packed_1_18_group2, %weight_handle_group2_2_18, %acc_1_2_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s425, %weight_3_18_group2 = "atlas.virtual_restore"(%s424, %weight_3_18_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s426, %weight_handle_group2_3_18 = "atlas.virtual_mxu_load_weight"(%s425, %weight_3_18_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s427, %acc_0_3_18 = "atlas.virtual_mxu_accumulate"(%s426, %packed_0_18_group2, %weight_handle_group2_3_18, %acc_0_3_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s428, %acc_1_3_18 = "atlas.virtual_mxu_accumulate"(%s427, %packed_1_18_group2, %weight_handle_group2_3_18, %acc_1_3_17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s429, %activation_0_19_group2 = "atlas.virtual_restore"(%s428, %activation_0_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_19_group2 = "atlas.virtual_pack_fp8"(%activation_0_19_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s430, %activation_1_19_group2 = "atlas.virtual_restore"(%s429, %activation_1_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_19_group2 = "atlas.virtual_pack_fp8"(%activation_1_19_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s431, %weight_2_19_group2 = "atlas.virtual_restore"(%s430, %weight_2_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s432, %weight_handle_group2_2_19 = "atlas.virtual_mxu_load_weight"(%s431, %weight_2_19_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s433, %acc_0_2_19 = "atlas.virtual_mxu_accumulate"(%s432, %packed_0_19_group2, %weight_handle_group2_2_19, %acc_0_2_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s434, %acc_1_2_19 = "atlas.virtual_mxu_accumulate"(%s433, %packed_1_19_group2, %weight_handle_group2_2_19, %acc_1_2_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s435, %weight_3_19_group2 = "atlas.virtual_restore"(%s434, %weight_3_19_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s436, %weight_handle_group2_3_19 = "atlas.virtual_mxu_load_weight"(%s435, %weight_3_19_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s437, %acc_0_3_19 = "atlas.virtual_mxu_accumulate"(%s436, %packed_0_19_group2, %weight_handle_group2_3_19, %acc_0_3_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s438, %acc_1_3_19 = "atlas.virtual_mxu_accumulate"(%s437, %packed_1_19_group2, %weight_handle_group2_3_19, %acc_1_3_18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s439, %activation_0_20_group2 = "atlas.virtual_restore"(%s438, %activation_0_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_20_group2 = "atlas.virtual_pack_fp8"(%activation_0_20_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s440, %activation_1_20_group2 = "atlas.virtual_restore"(%s439, %activation_1_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_20_group2 = "atlas.virtual_pack_fp8"(%activation_1_20_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s441, %weight_2_20_group2 = "atlas.virtual_restore"(%s440, %weight_2_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s442, %weight_handle_group2_2_20 = "atlas.virtual_mxu_load_weight"(%s441, %weight_2_20_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s443, %acc_0_2_20 = "atlas.virtual_mxu_accumulate"(%s442, %packed_0_20_group2, %weight_handle_group2_2_20, %acc_0_2_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s444, %acc_1_2_20 = "atlas.virtual_mxu_accumulate"(%s443, %packed_1_20_group2, %weight_handle_group2_2_20, %acc_1_2_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s445, %weight_3_20_group2 = "atlas.virtual_restore"(%s444, %weight_3_20_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s446, %weight_handle_group2_3_20 = "atlas.virtual_mxu_load_weight"(%s445, %weight_3_20_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s447, %acc_0_3_20 = "atlas.virtual_mxu_accumulate"(%s446, %packed_0_20_group2, %weight_handle_group2_3_20, %acc_0_3_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s448, %acc_1_3_20 = "atlas.virtual_mxu_accumulate"(%s447, %packed_1_20_group2, %weight_handle_group2_3_20, %acc_1_3_19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s449, %activation_0_21_group2 = "atlas.virtual_restore"(%s448, %activation_0_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_21_group2 = "atlas.virtual_pack_fp8"(%activation_0_21_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s450, %activation_1_21_group2 = "atlas.virtual_restore"(%s449, %activation_1_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_21_group2 = "atlas.virtual_pack_fp8"(%activation_1_21_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s451, %weight_2_21_group2 = "atlas.virtual_restore"(%s450, %weight_2_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s452, %weight_handle_group2_2_21 = "atlas.virtual_mxu_load_weight"(%s451, %weight_2_21_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s453, %acc_0_2_21 = "atlas.virtual_mxu_accumulate"(%s452, %packed_0_21_group2, %weight_handle_group2_2_21, %acc_0_2_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s454, %acc_1_2_21 = "atlas.virtual_mxu_accumulate"(%s453, %packed_1_21_group2, %weight_handle_group2_2_21, %acc_1_2_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s455, %weight_3_21_group2 = "atlas.virtual_restore"(%s454, %weight_3_21_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s456, %weight_handle_group2_3_21 = "atlas.virtual_mxu_load_weight"(%s455, %weight_3_21_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s457, %acc_0_3_21 = "atlas.virtual_mxu_accumulate"(%s456, %packed_0_21_group2, %weight_handle_group2_3_21, %acc_0_3_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s458, %acc_1_3_21 = "atlas.virtual_mxu_accumulate"(%s457, %packed_1_21_group2, %weight_handle_group2_3_21, %acc_1_3_20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s459, %activation_0_22_group2 = "atlas.virtual_restore"(%s458, %activation_0_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_0_22_group2 = "atlas.virtual_pack_fp8"(%activation_0_22_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s460, %activation_1_22_group2 = "atlas.virtual_restore"(%s459, %activation_1_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %packed_1_22_group2 = "atlas.virtual_pack_fp8"(%activation_1_22_group2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s461, %weight_2_22_group2 = "atlas.virtual_restore"(%s460, %weight_2_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s462, %weight_handle_group2_2_22 = "atlas.virtual_mxu_load_weight"(%s461, %weight_2_22_group2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s463, %acc_0_2_22 = "atlas.virtual_mxu_accumulate"(%s462, %packed_0_22_group2, %weight_handle_group2_2_22, %acc_0_2_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s464, %acc_1_2_22 = "atlas.virtual_mxu_accumulate"(%s463, %packed_1_22_group2, %weight_handle_group2_2_22, %acc_1_2_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s465, %weight_3_22_group2 = "atlas.virtual_restore"(%s464, %weight_3_22_slot) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s466, %weight_handle_group2_3_22 = "atlas.virtual_mxu_load_weight"(%s465, %weight_3_22_group2) {unit = 1 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<1>)
    %s467, %acc_0_3_22 = "atlas.virtual_mxu_accumulate"(%s466, %packed_0_22_group2, %weight_handle_group2_3_22, %acc_0_3_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %s468, %acc_1_3_22 = "atlas.virtual_mxu_accumulate"(%s467, %packed_1_22_group2, %weight_handle_group2_3_22, %acc_1_3_21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<1>, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>)
    %scale_0_group2 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s469, %raw_result_0_2 = "atlas.virtual_mxu_readout_bf16"(%s468, %acc_0_2_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_2 = "atlas.virtual_vpu_binary"(%raw_result_0_2, %scale_0_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s470 = "atlas.virtual_save"(%s469, %gate_output_0_2_slot, %gate_output_0_2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s471, %raw_result_0_3 = "atlas.virtual_mxu_readout_bf16"(%s470, %acc_0_3_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_0_3 = "atlas.virtual_vpu_binary"(%raw_result_0_3, %scale_0_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s472 = "atlas.virtual_save"(%s471, %gate_output_0_3_slot, %gate_output_0_3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %scale_1_group2 = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s473, %raw_result_1_2 = "atlas.virtual_mxu_readout_bf16"(%s472, %acc_1_2_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_2 = "atlas.virtual_vpu_binary"(%raw_result_1_2, %scale_1_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s474 = "atlas.virtual_save"(%s473, %gate_output_1_2_slot, %gate_output_1_2) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    %s475, %raw_result_1_3 = "atlas.virtual_mxu_readout_bf16"(%s474, %acc_1_3_22) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<1>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %gate_output_1_3 = "atlas.virtual_vpu_binary"(%raw_result_1_3, %scale_1_group2) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s476 = "atlas.virtual_save"(%s475, %gate_output_1_3_slot, %gate_output_1_3) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s476 : !atlas.virtual_state
  }
}
