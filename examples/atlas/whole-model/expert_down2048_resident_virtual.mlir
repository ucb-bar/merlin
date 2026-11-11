// Pretrained down M32/N32/K2048; resident virtual boundary.
// Source fixture sha256 c801514021d1db8749f9e842f4e27486fa1ffdb20ff6632ad7edaac56abe7ceb
module {
  func.func @expert_down_k2048() -> !atlas.virtual_state attributes {atlas.resident_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %a_slot_0 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_0 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 167936 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_1 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 135680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_1 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_2 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_2 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168448 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_3 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 136704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_3 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_4 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 137216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_4 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 168960 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_5 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 137728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_5 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_6 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 138240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_6 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169472 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_7 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 138752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_7 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_8 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 139264 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_8 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 169984 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_9 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 139776 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_9 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_10 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 140288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_10 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170496 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_11 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 140800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_11 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 170752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_12 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 141312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_12 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171008 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_13 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 141824 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_13 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171264 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_14 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 142336 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_14 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171520 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_15 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 142848 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_15 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 171776 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_16 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 143360 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_16 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172032 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_17 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 143872 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_17 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_18 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 144384 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_18 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172544 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_19 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 144896 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_19 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 172800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_20 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 145408 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_20 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173056 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_21 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 145920 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_21 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_22 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 146432 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_22 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173568 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_23 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 146944 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_23 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 173824 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_24 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 147456 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_24 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174080 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_25 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 147968 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_25 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174336 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_26 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 148480 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_26 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174592 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_27 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 148992 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_27 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 174848 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_28 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 149504 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_28 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175104 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_29 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 150016 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_29 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175360 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_30 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 150528 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_30 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175616 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_31 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 151040 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_31 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 175872 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_32 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 151552 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_32 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176128 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_33 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 152064 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_33 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176384 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_34 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 152576 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_34 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176640 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_35 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 153088 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_35 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 176896 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_36 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 153600 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_36 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177152 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_37 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 154112 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_37 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177408 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_38 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 154624 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_38 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177664 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_39 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 155136 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_39 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 177920 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_40 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 155648 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_40 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178176 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_41 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 156160 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_41 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178432 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_42 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 156672 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_42 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178688 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_43 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 157184 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_43 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 178944 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_44 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 157696 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_44 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179200 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_45 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 158208 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_45 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179456 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_46 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 158720 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_46 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179712 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_47 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 159232 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_47 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 179968 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_48 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 159744 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_48 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180224 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_49 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 160256 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_49 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180480 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_50 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 160768 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_50 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180736 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_51 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161280 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_51 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 180992 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_52 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161792 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_52 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 181248 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_53 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162304 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_53 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 181504 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_54 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162816 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_54 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 181760 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_55 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 163328 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_55 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 182016 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_56 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 163840 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_56 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 182272 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_57 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 164352 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_57 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 182528 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_58 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 164864 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_58 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 182784 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_59 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 165376 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_59 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 183040 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_60 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 165888 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_60 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 183296 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_61 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 166400 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_61 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 183552 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_62 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 166912 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_62 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 183808 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_63 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 167424 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_63 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 184064 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %y_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 184320 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %s1, %a0 = "atlas.virtual_restore"(%s0, %a_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s2, %w0 = "atlas.virtual_restore"(%s1, %w_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed0 = "atlas.virtual_pack_fp8"(%a0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s3, %weight0 = "atlas.virtual_mxu_load_weight"(%s2, %w0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %acc0 = "atlas.virtual_mxu_reset"(%s3, %packed0, %weight0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %a1 = "atlas.virtual_restore"(%s4, %a_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s6, %w1 = "atlas.virtual_restore"(%s5, %w_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed1 = "atlas.virtual_pack_fp8"(%a1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s7, %weight1 = "atlas.virtual_mxu_load_weight"(%s6, %w1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s8, %acc1 = "atlas.virtual_mxu_accumulate"(%s7, %packed1, %weight1, %acc0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %a2 = "atlas.virtual_restore"(%s8, %a_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s10, %w2 = "atlas.virtual_restore"(%s9, %w_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed2 = "atlas.virtual_pack_fp8"(%a2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s11, %weight2 = "atlas.virtual_mxu_load_weight"(%s10, %w2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s12, %acc2 = "atlas.virtual_mxu_accumulate"(%s11, %packed2, %weight2, %acc1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s13, %a3 = "atlas.virtual_restore"(%s12, %a_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s14, %w3 = "atlas.virtual_restore"(%s13, %w_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed3 = "atlas.virtual_pack_fp8"(%a3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s15, %weight3 = "atlas.virtual_mxu_load_weight"(%s14, %w3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s16, %acc3 = "atlas.virtual_mxu_accumulate"(%s15, %packed3, %weight3, %acc2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s17, %a4 = "atlas.virtual_restore"(%s16, %a_slot_4) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s18, %w4 = "atlas.virtual_restore"(%s17, %w_slot_4) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed4 = "atlas.virtual_pack_fp8"(%a4) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s19, %weight4 = "atlas.virtual_mxu_load_weight"(%s18, %w4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s20, %acc4 = "atlas.virtual_mxu_accumulate"(%s19, %packed4, %weight4, %acc3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s21, %a5 = "atlas.virtual_restore"(%s20, %a_slot_5) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s22, %w5 = "atlas.virtual_restore"(%s21, %w_slot_5) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed5 = "atlas.virtual_pack_fp8"(%a5) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s23, %weight5 = "atlas.virtual_mxu_load_weight"(%s22, %w5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s24, %acc5 = "atlas.virtual_mxu_accumulate"(%s23, %packed5, %weight5, %acc4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s25, %a6 = "atlas.virtual_restore"(%s24, %a_slot_6) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s26, %w6 = "atlas.virtual_restore"(%s25, %w_slot_6) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed6 = "atlas.virtual_pack_fp8"(%a6) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s27, %weight6 = "atlas.virtual_mxu_load_weight"(%s26, %w6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s28, %acc6 = "atlas.virtual_mxu_accumulate"(%s27, %packed6, %weight6, %acc5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s29, %a7 = "atlas.virtual_restore"(%s28, %a_slot_7) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s30, %w7 = "atlas.virtual_restore"(%s29, %w_slot_7) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed7 = "atlas.virtual_pack_fp8"(%a7) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s31, %weight7 = "atlas.virtual_mxu_load_weight"(%s30, %w7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s32, %acc7 = "atlas.virtual_mxu_accumulate"(%s31, %packed7, %weight7, %acc6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s33, %a8 = "atlas.virtual_restore"(%s32, %a_slot_8) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s34, %w8 = "atlas.virtual_restore"(%s33, %w_slot_8) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed8 = "atlas.virtual_pack_fp8"(%a8) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s35, %weight8 = "atlas.virtual_mxu_load_weight"(%s34, %w8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s36, %acc8 = "atlas.virtual_mxu_accumulate"(%s35, %packed8, %weight8, %acc7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s37, %a9 = "atlas.virtual_restore"(%s36, %a_slot_9) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s38, %w9 = "atlas.virtual_restore"(%s37, %w_slot_9) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed9 = "atlas.virtual_pack_fp8"(%a9) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s39, %weight9 = "atlas.virtual_mxu_load_weight"(%s38, %w9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s40, %acc9 = "atlas.virtual_mxu_accumulate"(%s39, %packed9, %weight9, %acc8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s41, %a10 = "atlas.virtual_restore"(%s40, %a_slot_10) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s42, %w10 = "atlas.virtual_restore"(%s41, %w_slot_10) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed10 = "atlas.virtual_pack_fp8"(%a10) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s43, %weight10 = "atlas.virtual_mxu_load_weight"(%s42, %w10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s44, %acc10 = "atlas.virtual_mxu_accumulate"(%s43, %packed10, %weight10, %acc9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s45, %a11 = "atlas.virtual_restore"(%s44, %a_slot_11) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s46, %w11 = "atlas.virtual_restore"(%s45, %w_slot_11) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed11 = "atlas.virtual_pack_fp8"(%a11) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s47, %weight11 = "atlas.virtual_mxu_load_weight"(%s46, %w11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s48, %acc11 = "atlas.virtual_mxu_accumulate"(%s47, %packed11, %weight11, %acc10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s49, %a12 = "atlas.virtual_restore"(%s48, %a_slot_12) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s50, %w12 = "atlas.virtual_restore"(%s49, %w_slot_12) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed12 = "atlas.virtual_pack_fp8"(%a12) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s51, %weight12 = "atlas.virtual_mxu_load_weight"(%s50, %w12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s52, %acc12 = "atlas.virtual_mxu_accumulate"(%s51, %packed12, %weight12, %acc11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s53, %a13 = "atlas.virtual_restore"(%s52, %a_slot_13) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s54, %w13 = "atlas.virtual_restore"(%s53, %w_slot_13) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed13 = "atlas.virtual_pack_fp8"(%a13) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s55, %weight13 = "atlas.virtual_mxu_load_weight"(%s54, %w13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s56, %acc13 = "atlas.virtual_mxu_accumulate"(%s55, %packed13, %weight13, %acc12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s57, %a14 = "atlas.virtual_restore"(%s56, %a_slot_14) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s58, %w14 = "atlas.virtual_restore"(%s57, %w_slot_14) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed14 = "atlas.virtual_pack_fp8"(%a14) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s59, %weight14 = "atlas.virtual_mxu_load_weight"(%s58, %w14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s60, %acc14 = "atlas.virtual_mxu_accumulate"(%s59, %packed14, %weight14, %acc13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s61, %a15 = "atlas.virtual_restore"(%s60, %a_slot_15) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s62, %w15 = "atlas.virtual_restore"(%s61, %w_slot_15) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed15 = "atlas.virtual_pack_fp8"(%a15) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s63, %weight15 = "atlas.virtual_mxu_load_weight"(%s62, %w15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s64, %acc15 = "atlas.virtual_mxu_accumulate"(%s63, %packed15, %weight15, %acc14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s65, %a16 = "atlas.virtual_restore"(%s64, %a_slot_16) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s66, %w16 = "atlas.virtual_restore"(%s65, %w_slot_16) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed16 = "atlas.virtual_pack_fp8"(%a16) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s67, %weight16 = "atlas.virtual_mxu_load_weight"(%s66, %w16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s68, %acc16 = "atlas.virtual_mxu_accumulate"(%s67, %packed16, %weight16, %acc15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s69, %a17 = "atlas.virtual_restore"(%s68, %a_slot_17) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s70, %w17 = "atlas.virtual_restore"(%s69, %w_slot_17) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed17 = "atlas.virtual_pack_fp8"(%a17) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s71, %weight17 = "atlas.virtual_mxu_load_weight"(%s70, %w17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s72, %acc17 = "atlas.virtual_mxu_accumulate"(%s71, %packed17, %weight17, %acc16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s73, %a18 = "atlas.virtual_restore"(%s72, %a_slot_18) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s74, %w18 = "atlas.virtual_restore"(%s73, %w_slot_18) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed18 = "atlas.virtual_pack_fp8"(%a18) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s75, %weight18 = "atlas.virtual_mxu_load_weight"(%s74, %w18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s76, %acc18 = "atlas.virtual_mxu_accumulate"(%s75, %packed18, %weight18, %acc17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s77, %a19 = "atlas.virtual_restore"(%s76, %a_slot_19) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s78, %w19 = "atlas.virtual_restore"(%s77, %w_slot_19) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed19 = "atlas.virtual_pack_fp8"(%a19) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s79, %weight19 = "atlas.virtual_mxu_load_weight"(%s78, %w19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s80, %acc19 = "atlas.virtual_mxu_accumulate"(%s79, %packed19, %weight19, %acc18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s81, %a20 = "atlas.virtual_restore"(%s80, %a_slot_20) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s82, %w20 = "atlas.virtual_restore"(%s81, %w_slot_20) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed20 = "atlas.virtual_pack_fp8"(%a20) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s83, %weight20 = "atlas.virtual_mxu_load_weight"(%s82, %w20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s84, %acc20 = "atlas.virtual_mxu_accumulate"(%s83, %packed20, %weight20, %acc19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s85, %a21 = "atlas.virtual_restore"(%s84, %a_slot_21) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s86, %w21 = "atlas.virtual_restore"(%s85, %w_slot_21) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed21 = "atlas.virtual_pack_fp8"(%a21) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s87, %weight21 = "atlas.virtual_mxu_load_weight"(%s86, %w21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s88, %acc21 = "atlas.virtual_mxu_accumulate"(%s87, %packed21, %weight21, %acc20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s89, %a22 = "atlas.virtual_restore"(%s88, %a_slot_22) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s90, %w22 = "atlas.virtual_restore"(%s89, %w_slot_22) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed22 = "atlas.virtual_pack_fp8"(%a22) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s91, %weight22 = "atlas.virtual_mxu_load_weight"(%s90, %w22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s92, %acc22 = "atlas.virtual_mxu_accumulate"(%s91, %packed22, %weight22, %acc21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s93, %a23 = "atlas.virtual_restore"(%s92, %a_slot_23) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s94, %w23 = "atlas.virtual_restore"(%s93, %w_slot_23) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed23 = "atlas.virtual_pack_fp8"(%a23) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s95, %weight23 = "atlas.virtual_mxu_load_weight"(%s94, %w23) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s96, %acc23 = "atlas.virtual_mxu_accumulate"(%s95, %packed23, %weight23, %acc22) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s97, %a24 = "atlas.virtual_restore"(%s96, %a_slot_24) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s98, %w24 = "atlas.virtual_restore"(%s97, %w_slot_24) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed24 = "atlas.virtual_pack_fp8"(%a24) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s99, %weight24 = "atlas.virtual_mxu_load_weight"(%s98, %w24) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s100, %acc24 = "atlas.virtual_mxu_accumulate"(%s99, %packed24, %weight24, %acc23) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s101, %a25 = "atlas.virtual_restore"(%s100, %a_slot_25) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s102, %w25 = "atlas.virtual_restore"(%s101, %w_slot_25) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed25 = "atlas.virtual_pack_fp8"(%a25) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s103, %weight25 = "atlas.virtual_mxu_load_weight"(%s102, %w25) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s104, %acc25 = "atlas.virtual_mxu_accumulate"(%s103, %packed25, %weight25, %acc24) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s105, %a26 = "atlas.virtual_restore"(%s104, %a_slot_26) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s106, %w26 = "atlas.virtual_restore"(%s105, %w_slot_26) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed26 = "atlas.virtual_pack_fp8"(%a26) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s107, %weight26 = "atlas.virtual_mxu_load_weight"(%s106, %w26) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s108, %acc26 = "atlas.virtual_mxu_accumulate"(%s107, %packed26, %weight26, %acc25) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s109, %a27 = "atlas.virtual_restore"(%s108, %a_slot_27) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s110, %w27 = "atlas.virtual_restore"(%s109, %w_slot_27) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed27 = "atlas.virtual_pack_fp8"(%a27) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s111, %weight27 = "atlas.virtual_mxu_load_weight"(%s110, %w27) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s112, %acc27 = "atlas.virtual_mxu_accumulate"(%s111, %packed27, %weight27, %acc26) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s113, %a28 = "atlas.virtual_restore"(%s112, %a_slot_28) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s114, %w28 = "atlas.virtual_restore"(%s113, %w_slot_28) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed28 = "atlas.virtual_pack_fp8"(%a28) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s115, %weight28 = "atlas.virtual_mxu_load_weight"(%s114, %w28) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s116, %acc28 = "atlas.virtual_mxu_accumulate"(%s115, %packed28, %weight28, %acc27) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s117, %a29 = "atlas.virtual_restore"(%s116, %a_slot_29) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s118, %w29 = "atlas.virtual_restore"(%s117, %w_slot_29) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed29 = "atlas.virtual_pack_fp8"(%a29) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s119, %weight29 = "atlas.virtual_mxu_load_weight"(%s118, %w29) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s120, %acc29 = "atlas.virtual_mxu_accumulate"(%s119, %packed29, %weight29, %acc28) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s121, %a30 = "atlas.virtual_restore"(%s120, %a_slot_30) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s122, %w30 = "atlas.virtual_restore"(%s121, %w_slot_30) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed30 = "atlas.virtual_pack_fp8"(%a30) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s123, %weight30 = "atlas.virtual_mxu_load_weight"(%s122, %w30) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s124, %acc30 = "atlas.virtual_mxu_accumulate"(%s123, %packed30, %weight30, %acc29) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s125, %a31 = "atlas.virtual_restore"(%s124, %a_slot_31) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s126, %w31 = "atlas.virtual_restore"(%s125, %w_slot_31) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed31 = "atlas.virtual_pack_fp8"(%a31) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s127, %weight31 = "atlas.virtual_mxu_load_weight"(%s126, %w31) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s128, %acc31 = "atlas.virtual_mxu_accumulate"(%s127, %packed31, %weight31, %acc30) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s129, %a32 = "atlas.virtual_restore"(%s128, %a_slot_32) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s130, %w32 = "atlas.virtual_restore"(%s129, %w_slot_32) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed32 = "atlas.virtual_pack_fp8"(%a32) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s131, %weight32 = "atlas.virtual_mxu_load_weight"(%s130, %w32) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s132, %acc32 = "atlas.virtual_mxu_accumulate"(%s131, %packed32, %weight32, %acc31) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s133, %a33 = "atlas.virtual_restore"(%s132, %a_slot_33) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s134, %w33 = "atlas.virtual_restore"(%s133, %w_slot_33) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed33 = "atlas.virtual_pack_fp8"(%a33) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s135, %weight33 = "atlas.virtual_mxu_load_weight"(%s134, %w33) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s136, %acc33 = "atlas.virtual_mxu_accumulate"(%s135, %packed33, %weight33, %acc32) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s137, %a34 = "atlas.virtual_restore"(%s136, %a_slot_34) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s138, %w34 = "atlas.virtual_restore"(%s137, %w_slot_34) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed34 = "atlas.virtual_pack_fp8"(%a34) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s139, %weight34 = "atlas.virtual_mxu_load_weight"(%s138, %w34) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s140, %acc34 = "atlas.virtual_mxu_accumulate"(%s139, %packed34, %weight34, %acc33) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s141, %a35 = "atlas.virtual_restore"(%s140, %a_slot_35) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s142, %w35 = "atlas.virtual_restore"(%s141, %w_slot_35) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed35 = "atlas.virtual_pack_fp8"(%a35) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s143, %weight35 = "atlas.virtual_mxu_load_weight"(%s142, %w35) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s144, %acc35 = "atlas.virtual_mxu_accumulate"(%s143, %packed35, %weight35, %acc34) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s145, %a36 = "atlas.virtual_restore"(%s144, %a_slot_36) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s146, %w36 = "atlas.virtual_restore"(%s145, %w_slot_36) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed36 = "atlas.virtual_pack_fp8"(%a36) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s147, %weight36 = "atlas.virtual_mxu_load_weight"(%s146, %w36) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s148, %acc36 = "atlas.virtual_mxu_accumulate"(%s147, %packed36, %weight36, %acc35) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s149, %a37 = "atlas.virtual_restore"(%s148, %a_slot_37) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s150, %w37 = "atlas.virtual_restore"(%s149, %w_slot_37) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed37 = "atlas.virtual_pack_fp8"(%a37) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s151, %weight37 = "atlas.virtual_mxu_load_weight"(%s150, %w37) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s152, %acc37 = "atlas.virtual_mxu_accumulate"(%s151, %packed37, %weight37, %acc36) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s153, %a38 = "atlas.virtual_restore"(%s152, %a_slot_38) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s154, %w38 = "atlas.virtual_restore"(%s153, %w_slot_38) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed38 = "atlas.virtual_pack_fp8"(%a38) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s155, %weight38 = "atlas.virtual_mxu_load_weight"(%s154, %w38) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s156, %acc38 = "atlas.virtual_mxu_accumulate"(%s155, %packed38, %weight38, %acc37) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s157, %a39 = "atlas.virtual_restore"(%s156, %a_slot_39) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s158, %w39 = "atlas.virtual_restore"(%s157, %w_slot_39) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed39 = "atlas.virtual_pack_fp8"(%a39) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s159, %weight39 = "atlas.virtual_mxu_load_weight"(%s158, %w39) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s160, %acc39 = "atlas.virtual_mxu_accumulate"(%s159, %packed39, %weight39, %acc38) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s161, %a40 = "atlas.virtual_restore"(%s160, %a_slot_40) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s162, %w40 = "atlas.virtual_restore"(%s161, %w_slot_40) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed40 = "atlas.virtual_pack_fp8"(%a40) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s163, %weight40 = "atlas.virtual_mxu_load_weight"(%s162, %w40) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s164, %acc40 = "atlas.virtual_mxu_accumulate"(%s163, %packed40, %weight40, %acc39) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s165, %a41 = "atlas.virtual_restore"(%s164, %a_slot_41) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s166, %w41 = "atlas.virtual_restore"(%s165, %w_slot_41) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed41 = "atlas.virtual_pack_fp8"(%a41) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s167, %weight41 = "atlas.virtual_mxu_load_weight"(%s166, %w41) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s168, %acc41 = "atlas.virtual_mxu_accumulate"(%s167, %packed41, %weight41, %acc40) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s169, %a42 = "atlas.virtual_restore"(%s168, %a_slot_42) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s170, %w42 = "atlas.virtual_restore"(%s169, %w_slot_42) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed42 = "atlas.virtual_pack_fp8"(%a42) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s171, %weight42 = "atlas.virtual_mxu_load_weight"(%s170, %w42) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s172, %acc42 = "atlas.virtual_mxu_accumulate"(%s171, %packed42, %weight42, %acc41) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s173, %a43 = "atlas.virtual_restore"(%s172, %a_slot_43) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s174, %w43 = "atlas.virtual_restore"(%s173, %w_slot_43) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed43 = "atlas.virtual_pack_fp8"(%a43) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s175, %weight43 = "atlas.virtual_mxu_load_weight"(%s174, %w43) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s176, %acc43 = "atlas.virtual_mxu_accumulate"(%s175, %packed43, %weight43, %acc42) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s177, %a44 = "atlas.virtual_restore"(%s176, %a_slot_44) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s178, %w44 = "atlas.virtual_restore"(%s177, %w_slot_44) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed44 = "atlas.virtual_pack_fp8"(%a44) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s179, %weight44 = "atlas.virtual_mxu_load_weight"(%s178, %w44) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s180, %acc44 = "atlas.virtual_mxu_accumulate"(%s179, %packed44, %weight44, %acc43) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s181, %a45 = "atlas.virtual_restore"(%s180, %a_slot_45) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s182, %w45 = "atlas.virtual_restore"(%s181, %w_slot_45) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed45 = "atlas.virtual_pack_fp8"(%a45) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s183, %weight45 = "atlas.virtual_mxu_load_weight"(%s182, %w45) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s184, %acc45 = "atlas.virtual_mxu_accumulate"(%s183, %packed45, %weight45, %acc44) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s185, %a46 = "atlas.virtual_restore"(%s184, %a_slot_46) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s186, %w46 = "atlas.virtual_restore"(%s185, %w_slot_46) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed46 = "atlas.virtual_pack_fp8"(%a46) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s187, %weight46 = "atlas.virtual_mxu_load_weight"(%s186, %w46) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s188, %acc46 = "atlas.virtual_mxu_accumulate"(%s187, %packed46, %weight46, %acc45) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s189, %a47 = "atlas.virtual_restore"(%s188, %a_slot_47) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s190, %w47 = "atlas.virtual_restore"(%s189, %w_slot_47) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed47 = "atlas.virtual_pack_fp8"(%a47) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s191, %weight47 = "atlas.virtual_mxu_load_weight"(%s190, %w47) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s192, %acc47 = "atlas.virtual_mxu_accumulate"(%s191, %packed47, %weight47, %acc46) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s193, %a48 = "atlas.virtual_restore"(%s192, %a_slot_48) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s194, %w48 = "atlas.virtual_restore"(%s193, %w_slot_48) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed48 = "atlas.virtual_pack_fp8"(%a48) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s195, %weight48 = "atlas.virtual_mxu_load_weight"(%s194, %w48) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s196, %acc48 = "atlas.virtual_mxu_accumulate"(%s195, %packed48, %weight48, %acc47) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s197, %a49 = "atlas.virtual_restore"(%s196, %a_slot_49) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s198, %w49 = "atlas.virtual_restore"(%s197, %w_slot_49) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed49 = "atlas.virtual_pack_fp8"(%a49) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s199, %weight49 = "atlas.virtual_mxu_load_weight"(%s198, %w49) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s200, %acc49 = "atlas.virtual_mxu_accumulate"(%s199, %packed49, %weight49, %acc48) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s201, %a50 = "atlas.virtual_restore"(%s200, %a_slot_50) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s202, %w50 = "atlas.virtual_restore"(%s201, %w_slot_50) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed50 = "atlas.virtual_pack_fp8"(%a50) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s203, %weight50 = "atlas.virtual_mxu_load_weight"(%s202, %w50) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s204, %acc50 = "atlas.virtual_mxu_accumulate"(%s203, %packed50, %weight50, %acc49) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s205, %a51 = "atlas.virtual_restore"(%s204, %a_slot_51) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s206, %w51 = "atlas.virtual_restore"(%s205, %w_slot_51) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed51 = "atlas.virtual_pack_fp8"(%a51) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s207, %weight51 = "atlas.virtual_mxu_load_weight"(%s206, %w51) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s208, %acc51 = "atlas.virtual_mxu_accumulate"(%s207, %packed51, %weight51, %acc50) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s209, %a52 = "atlas.virtual_restore"(%s208, %a_slot_52) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s210, %w52 = "atlas.virtual_restore"(%s209, %w_slot_52) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed52 = "atlas.virtual_pack_fp8"(%a52) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s211, %weight52 = "atlas.virtual_mxu_load_weight"(%s210, %w52) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s212, %acc52 = "atlas.virtual_mxu_accumulate"(%s211, %packed52, %weight52, %acc51) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s213, %a53 = "atlas.virtual_restore"(%s212, %a_slot_53) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s214, %w53 = "atlas.virtual_restore"(%s213, %w_slot_53) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed53 = "atlas.virtual_pack_fp8"(%a53) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s215, %weight53 = "atlas.virtual_mxu_load_weight"(%s214, %w53) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s216, %acc53 = "atlas.virtual_mxu_accumulate"(%s215, %packed53, %weight53, %acc52) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s217, %a54 = "atlas.virtual_restore"(%s216, %a_slot_54) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s218, %w54 = "atlas.virtual_restore"(%s217, %w_slot_54) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed54 = "atlas.virtual_pack_fp8"(%a54) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s219, %weight54 = "atlas.virtual_mxu_load_weight"(%s218, %w54) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s220, %acc54 = "atlas.virtual_mxu_accumulate"(%s219, %packed54, %weight54, %acc53) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s221, %a55 = "atlas.virtual_restore"(%s220, %a_slot_55) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s222, %w55 = "atlas.virtual_restore"(%s221, %w_slot_55) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed55 = "atlas.virtual_pack_fp8"(%a55) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s223, %weight55 = "atlas.virtual_mxu_load_weight"(%s222, %w55) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s224, %acc55 = "atlas.virtual_mxu_accumulate"(%s223, %packed55, %weight55, %acc54) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s225, %a56 = "atlas.virtual_restore"(%s224, %a_slot_56) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s226, %w56 = "atlas.virtual_restore"(%s225, %w_slot_56) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed56 = "atlas.virtual_pack_fp8"(%a56) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s227, %weight56 = "atlas.virtual_mxu_load_weight"(%s226, %w56) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s228, %acc56 = "atlas.virtual_mxu_accumulate"(%s227, %packed56, %weight56, %acc55) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s229, %a57 = "atlas.virtual_restore"(%s228, %a_slot_57) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s230, %w57 = "atlas.virtual_restore"(%s229, %w_slot_57) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed57 = "atlas.virtual_pack_fp8"(%a57) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s231, %weight57 = "atlas.virtual_mxu_load_weight"(%s230, %w57) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s232, %acc57 = "atlas.virtual_mxu_accumulate"(%s231, %packed57, %weight57, %acc56) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s233, %a58 = "atlas.virtual_restore"(%s232, %a_slot_58) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s234, %w58 = "atlas.virtual_restore"(%s233, %w_slot_58) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed58 = "atlas.virtual_pack_fp8"(%a58) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s235, %weight58 = "atlas.virtual_mxu_load_weight"(%s234, %w58) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s236, %acc58 = "atlas.virtual_mxu_accumulate"(%s235, %packed58, %weight58, %acc57) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s237, %a59 = "atlas.virtual_restore"(%s236, %a_slot_59) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s238, %w59 = "atlas.virtual_restore"(%s237, %w_slot_59) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed59 = "atlas.virtual_pack_fp8"(%a59) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s239, %weight59 = "atlas.virtual_mxu_load_weight"(%s238, %w59) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s240, %acc59 = "atlas.virtual_mxu_accumulate"(%s239, %packed59, %weight59, %acc58) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s241, %a60 = "atlas.virtual_restore"(%s240, %a_slot_60) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s242, %w60 = "atlas.virtual_restore"(%s241, %w_slot_60) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed60 = "atlas.virtual_pack_fp8"(%a60) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s243, %weight60 = "atlas.virtual_mxu_load_weight"(%s242, %w60) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s244, %acc60 = "atlas.virtual_mxu_accumulate"(%s243, %packed60, %weight60, %acc59) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s245, %a61 = "atlas.virtual_restore"(%s244, %a_slot_61) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s246, %w61 = "atlas.virtual_restore"(%s245, %w_slot_61) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed61 = "atlas.virtual_pack_fp8"(%a61) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s247, %weight61 = "atlas.virtual_mxu_load_weight"(%s246, %w61) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s248, %acc61 = "atlas.virtual_mxu_accumulate"(%s247, %packed61, %weight61, %acc60) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s249, %a62 = "atlas.virtual_restore"(%s248, %a_slot_62) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s250, %w62 = "atlas.virtual_restore"(%s249, %w_slot_62) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed62 = "atlas.virtual_pack_fp8"(%a62) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s251, %weight62 = "atlas.virtual_mxu_load_weight"(%s250, %w62) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s252, %acc62 = "atlas.virtual_mxu_accumulate"(%s251, %packed62, %weight62, %acc61) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s253, %a63 = "atlas.virtual_restore"(%s252, %a_slot_63) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %s254, %w63 = "atlas.virtual_restore"(%s253, %w_slot_63) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %packed63 = "atlas.virtual_pack_fp8"(%a63) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s255, %weight63 = "atlas.virtual_mxu_load_weight"(%s254, %w63) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s256, %acc63 = "atlas.virtual_mxu_accumulate"(%s255, %packed63, %weight63, %acc62) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s257, %dot = "atlas.virtual_mxu_readout_bf16"(%s256, %acc63) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %factor = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %y = "atlas.virtual_vpu_binary"(%dot, %factor) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s258 = "atlas.virtual_save"(%s257, %y_slot, %y) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s258 : !atlas.virtual_state
  }
}
