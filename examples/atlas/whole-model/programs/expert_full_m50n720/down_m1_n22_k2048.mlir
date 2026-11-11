// Ordered down K2048 from 64 on-device BF16 SiLU x up tiles.
// Down weight fixture sha256 dca6cd4e92d4765563c0752407c5a579329b42dcb5a79acd98f70b69b168ae2b
module {
  func.func @expert_down_m1_n22_k2048() -> !atlas.virtual_state attributes {atlas.resident_vmem, atlas.resident_full_vmem} {
    %s0 = "atlas.virtual_start"() : () -> !atlas.virtual_state
    %a_slot_0 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 160512 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_0 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_1 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161024 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_1 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135424 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_2 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 161536 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_2 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_3 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162048 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_3 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 135936 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_4 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 162560 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_4 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 136192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_5 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 163072 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_5 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 136448 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_6 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 163584 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_6 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 136704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_7 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 164096 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_7 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 136960 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_8 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 164608 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_8 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 137216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_9 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 165120 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_9 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 137472 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_10 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 165632 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_10 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 137728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_11 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 166144 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_11 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 137984 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_12 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 166656 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_12 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 138240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_13 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 167168 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_13 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 138496 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_14 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 167680 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_14 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 138752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_15 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 168192 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_15 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 139008 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_16 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 168704 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_16 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 139264 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_17 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 169216 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_17 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 139520 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_18 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 169728 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_18 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 139776 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_19 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 170240 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_19 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 140032 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_20 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 170752 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_20 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 140288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_21 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 171264 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_21 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 140544 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_22 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 171776 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_22 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 140800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_23 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 172288 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_23 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 141056 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_24 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 172800 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_24 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 141312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_25 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 173312 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_25 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 141568 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_26 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 173824 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_26 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 141824 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_27 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 174336 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_27 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 142080 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_28 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 174848 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_28 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 142336 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_29 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 175360 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_29 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 142592 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_30 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 175872 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_30 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 142848 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_31 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 176384 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_31 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 143104 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_32 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 176896 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_32 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 143360 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_33 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 177408 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_33 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 143616 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_34 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 177920 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_34 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 143872 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_35 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 178432 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_35 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 144128 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_36 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 178944 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_36 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 144384 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_37 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 179456 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_37 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 144640 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_38 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 179968 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_38 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 144896 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_39 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 180480 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_39 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 145152 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_40 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 180992 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_40 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 145408 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_41 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 181504 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_41 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 145664 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_42 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 182016 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_42 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 145920 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_43 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 182528 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_43 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 146176 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_44 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 183040 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_44 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 146432 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_45 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 183552 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_45 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 146688 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_46 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 184064 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_46 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 146944 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_47 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 184576 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_47 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147200 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_48 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 185088 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_48 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147456 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_49 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 185600 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_49 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147712 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_50 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 186112 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_50 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 147968 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_51 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 186624 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_51 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148224 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_52 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 187136 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_52 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148480 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_53 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 187648 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_53 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148736 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_54 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 188160 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_54 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 148992 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_55 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 188672 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_55 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149248 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_56 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 189184 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_56 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149504 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_57 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 189696 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_57 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 149760 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_58 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 190208 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_58 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150016 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_59 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 190720 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_59 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150272 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_60 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 191232 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_60 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150528 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_61 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 191744 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_61 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 150784 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_62 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 192256 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_62 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151040 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %a_slot_63 = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 192768 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %w_slot_63 = "atlas.virtual_slot"() {kind = "fp8", words = 256 : i32, slot_word = 151296 : i32, purpose = "input", pinned = true} : () -> !atlas.virtual_spill
    %y_slot = "atlas.virtual_slot"() {kind = "bf16", words = 512 : i32, slot_word = 219648 : i32, purpose = "output", pinned = true} : () -> !atlas.virtual_spill
    %scale = "atlas.virtual_vpu_splat"() {bits = 14208 : i32} : () -> !atlas.virtual_bf16
    %s1, %a0 = "atlas.virtual_restore"(%s0, %a_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p0 = "atlas.virtual_pack_fp8"(%a0) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s2, %w0 = "atlas.virtual_restore"(%s1, %w_slot_0) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s3, %m0 = "atlas.virtual_mxu_load_weight"(%s2, %w0) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s4, %acc0 = "atlas.virtual_mxu_reset"(%s3, %p0, %m0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s5, %a1 = "atlas.virtual_restore"(%s4, %a_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p1 = "atlas.virtual_pack_fp8"(%a1) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s6, %w1 = "atlas.virtual_restore"(%s5, %w_slot_1) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s7, %m1 = "atlas.virtual_mxu_load_weight"(%s6, %w1) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s8, %acc1 = "atlas.virtual_mxu_accumulate"(%s7, %p1, %m1, %acc0) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s9, %a2 = "atlas.virtual_restore"(%s8, %a_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p2 = "atlas.virtual_pack_fp8"(%a2) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s10, %w2 = "atlas.virtual_restore"(%s9, %w_slot_2) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s11, %m2 = "atlas.virtual_mxu_load_weight"(%s10, %w2) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s12, %acc2 = "atlas.virtual_mxu_accumulate"(%s11, %p2, %m2, %acc1) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s13, %a3 = "atlas.virtual_restore"(%s12, %a_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p3 = "atlas.virtual_pack_fp8"(%a3) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s14, %w3 = "atlas.virtual_restore"(%s13, %w_slot_3) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s15, %m3 = "atlas.virtual_mxu_load_weight"(%s14, %w3) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s16, %acc3 = "atlas.virtual_mxu_accumulate"(%s15, %p3, %m3, %acc2) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s17, %a4 = "atlas.virtual_restore"(%s16, %a_slot_4) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p4 = "atlas.virtual_pack_fp8"(%a4) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s18, %w4 = "atlas.virtual_restore"(%s17, %w_slot_4) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s19, %m4 = "atlas.virtual_mxu_load_weight"(%s18, %w4) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s20, %acc4 = "atlas.virtual_mxu_accumulate"(%s19, %p4, %m4, %acc3) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s21, %a5 = "atlas.virtual_restore"(%s20, %a_slot_5) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p5 = "atlas.virtual_pack_fp8"(%a5) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s22, %w5 = "atlas.virtual_restore"(%s21, %w_slot_5) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s23, %m5 = "atlas.virtual_mxu_load_weight"(%s22, %w5) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s24, %acc5 = "atlas.virtual_mxu_accumulate"(%s23, %p5, %m5, %acc4) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s25, %a6 = "atlas.virtual_restore"(%s24, %a_slot_6) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p6 = "atlas.virtual_pack_fp8"(%a6) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s26, %w6 = "atlas.virtual_restore"(%s25, %w_slot_6) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s27, %m6 = "atlas.virtual_mxu_load_weight"(%s26, %w6) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s28, %acc6 = "atlas.virtual_mxu_accumulate"(%s27, %p6, %m6, %acc5) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s29, %a7 = "atlas.virtual_restore"(%s28, %a_slot_7) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p7 = "atlas.virtual_pack_fp8"(%a7) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s30, %w7 = "atlas.virtual_restore"(%s29, %w_slot_7) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s31, %m7 = "atlas.virtual_mxu_load_weight"(%s30, %w7) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s32, %acc7 = "atlas.virtual_mxu_accumulate"(%s31, %p7, %m7, %acc6) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s33, %a8 = "atlas.virtual_restore"(%s32, %a_slot_8) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p8 = "atlas.virtual_pack_fp8"(%a8) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s34, %w8 = "atlas.virtual_restore"(%s33, %w_slot_8) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s35, %m8 = "atlas.virtual_mxu_load_weight"(%s34, %w8) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s36, %acc8 = "atlas.virtual_mxu_accumulate"(%s35, %p8, %m8, %acc7) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s37, %a9 = "atlas.virtual_restore"(%s36, %a_slot_9) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p9 = "atlas.virtual_pack_fp8"(%a9) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s38, %w9 = "atlas.virtual_restore"(%s37, %w_slot_9) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s39, %m9 = "atlas.virtual_mxu_load_weight"(%s38, %w9) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s40, %acc9 = "atlas.virtual_mxu_accumulate"(%s39, %p9, %m9, %acc8) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s41, %a10 = "atlas.virtual_restore"(%s40, %a_slot_10) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p10 = "atlas.virtual_pack_fp8"(%a10) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s42, %w10 = "atlas.virtual_restore"(%s41, %w_slot_10) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s43, %m10 = "atlas.virtual_mxu_load_weight"(%s42, %w10) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s44, %acc10 = "atlas.virtual_mxu_accumulate"(%s43, %p10, %m10, %acc9) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s45, %a11 = "atlas.virtual_restore"(%s44, %a_slot_11) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p11 = "atlas.virtual_pack_fp8"(%a11) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s46, %w11 = "atlas.virtual_restore"(%s45, %w_slot_11) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s47, %m11 = "atlas.virtual_mxu_load_weight"(%s46, %w11) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s48, %acc11 = "atlas.virtual_mxu_accumulate"(%s47, %p11, %m11, %acc10) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s49, %a12 = "atlas.virtual_restore"(%s48, %a_slot_12) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p12 = "atlas.virtual_pack_fp8"(%a12) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s50, %w12 = "atlas.virtual_restore"(%s49, %w_slot_12) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s51, %m12 = "atlas.virtual_mxu_load_weight"(%s50, %w12) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s52, %acc12 = "atlas.virtual_mxu_accumulate"(%s51, %p12, %m12, %acc11) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s53, %a13 = "atlas.virtual_restore"(%s52, %a_slot_13) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p13 = "atlas.virtual_pack_fp8"(%a13) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s54, %w13 = "atlas.virtual_restore"(%s53, %w_slot_13) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s55, %m13 = "atlas.virtual_mxu_load_weight"(%s54, %w13) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s56, %acc13 = "atlas.virtual_mxu_accumulate"(%s55, %p13, %m13, %acc12) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s57, %a14 = "atlas.virtual_restore"(%s56, %a_slot_14) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p14 = "atlas.virtual_pack_fp8"(%a14) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s58, %w14 = "atlas.virtual_restore"(%s57, %w_slot_14) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s59, %m14 = "atlas.virtual_mxu_load_weight"(%s58, %w14) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s60, %acc14 = "atlas.virtual_mxu_accumulate"(%s59, %p14, %m14, %acc13) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s61, %a15 = "atlas.virtual_restore"(%s60, %a_slot_15) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p15 = "atlas.virtual_pack_fp8"(%a15) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s62, %w15 = "atlas.virtual_restore"(%s61, %w_slot_15) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s63, %m15 = "atlas.virtual_mxu_load_weight"(%s62, %w15) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s64, %acc15 = "atlas.virtual_mxu_accumulate"(%s63, %p15, %m15, %acc14) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s65, %a16 = "atlas.virtual_restore"(%s64, %a_slot_16) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p16 = "atlas.virtual_pack_fp8"(%a16) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s66, %w16 = "atlas.virtual_restore"(%s65, %w_slot_16) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s67, %m16 = "atlas.virtual_mxu_load_weight"(%s66, %w16) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s68, %acc16 = "atlas.virtual_mxu_accumulate"(%s67, %p16, %m16, %acc15) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s69, %a17 = "atlas.virtual_restore"(%s68, %a_slot_17) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p17 = "atlas.virtual_pack_fp8"(%a17) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s70, %w17 = "atlas.virtual_restore"(%s69, %w_slot_17) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s71, %m17 = "atlas.virtual_mxu_load_weight"(%s70, %w17) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s72, %acc17 = "atlas.virtual_mxu_accumulate"(%s71, %p17, %m17, %acc16) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s73, %a18 = "atlas.virtual_restore"(%s72, %a_slot_18) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p18 = "atlas.virtual_pack_fp8"(%a18) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s74, %w18 = "atlas.virtual_restore"(%s73, %w_slot_18) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s75, %m18 = "atlas.virtual_mxu_load_weight"(%s74, %w18) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s76, %acc18 = "atlas.virtual_mxu_accumulate"(%s75, %p18, %m18, %acc17) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s77, %a19 = "atlas.virtual_restore"(%s76, %a_slot_19) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p19 = "atlas.virtual_pack_fp8"(%a19) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s78, %w19 = "atlas.virtual_restore"(%s77, %w_slot_19) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s79, %m19 = "atlas.virtual_mxu_load_weight"(%s78, %w19) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s80, %acc19 = "atlas.virtual_mxu_accumulate"(%s79, %p19, %m19, %acc18) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s81, %a20 = "atlas.virtual_restore"(%s80, %a_slot_20) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p20 = "atlas.virtual_pack_fp8"(%a20) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s82, %w20 = "atlas.virtual_restore"(%s81, %w_slot_20) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s83, %m20 = "atlas.virtual_mxu_load_weight"(%s82, %w20) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s84, %acc20 = "atlas.virtual_mxu_accumulate"(%s83, %p20, %m20, %acc19) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s85, %a21 = "atlas.virtual_restore"(%s84, %a_slot_21) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p21 = "atlas.virtual_pack_fp8"(%a21) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s86, %w21 = "atlas.virtual_restore"(%s85, %w_slot_21) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s87, %m21 = "atlas.virtual_mxu_load_weight"(%s86, %w21) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s88, %acc21 = "atlas.virtual_mxu_accumulate"(%s87, %p21, %m21, %acc20) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s89, %a22 = "atlas.virtual_restore"(%s88, %a_slot_22) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p22 = "atlas.virtual_pack_fp8"(%a22) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s90, %w22 = "atlas.virtual_restore"(%s89, %w_slot_22) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s91, %m22 = "atlas.virtual_mxu_load_weight"(%s90, %w22) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s92, %acc22 = "atlas.virtual_mxu_accumulate"(%s91, %p22, %m22, %acc21) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s93, %a23 = "atlas.virtual_restore"(%s92, %a_slot_23) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p23 = "atlas.virtual_pack_fp8"(%a23) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s94, %w23 = "atlas.virtual_restore"(%s93, %w_slot_23) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s95, %m23 = "atlas.virtual_mxu_load_weight"(%s94, %w23) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s96, %acc23 = "atlas.virtual_mxu_accumulate"(%s95, %p23, %m23, %acc22) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s97, %a24 = "atlas.virtual_restore"(%s96, %a_slot_24) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p24 = "atlas.virtual_pack_fp8"(%a24) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s98, %w24 = "atlas.virtual_restore"(%s97, %w_slot_24) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s99, %m24 = "atlas.virtual_mxu_load_weight"(%s98, %w24) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s100, %acc24 = "atlas.virtual_mxu_accumulate"(%s99, %p24, %m24, %acc23) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s101, %a25 = "atlas.virtual_restore"(%s100, %a_slot_25) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p25 = "atlas.virtual_pack_fp8"(%a25) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s102, %w25 = "atlas.virtual_restore"(%s101, %w_slot_25) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s103, %m25 = "atlas.virtual_mxu_load_weight"(%s102, %w25) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s104, %acc25 = "atlas.virtual_mxu_accumulate"(%s103, %p25, %m25, %acc24) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s105, %a26 = "atlas.virtual_restore"(%s104, %a_slot_26) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p26 = "atlas.virtual_pack_fp8"(%a26) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s106, %w26 = "atlas.virtual_restore"(%s105, %w_slot_26) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s107, %m26 = "atlas.virtual_mxu_load_weight"(%s106, %w26) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s108, %acc26 = "atlas.virtual_mxu_accumulate"(%s107, %p26, %m26, %acc25) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s109, %a27 = "atlas.virtual_restore"(%s108, %a_slot_27) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p27 = "atlas.virtual_pack_fp8"(%a27) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s110, %w27 = "atlas.virtual_restore"(%s109, %w_slot_27) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s111, %m27 = "atlas.virtual_mxu_load_weight"(%s110, %w27) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s112, %acc27 = "atlas.virtual_mxu_accumulate"(%s111, %p27, %m27, %acc26) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s113, %a28 = "atlas.virtual_restore"(%s112, %a_slot_28) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p28 = "atlas.virtual_pack_fp8"(%a28) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s114, %w28 = "atlas.virtual_restore"(%s113, %w_slot_28) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s115, %m28 = "atlas.virtual_mxu_load_weight"(%s114, %w28) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s116, %acc28 = "atlas.virtual_mxu_accumulate"(%s115, %p28, %m28, %acc27) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s117, %a29 = "atlas.virtual_restore"(%s116, %a_slot_29) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p29 = "atlas.virtual_pack_fp8"(%a29) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s118, %w29 = "atlas.virtual_restore"(%s117, %w_slot_29) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s119, %m29 = "atlas.virtual_mxu_load_weight"(%s118, %w29) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s120, %acc29 = "atlas.virtual_mxu_accumulate"(%s119, %p29, %m29, %acc28) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s121, %a30 = "atlas.virtual_restore"(%s120, %a_slot_30) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p30 = "atlas.virtual_pack_fp8"(%a30) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s122, %w30 = "atlas.virtual_restore"(%s121, %w_slot_30) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s123, %m30 = "atlas.virtual_mxu_load_weight"(%s122, %w30) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s124, %acc30 = "atlas.virtual_mxu_accumulate"(%s123, %p30, %m30, %acc29) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s125, %a31 = "atlas.virtual_restore"(%s124, %a_slot_31) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p31 = "atlas.virtual_pack_fp8"(%a31) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s126, %w31 = "atlas.virtual_restore"(%s125, %w_slot_31) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s127, %m31 = "atlas.virtual_mxu_load_weight"(%s126, %w31) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s128, %acc31 = "atlas.virtual_mxu_accumulate"(%s127, %p31, %m31, %acc30) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s129, %a32 = "atlas.virtual_restore"(%s128, %a_slot_32) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p32 = "atlas.virtual_pack_fp8"(%a32) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s130, %w32 = "atlas.virtual_restore"(%s129, %w_slot_32) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s131, %m32 = "atlas.virtual_mxu_load_weight"(%s130, %w32) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s132, %acc32 = "atlas.virtual_mxu_accumulate"(%s131, %p32, %m32, %acc31) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s133, %a33 = "atlas.virtual_restore"(%s132, %a_slot_33) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p33 = "atlas.virtual_pack_fp8"(%a33) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s134, %w33 = "atlas.virtual_restore"(%s133, %w_slot_33) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s135, %m33 = "atlas.virtual_mxu_load_weight"(%s134, %w33) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s136, %acc33 = "atlas.virtual_mxu_accumulate"(%s135, %p33, %m33, %acc32) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s137, %a34 = "atlas.virtual_restore"(%s136, %a_slot_34) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p34 = "atlas.virtual_pack_fp8"(%a34) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s138, %w34 = "atlas.virtual_restore"(%s137, %w_slot_34) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s139, %m34 = "atlas.virtual_mxu_load_weight"(%s138, %w34) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s140, %acc34 = "atlas.virtual_mxu_accumulate"(%s139, %p34, %m34, %acc33) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s141, %a35 = "atlas.virtual_restore"(%s140, %a_slot_35) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p35 = "atlas.virtual_pack_fp8"(%a35) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s142, %w35 = "atlas.virtual_restore"(%s141, %w_slot_35) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s143, %m35 = "atlas.virtual_mxu_load_weight"(%s142, %w35) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s144, %acc35 = "atlas.virtual_mxu_accumulate"(%s143, %p35, %m35, %acc34) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s145, %a36 = "atlas.virtual_restore"(%s144, %a_slot_36) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p36 = "atlas.virtual_pack_fp8"(%a36) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s146, %w36 = "atlas.virtual_restore"(%s145, %w_slot_36) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s147, %m36 = "atlas.virtual_mxu_load_weight"(%s146, %w36) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s148, %acc36 = "atlas.virtual_mxu_accumulate"(%s147, %p36, %m36, %acc35) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s149, %a37 = "atlas.virtual_restore"(%s148, %a_slot_37) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p37 = "atlas.virtual_pack_fp8"(%a37) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s150, %w37 = "atlas.virtual_restore"(%s149, %w_slot_37) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s151, %m37 = "atlas.virtual_mxu_load_weight"(%s150, %w37) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s152, %acc37 = "atlas.virtual_mxu_accumulate"(%s151, %p37, %m37, %acc36) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s153, %a38 = "atlas.virtual_restore"(%s152, %a_slot_38) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p38 = "atlas.virtual_pack_fp8"(%a38) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s154, %w38 = "atlas.virtual_restore"(%s153, %w_slot_38) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s155, %m38 = "atlas.virtual_mxu_load_weight"(%s154, %w38) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s156, %acc38 = "atlas.virtual_mxu_accumulate"(%s155, %p38, %m38, %acc37) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s157, %a39 = "atlas.virtual_restore"(%s156, %a_slot_39) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p39 = "atlas.virtual_pack_fp8"(%a39) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s158, %w39 = "atlas.virtual_restore"(%s157, %w_slot_39) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s159, %m39 = "atlas.virtual_mxu_load_weight"(%s158, %w39) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s160, %acc39 = "atlas.virtual_mxu_accumulate"(%s159, %p39, %m39, %acc38) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s161, %a40 = "atlas.virtual_restore"(%s160, %a_slot_40) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p40 = "atlas.virtual_pack_fp8"(%a40) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s162, %w40 = "atlas.virtual_restore"(%s161, %w_slot_40) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s163, %m40 = "atlas.virtual_mxu_load_weight"(%s162, %w40) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s164, %acc40 = "atlas.virtual_mxu_accumulate"(%s163, %p40, %m40, %acc39) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s165, %a41 = "atlas.virtual_restore"(%s164, %a_slot_41) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p41 = "atlas.virtual_pack_fp8"(%a41) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s166, %w41 = "atlas.virtual_restore"(%s165, %w_slot_41) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s167, %m41 = "atlas.virtual_mxu_load_weight"(%s166, %w41) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s168, %acc41 = "atlas.virtual_mxu_accumulate"(%s167, %p41, %m41, %acc40) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s169, %a42 = "atlas.virtual_restore"(%s168, %a_slot_42) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p42 = "atlas.virtual_pack_fp8"(%a42) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s170, %w42 = "atlas.virtual_restore"(%s169, %w_slot_42) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s171, %m42 = "atlas.virtual_mxu_load_weight"(%s170, %w42) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s172, %acc42 = "atlas.virtual_mxu_accumulate"(%s171, %p42, %m42, %acc41) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s173, %a43 = "atlas.virtual_restore"(%s172, %a_slot_43) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p43 = "atlas.virtual_pack_fp8"(%a43) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s174, %w43 = "atlas.virtual_restore"(%s173, %w_slot_43) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s175, %m43 = "atlas.virtual_mxu_load_weight"(%s174, %w43) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s176, %acc43 = "atlas.virtual_mxu_accumulate"(%s175, %p43, %m43, %acc42) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s177, %a44 = "atlas.virtual_restore"(%s176, %a_slot_44) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p44 = "atlas.virtual_pack_fp8"(%a44) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s178, %w44 = "atlas.virtual_restore"(%s177, %w_slot_44) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s179, %m44 = "atlas.virtual_mxu_load_weight"(%s178, %w44) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s180, %acc44 = "atlas.virtual_mxu_accumulate"(%s179, %p44, %m44, %acc43) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s181, %a45 = "atlas.virtual_restore"(%s180, %a_slot_45) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p45 = "atlas.virtual_pack_fp8"(%a45) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s182, %w45 = "atlas.virtual_restore"(%s181, %w_slot_45) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s183, %m45 = "atlas.virtual_mxu_load_weight"(%s182, %w45) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s184, %acc45 = "atlas.virtual_mxu_accumulate"(%s183, %p45, %m45, %acc44) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s185, %a46 = "atlas.virtual_restore"(%s184, %a_slot_46) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p46 = "atlas.virtual_pack_fp8"(%a46) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s186, %w46 = "atlas.virtual_restore"(%s185, %w_slot_46) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s187, %m46 = "atlas.virtual_mxu_load_weight"(%s186, %w46) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s188, %acc46 = "atlas.virtual_mxu_accumulate"(%s187, %p46, %m46, %acc45) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s189, %a47 = "atlas.virtual_restore"(%s188, %a_slot_47) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p47 = "atlas.virtual_pack_fp8"(%a47) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s190, %w47 = "atlas.virtual_restore"(%s189, %w_slot_47) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s191, %m47 = "atlas.virtual_mxu_load_weight"(%s190, %w47) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s192, %acc47 = "atlas.virtual_mxu_accumulate"(%s191, %p47, %m47, %acc46) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s193, %a48 = "atlas.virtual_restore"(%s192, %a_slot_48) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p48 = "atlas.virtual_pack_fp8"(%a48) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s194, %w48 = "atlas.virtual_restore"(%s193, %w_slot_48) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s195, %m48 = "atlas.virtual_mxu_load_weight"(%s194, %w48) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s196, %acc48 = "atlas.virtual_mxu_accumulate"(%s195, %p48, %m48, %acc47) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s197, %a49 = "atlas.virtual_restore"(%s196, %a_slot_49) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p49 = "atlas.virtual_pack_fp8"(%a49) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s198, %w49 = "atlas.virtual_restore"(%s197, %w_slot_49) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s199, %m49 = "atlas.virtual_mxu_load_weight"(%s198, %w49) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s200, %acc49 = "atlas.virtual_mxu_accumulate"(%s199, %p49, %m49, %acc48) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s201, %a50 = "atlas.virtual_restore"(%s200, %a_slot_50) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p50 = "atlas.virtual_pack_fp8"(%a50) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s202, %w50 = "atlas.virtual_restore"(%s201, %w_slot_50) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s203, %m50 = "atlas.virtual_mxu_load_weight"(%s202, %w50) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s204, %acc50 = "atlas.virtual_mxu_accumulate"(%s203, %p50, %m50, %acc49) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s205, %a51 = "atlas.virtual_restore"(%s204, %a_slot_51) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p51 = "atlas.virtual_pack_fp8"(%a51) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s206, %w51 = "atlas.virtual_restore"(%s205, %w_slot_51) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s207, %m51 = "atlas.virtual_mxu_load_weight"(%s206, %w51) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s208, %acc51 = "atlas.virtual_mxu_accumulate"(%s207, %p51, %m51, %acc50) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s209, %a52 = "atlas.virtual_restore"(%s208, %a_slot_52) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p52 = "atlas.virtual_pack_fp8"(%a52) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s210, %w52 = "atlas.virtual_restore"(%s209, %w_slot_52) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s211, %m52 = "atlas.virtual_mxu_load_weight"(%s210, %w52) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s212, %acc52 = "atlas.virtual_mxu_accumulate"(%s211, %p52, %m52, %acc51) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s213, %a53 = "atlas.virtual_restore"(%s212, %a_slot_53) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p53 = "atlas.virtual_pack_fp8"(%a53) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s214, %w53 = "atlas.virtual_restore"(%s213, %w_slot_53) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s215, %m53 = "atlas.virtual_mxu_load_weight"(%s214, %w53) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s216, %acc53 = "atlas.virtual_mxu_accumulate"(%s215, %p53, %m53, %acc52) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s217, %a54 = "atlas.virtual_restore"(%s216, %a_slot_54) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p54 = "atlas.virtual_pack_fp8"(%a54) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s218, %w54 = "atlas.virtual_restore"(%s217, %w_slot_54) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s219, %m54 = "atlas.virtual_mxu_load_weight"(%s218, %w54) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s220, %acc54 = "atlas.virtual_mxu_accumulate"(%s219, %p54, %m54, %acc53) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s221, %a55 = "atlas.virtual_restore"(%s220, %a_slot_55) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p55 = "atlas.virtual_pack_fp8"(%a55) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s222, %w55 = "atlas.virtual_restore"(%s221, %w_slot_55) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s223, %m55 = "atlas.virtual_mxu_load_weight"(%s222, %w55) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s224, %acc55 = "atlas.virtual_mxu_accumulate"(%s223, %p55, %m55, %acc54) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s225, %a56 = "atlas.virtual_restore"(%s224, %a_slot_56) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p56 = "atlas.virtual_pack_fp8"(%a56) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s226, %w56 = "atlas.virtual_restore"(%s225, %w_slot_56) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s227, %m56 = "atlas.virtual_mxu_load_weight"(%s226, %w56) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s228, %acc56 = "atlas.virtual_mxu_accumulate"(%s227, %p56, %m56, %acc55) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s229, %a57 = "atlas.virtual_restore"(%s228, %a_slot_57) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p57 = "atlas.virtual_pack_fp8"(%a57) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s230, %w57 = "atlas.virtual_restore"(%s229, %w_slot_57) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s231, %m57 = "atlas.virtual_mxu_load_weight"(%s230, %w57) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s232, %acc57 = "atlas.virtual_mxu_accumulate"(%s231, %p57, %m57, %acc56) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s233, %a58 = "atlas.virtual_restore"(%s232, %a_slot_58) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p58 = "atlas.virtual_pack_fp8"(%a58) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s234, %w58 = "atlas.virtual_restore"(%s233, %w_slot_58) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s235, %m58 = "atlas.virtual_mxu_load_weight"(%s234, %w58) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s236, %acc58 = "atlas.virtual_mxu_accumulate"(%s235, %p58, %m58, %acc57) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s237, %a59 = "atlas.virtual_restore"(%s236, %a_slot_59) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p59 = "atlas.virtual_pack_fp8"(%a59) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s238, %w59 = "atlas.virtual_restore"(%s237, %w_slot_59) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s239, %m59 = "atlas.virtual_mxu_load_weight"(%s238, %w59) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s240, %acc59 = "atlas.virtual_mxu_accumulate"(%s239, %p59, %m59, %acc58) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s241, %a60 = "atlas.virtual_restore"(%s240, %a_slot_60) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p60 = "atlas.virtual_pack_fp8"(%a60) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s242, %w60 = "atlas.virtual_restore"(%s241, %w_slot_60) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s243, %m60 = "atlas.virtual_mxu_load_weight"(%s242, %w60) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s244, %acc60 = "atlas.virtual_mxu_accumulate"(%s243, %p60, %m60, %acc59) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s245, %a61 = "atlas.virtual_restore"(%s244, %a_slot_61) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p61 = "atlas.virtual_pack_fp8"(%a61) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s246, %w61 = "atlas.virtual_restore"(%s245, %w_slot_61) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s247, %m61 = "atlas.virtual_mxu_load_weight"(%s246, %w61) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s248, %acc61 = "atlas.virtual_mxu_accumulate"(%s247, %p61, %m61, %acc60) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s249, %a62 = "atlas.virtual_restore"(%s248, %a_slot_62) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p62 = "atlas.virtual_pack_fp8"(%a62) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s250, %w62 = "atlas.virtual_restore"(%s249, %w_slot_62) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s251, %m62 = "atlas.virtual_mxu_load_weight"(%s250, %w62) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s252, %acc62 = "atlas.virtual_mxu_accumulate"(%s251, %p62, %m62, %acc61) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s253, %a63 = "atlas.virtual_restore"(%s252, %a_slot_63) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %p63 = "atlas.virtual_pack_fp8"(%a63) {scale_code = 122 : i32} : (!atlas.virtual_bf16) -> !atlas.virtual_fp8
    %s254, %w63 = "atlas.virtual_restore"(%s253, %w_slot_63) : (!atlas.virtual_state, !atlas.virtual_spill) -> (!atlas.virtual_state, !atlas.virtual_fp8)
    %s255, %m63 = "atlas.virtual_mxu_load_weight"(%s254, %w63) {unit = 0 : i32} : (!atlas.virtual_state, !atlas.virtual_fp8) -> (!atlas.virtual_state, !atlas.virtual_mxu_weight<0>)
    %s256, %acc63 = "atlas.virtual_mxu_accumulate"(%s255, %p63, %m63, %acc62) : (!atlas.virtual_state, !atlas.virtual_fp8, !atlas.virtual_mxu_weight<0>, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>)
    %s257, %dot = "atlas.virtual_mxu_readout_bf16"(%s256, %acc63) : (!atlas.virtual_state, !atlas.virtual_mxu_acc<0>) -> (!atlas.virtual_state, !atlas.virtual_bf16)
    %scaled = "atlas.virtual_vpu_binary"(%dot, %scale) {kind = "mul"} : (!atlas.virtual_bf16, !atlas.virtual_bf16) -> !atlas.virtual_bf16
    %s258 = "atlas.virtual_save"(%s257, %y_slot, %scaled) : (!atlas.virtual_state, !atlas.virtual_spill, !atlas.virtual_bf16) -> !atlas.virtual_state
    return %s258 : !atlas.virtual_state
  }
}
