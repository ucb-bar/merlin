# Reuse vector encodings

## A vector word

[RVV](../../examples/designs/rvv/spec/isa_encoding.py) declares the operands once.
The common opcode is `OP_V` (0x57). The fixed `funct3` selects the family
and each mnemonic supplies `funct6`.

```python
VV = InstructionForm(OP_V, (vd, vs2, vs1, vm), (f3, f6))

arithmetic = VV.select(
    funct3=0b000,
    VADD_VV   = 0x00,
    VSUB_VV   = 0x02,
    VMINU_VV  = 0x04,
    VMIN_VV   = 0x05,
    VMAXU_VV  = 0x06,
    VMAX_VV   = 0x07,

    VAND_VV   = 0x09,
    VOR_VV    = 0x0A,
    VXOR_VV   = 0x0B,
    VSLL_VV   = 0x25,
    VSRL_VV   = 0x28,
    VSRA_VV   = 0x29,

    VSADDU_VV = 0x20,
    VSADD_VV  = 0x21,
    VSSUBU_VV = 0x22,
    VSSUB_VV  = 0x23,
)
```

## Reusing a selector table

`select` fixes the common fields and binds the last selector to the
mnemonics. The word carries its own width. [Vortex](../../examples/designs/vortex/spec/isa_encoding.py)
uses 32-bit words and [Muon](../../examples/designs/muon/spec/isa_encoding.py)
uses 64-bit words. Both use these two declarations.

```python
split = SPLIT.select(funct3=2, funct7=0, WARP_SPLIT=0, WARP_SPLIT_NOT=1)
pred = PREDICATE.select(funct3=5, funct7=0, PRED=0, PRED_NOT=1)
```

The `invert` field occupies a different register slot in each form.

Use `table` when each row gives every selector value in field order.
Muon's floating-point rows list `(funct3, funct7)`. The two **multiply-add**
instructions differ only in their rounding selector.

```python
fp = word(0x53, rd, rs1, rs2, selectors=(f3, f7)).table(FADD_S=(0, 0), FSUB_S=(0, 4), FMUL_S=(0, 8))
fused = word(0x43, rd, rs1, rs2, rs3, selectors=(f3, f7)).table(FMADD_S=(0, 0), FMADD_S_DYN=(7, 0))
```

Use the standard RISC-V load and store encodings for ordinary byte displacements.
[Atlas](../../examples/designs/atlas/spec/isa_encoding.py) adds a scale load
to its integer loads.

```python
byte_offset = signed("offset", RV32I.imm, unit="vmem_byte")
store_offset = signed("offset", *RV32I.store_bits, unit="vmem_byte")
store = RV32I.stores(store_offset)

# SELD uses the ordinary byte offset but writes the same scale file as SELI.
scale_dst = scale_register.write(11, 7)
scale_bits = bits("scale_bits", 27, 20, unit="e8m0_bits")
load = RV32I.loads(byte_offset, SELD=(6, scale_dst, RV32I.rs1, byte_offset))
scale_immediate = load.form.with_operands(scale_dst, scale_bits).select(SELI=7)
```

The corresponding [Atlas ISA](../../examples/designs/atlas/spec/isa.py)
takes standard behavior from the base ISA. A custom word in the same
group needs its own description.

```python
self.riscv(encoding.branch)
self.riscv(encoding.jump, extensions={"DELAY": "Delay the next scalar instruction by the encoded cycle count."})
```

Next → [Declare instructions](declare-instructions.md)
