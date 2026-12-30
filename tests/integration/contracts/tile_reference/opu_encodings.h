#pragma once
// Stub intentionally supplies no usable decoder. Calls use decoded fields and
// Op directly.
#define OPU_EXT_NAME_STR "slice"
#define OPU_CONFIG "VLEN512_DLEN256_probe"
#define OPU_VLEN 512
#define OPU_DLEN 256
#define OPU_A_BITS 8
#define OPU_B_BITS 8
#define OPU_C_BITS 32
#ifndef OPU_MATRIX_REGS
#define OPU_MATRIX_REGS 2
#endif
#ifndef OPU_MAX_LMUL
#define OPU_MAX_LMUL 2
#endif
#define OPU_ACCUMULATE_MATCH 0
#define OPU_ACCUMULATE_MASK 0
#define OPU_ACCUMULATE_MNEMONIC ""
#define OPU_OPERAND_LOAD_MATCH 0
#define OPU_OPERAND_LOAD_MASK 0
#define OPU_OPERAND_LOAD_MNEMONIC ""
#define OPU_BROADCAST_MATCH 0
#define OPU_BROADCAST_MASK 0
#define OPU_BROADCAST_MNEMONIC ""
#define OPU_READOUT_MATCH 0
#define OPU_READOUT_MASK 0
#define OPU_READOUT_MNEMONIC ""
