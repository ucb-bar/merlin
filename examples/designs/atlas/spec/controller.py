"""Controller state and DMA boundaries absent from the instruction layouts.

atlas-npu 0079c054. The CIRCT facts supply instruction names, BitPat patterns, operand bit slices and
source lines. The ISA description supplies register width, register reads and writes, operand fields and
the branch delay-slot count. This file selects the word-addressed program counter and command roles.
Programs run from reset with zeroed registers. The debug CSRs 0xC10-0xC11 act as storage. Counters and
status read as unknown. Scalar loads and stores address VMEM bytes (spec/isa.py LW and SW), so
memory_writes declares the commands that write VMEM: DMA_LOAD_ANY writes the lines from bits 18:3 of the
local word address for the low 13 bits of the size register in bytes, rounded up to whole lines, and
VSTORE writes 32 lines (one per matrix row) from bits 18:3 of rs1 plus 32 words per unit of its signed
immediate. DMA_STORE_ANY writes host memory, which the scalar machine cannot address.
"""


def _registers(instructions, roles, effects):
    """Join architectural register operands to the physical files of each engine."""
    partial = {"VREDSUM_BF16", "VREDMIN_BF16", "VREDMAX_BF16",
               "VREDSUM_ROW_BF16", "VREDMIN_ROW_BF16", "VREDMAX_ROW_BF16",
               "VLI_ROW", "VLI_COL", "VLI_ONE"}
    for op in instructions:
        name = op["id"]
        # Partial writes cannot establish a whole-register producer.
        if name in effects or name in partial or name not in roles:
            continue
        engine = op["fixed"].get("engine")
        files = {"mreg": {"memory": "mreg", "rows": "sw.tile"},
                 "e8m0_scale_register": {"memory": "scale_registers", "rows": "1"}}
        if engine is not None:
            files.update({
                "mxu_weight_slot": {"memory": f"mxu{engine}_weights", "rows": "sw.tile"},
                "mxu_accumulator_slot": {"memory": f"mxu{engine}_accumulator", "rows": "sw.tile"},
            })
        used = {operand["register_file"] for operand in op["register_operands"]}
        if not used or not used <= files.keys():
            continue
        record = {"register_files": {key: value for key, value in files.items() if key in used}}
        if used.intersection({"mxu_weight_slot", "e8m0_scale_register"}):
            record["scope"] = "operand_only"
        effects[name] = record


def command_binding():
    binding = {'schema': 'merlin.command_binding',
     'spec': {'path': '.', 'host_registers': 'scalar_register'},
     'machine': {'pc_unit': 'word', 'extensions': '', 'reset_zero': True, 'csr_storage': ['0xC10-0xC11']},
     'commands': {'catalog': 'command.io_instr', 'field': [0, 32], 'decoded_in': ['ScalarDecoder']},
     'sources': {'word': 'io_instr'},
     'host_address_bits': 64,
     'effect_sources': ['atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/scalar/ScalarCore.scala:111',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/scalar/ScalarCore.scala:174',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/scalar/ScalarCore.scala:294',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/mxu/AccumulationBuffers.scala:79',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/mxu/WeightBuffers.scala:55',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/scalar/ScalingFactorRegFile.scala:24',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/mxu/sa/SystolicArraySequencer.scala:568',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/mxu/ipt/InnerProductTreesSequencer.scala:301',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/mxu/ipt/InnerProductTreesSequencer.scala:605',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/xlu/XLU.scala:149',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/scalar/ScalarCore.scala:497',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/scalar/ScalarCore.scala:528',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/atlas/lsu/LSU.scala:164',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/diplomatic/top/AtlasCore.scala:172',
                        'atlas-npu@0079c0541111197741a231c002e3843fa6f545b2:src/main/scala/diplomatic/memory/DMA.scala:165'],
     'effect_memories': {'vmem': {'rtl': 'storage.Vmem.banks',
                                  'rows': 'sw.vmem_banks * sw.vmem_bank_bytes // sw.vmem_line_bytes',
                                  'row_bytes': 'sw.vmem_line_bytes'},
                         'mreg': {'rtl': 'storage.MregFile.banks',
                                  'rows': 'config.MREGS * sw.tile',
                                  'row_bytes': 'config.MREG_ROW_BYTES'},
                         'mxu0_accumulator': {'rtl': ['storage.AccumulationBuffers.buffer0',
                                                      'storage.AccumulationBuffers.buffer1'],
                                              'instance': 'AtlasCore/mxu0/accBuf',
                                              'rows': 'config.ACCUMULATORS * sw.tile',
                                              'row_bytes': 'sw.tile * bytes.accumulator'},
                         'mxu1_accumulator': {'rtl': ['storage.AccumulationBuffers.buffer0',
                                                      'storage.AccumulationBuffers.buffer1'],
                                              'instance': 'AtlasCore/mxu1/accBuf',
                                              'rows': 'config.ACCUMULATORS * sw.tile',
                                              'row_bytes': 'sw.tile * bytes.accumulator'},
                         'scale_registers': {'rtl': 'register_array.AtlasCore.scalar.scaleRF.reg',
                                             'row_bytes': '1',
                                             'allow_missing': True},
                         'mxu0_weights': {'rtl': ['register_array.AtlasCore.mxu0.wbuf.weightSlot0',
                                                  'register_array.AtlasCore.mxu0.wbuf.weightSlot1'],
                                          'rows': 'config.WEIGHT_SLOTS * sw.tile',
                                          'row_bytes': 'sw.tile * bytes.operand',
                                          'allow_missing': True},
                         'mxu1_weights': {'rtl': ['register_array.AtlasCore.mxu1.wbuf.weightSlot0',
                                                  'register_array.AtlasCore.mxu1.wbuf.weightSlot1'],
                                          'rows': 'config.WEIGHT_SLOTS * sw.tile',
                                          'row_bytes': 'sw.tile * bytes.operand',
                                          'allow_missing': True}},
     'memory_reads': {'DMA_LOAD_ANY': {'requires': 'bits(size_register, 0, 13) > 0 and bits(size_register, 0, 13) '
                                                   '% sw.system_bytes == 0 and host_address_register % '
                                                   'sw.system_bytes == 0 and '
                                                   '(latest(DMA_CONFIG_ANY.host_base_register, 0) * (1 << 32) + '
                                                   'host_address_register + bits(size_register, 0, 13)) <= 1 << '
                                                   '64',
                                       'regions': [{'name': 'aligned DMA host data',
                                                    'address': 'latest(DMA_CONFIG_ANY.host_base_register, 0) * (1 '
                                                               '<< 32) + host_address_register',
                                                    'row_bytes': 'bits(size_register, 0, 13)'}]}},
     'roles': {'load': ['DMA_LOAD_ANY'],
               'store': ['DMA_STORE_ANY'],
               'move': ['VLOAD', 'VSTORE', 'VMOV', 'VTRPOSE_XLU', 'VMATPUSH_W_MXU0', 'VMATPUSH_W_MXU1',
                        'VMATPUSH_AFP8_MXU0', 'VMATPUSH_AFP8_MXU1', 'VMATPUSH_ABF16_MXU0', 'VMATPUSH_ABF16_MXU1',
                        'VMATPOP_FP8_MXU0', 'VMATPOP_FP8_MXU1', 'VMATPOP_BF16_MXU0', 'VMATPOP_BF16_MXU1'],
               'compute': ['VMATMUL_MXU0', 'VMATMUL_MXU1', 'VMATMUL_ACC_MXU0', 'VMATMUL_ACC_MXU1', 'VADD_BF16',
                           'VSUB_BF16', 'VMUL_BF16', 'VMIN_BF16', 'VMAX_BF16', 'VREDSUM_BF16', 'VREDMIN_BF16',
                           'VREDMAX_BF16', 'VREDSUM_ROW_BF16', 'VREDMIN_ROW_BF16', 'VREDMAX_ROW_BF16',
                           'VRECIP_BF16', 'VEXP', 'VEXP2', 'VFP8PACK', 'VFP8UNPACK', 'VSQUARE_BF16', 'VCUBE_BF16',
                           'VRELU', 'VSIN', 'VCOS', 'VTANH', 'VLOG2', 'VSQRT', 'VLI_ALL', 'VLI_ROW', 'VLI_COL',
                           'VLI_ONE'],
               'config': ['DMA_CONFIG_ANY', 'SELD', 'SELI'],
               'sync': ['DMA_WAIT_ANY', 'FENCE'],
               'control': ['DELAY']},
     'memory_writes': {'DMA_STORE_ANY': {'requires': 'bits(size_register, 0, 13) > 0 and bits(size_register, 0, '
                                                     '13) % sw.system_bytes == 0 and host_address_register % '
                                                     'sw.system_bytes == 0 and '
                                                     '(latest(DMA_CONFIG_ANY.host_base_register, 0) * (1 << 32) + '
                                                     'host_address_register + bits(size_register, 0, 13)) <= 1 << '
                                                     '64',
                                         'regions': [{'name': 'aligned DMA host data',
                                                      'address': 'latest(DMA_CONFIG_ANY.host_base_register, 0) * '
                                                                 '(1 << 32) + host_address_register',
                                                      'row_bytes': 'bits(size_register, 0, 13)'}]},
                       'DMA_LOAD_ANY': {'regions': [{'address': 'bits(local_address_register, 3, 16) * '
                                                                'sw.vmem_line_bytes',
                                                     'row_bytes': '(bits(size_register, 0, 13) + '
                                                                  'sw.vmem_line_bytes - 1) // sw.vmem_line_bytes '
                                                                  '* sw.vmem_line_bytes'}]},
                       'VSTORE': {'regions': [{'address': 'bits(rs1 + sext(immediate, 12) * 32, 3, 16) * '
                                                          'sw.vmem_line_bytes',
                                               'row_bytes': 'sw.tile * sw.vmem_line_bytes'}]}},
     'image_format': 'raw-le32',
     'register_storage': {'excluded': ['vmem'], 'scalar_writable': {'scale_registers': [2144, 2175]}},
     'command_effects': {'DMA_CONFIG_ANY': {},
                         'DMA_WAIT_ANY': {'completes': 'channel'},
                         'DELAY': {},
                         'SELI': {'scope': 'operand_only',
                                  'register_files': {'e8m0_scale_register': {'memory': 'scale_registers',
                                                                             'rows': '1'}}},
                         'SELD': {'scope': 'operand_only',
                                  'reads': [{'memory': 'vmem',
                                             'row': '((rs1 + sext(immediate, 12)) & config.VMEM_BYTE_MASK) // '
                                                    'sw.vmem_line_bytes',
                                             'rows': '1',
                                             'columns': 'sw.vmem_line_bytes'}],
                                  'register_files': {'e8m0_scale_register': {'memory': 'scale_registers',
                                                                             'rows': '1'}}},
                         'FENCE': {},
                         'DMA_LOAD_ANY': {'host_write': False,
                                          'issues': 'channel',
                                          'writes': [{'memory': 'vmem',
                                                      'row': 'bits(local_address_register, 3, 16)',
                                                      'rows': 'bits(size_register, 0, 13) // sw.system_bytes',
                                                      'columns': 'sw.vmem_line_bytes'}],
                                          'copy_fields': ['sw.vmem_line_bytes'],
                                          'requires': 'bits(size_register, 0, 13) % sw.system_bytes == 0 and '
                                                      'host_address_register % sw.system_bytes == 0'},
                         'DMA_STORE_ANY': {'issues': 'channel',
                                           'reads': [{'memory': 'vmem',
                                                      'row': 'bits(local_address_register, 3, 16)',
                                                      'rows': 'bits(size_register, 0, 13) // sw.system_bytes',
                                                      'columns': 'sw.vmem_line_bytes'}],
                                           'requires': 'bits(size_register, 0, 13) % sw.system_bytes == 0 and '
                                                       'host_address_register % sw.system_bytes == 0'},
                         'VLOAD': {'reads': [{'memory': 'vmem',
                                              'row': 'bits(rs1 + sext(immediate, 12) * 32, 3, 16)',
                                              'rows': 'sw.tile',
                                              'columns': 'sw.vmem_line_bytes'}],
                                   'register_files': {'mreg': {'memory': 'mreg', 'rows': 'sw.tile'}},
                                   'requires': 'bits(rs1 + sext(immediate, 12) * 32, 3, 16) % (sw.vmem_bank_bytes '
                                               '// sw.vmem_line_bytes) + sw.tile <= sw.vmem_bank_bytes // '
                                               'sw.vmem_line_bytes'},
                         'VSTORE': {'host_write': False,
                                    'register_files': {'mreg': {'memory': 'mreg', 'rows': 'sw.tile'}},
                                    'writes': [{'memory': 'vmem',
                                                'row': 'bits(rs1 + sext(immediate, 12) * 32, 3, 16)',
                                                'rows': 'sw.tile',
                                                'columns': 'sw.vmem_line_bytes'}],
                                    'requires': 'bits(rs1 + sext(immediate, 12) * 32, 3, 16) % '
                                                '(sw.vmem_bank_bytes // sw.vmem_line_bytes) + sw.tile <= '
                                                'sw.vmem_bank_bytes // sw.vmem_line_bytes'}}}
    from .isa import ISA

    roles = binding["roles"]
    _registers(ISA, set(roles["move"] + roles["compute"]), binding["command_effects"])
    return binding
