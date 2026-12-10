def lower(context, emit):
    candidates = context.get("conditional_candidates")
    if not isinstance(candidates, list) or len(candidates) != 1:
        raise ValueError("expected exactly one conditional candidate")

    candidate = candidates[0]
    expected = {
        "rule": "ordered-finite-dot",
        "status": "conditional",
        "mapping": "mxu0_matmul",
        "tile_mnk": [32, 32, 32],
        "k": 32,
    }
    if not isinstance(candidate, dict) or any(
        candidate.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("unsupported conditional candidate")

    proofs = candidate.get("operand_proofs")
    if not isinstance(proofs, list) or len(proofs) != 2 or any(
        not isinstance(proof, dict)
        or type(proof.get("source_argument")) is not int
        or proof["source_argument"] != argument
        for argument, proof in enumerate(proofs)
    ):
        raise ValueError("expected operand proofs for arguments 0 and 1 in order")

    emit_tile(emit)


def emit_tile(emit):
    # Host registers carry byte addresses. VMEM bases carry word addresses.
    lhs_host, weights_host, result_host = 1, 2, 3
    weights_local, result_local = 4, 5
    input_size, result_size = 6, 7
    channel = 0

    emit("LUI", rd=lhs_host, upper_immediate=0x90000)
    emit("LUI", rd=result_host, upper_immediate=0x90001)
    emit("ADDI", rd=weights_host, rs1=result_host, immediate=0x800)  # -2048
    emit("ADDI", rd=weights_local, rs1=0, immediate=256)
    emit("ADDI", rd=result_local, rs1=0, immediate=512)
    emit("ADDI", rd=input_size, rs1=0, immediate=1024)
    emit("LUI", rd=result_size, upper_immediate=1)
    emit("ADDI", rd=result_size, rs1=result_size, immediate=0x800)  # -2048

    emit("DMA_CONFIG_ANY", channel=channel, host_base_register=0)
    for host, local in ((lhs_host, 0), (weights_host, weights_local)):
        emit("DMA_LOAD_ANY", local_address_register=local, channel=channel,
             host_address_register=host, size_register=input_size)
        emit("DMA_WAIT_ANY", channel=channel)

    lhs, weights, result_left = 0, 1, 2
    weight_slot = accumulator = 0
    emit("VLOAD", destination=lhs, rs1=0, immediate=0)
    emit("DELAY", cycles=256)
    emit("VLOAD", destination=weights, rs1=weights_local, immediate=0)
    emit("DELAY", cycles=256)
    emit("VMATPUSH_W_MXU0", source=weights, weight_slot=weight_slot)
    emit("DELAY", cycles=256)
    emit("VMATMUL_MXU0", activation=lhs, accumulator=accumulator,
         weight_slot=weight_slot)
    emit("DELAY", cycles=512)
    emit("VMATPOP_BF16_MXU0", destination=result_left, accumulator=accumulator)
    emit("DELAY", cycles=256)

    # The right MREG follows the left one by 256 VMEM words.
    emit("VSTORE", source=result_left, rs1=result_local, immediate=0)
    emit("DELAY", cycles=256)
    emit("VSTORE", source=result_left + 1, rs1=result_local, immediate=8)
    emit("DELAY", cycles=256)
    emit("DMA_STORE_ANY", host_address_register=result_host, channel=channel,
         local_address_register=result_local, size_register=result_size)
    emit("DMA_WAIT_ANY", channel=channel)
    emit("EBREAK")
