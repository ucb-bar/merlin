"""The persisted form of ``activation`` is the one the command-buffer ABI documents."""

import pytest

from merlin.targetgen.contract.schemas import ContractViolation, validate_command_buffer


def buffer(opcode, activation):
    command = {"opcode": opcode, "operands": {}, "attributes": {"activation": activation}}
    return {"abi_version": "0.1", "target": "any", "commands": [command]}


@pytest.mark.parametrize(
    "opcode, accepted, refused", [("AFFINE_MAP", "relu", ["relu"]), ("VECTOR_MAP", ["relu"], "relu")]
)
def test_an_affine_map_names_one_activation_and_a_vector_map_lists_them(opcode, accepted, refused):
    validate_command_buffer(buffer(opcode, accepted))
    with pytest.raises(ContractViolation, match="activation"):
        validate_command_buffer(buffer(opcode, refused))


def test_an_unknown_affine_activation_is_refused():
    with pytest.raises(ContractViolation, match="activation"):
        validate_command_buffer(buffer("AFFINE_MAP", "gelu"))
