"""Architectural control-flow checks for the physical functional callback."""

import unittest

from functional_runtime import PhysicalFunctionalInterpreter
from npu_model.functional.program import FunctionalInstruction, FunctionalProgram


class _Instruction:
    def __init__(self, operation):
        self.operation = operation

    def exec(self, state):
        self.operation(state)


def _program(*operations):
    return FunctionalProgram(
        [
            FunctionalInstruction(index, _Instruction(operation), index + 1, "test")
            for index, operation in enumerate(operations)
        ]
    )


def _add(value):
    return lambda state: state.write_xrf(5, state.read_xrf(5) + value)


def _redirect(target):
    def run(state):
        state.redirect_requested = True
        state.npc = target

    return run


def _halt(state):
    state.halted = True
    state.halt_reason = "ecall"


class DelaySlotTests(unittest.TestCase):
    def test_taken_branch_executes_slot_once_before_target(self):
        result = PhysicalFunctionalInterpreter().run(
            _program(_redirect(4), _add(1), _add(100), _add(100), _add(10), _halt)
        )
        self.assertEqual(result.state.read_xrf(5), 11)
        self.assertEqual(result.instructions_executed, 4)

    def test_untaken_branch_executes_next_instruction_normally(self):
        result = PhysicalFunctionalInterpreter().run(_program(lambda state: None, _add(1), _add(10), _halt))
        self.assertEqual(result.state.read_xrf(5), 11)
        self.assertEqual(result.instructions_executed, 4)

    def test_jump_cannot_skip_its_slot(self):
        result = PhysicalFunctionalInterpreter().run(_program(_redirect(3), _add(7), _add(100), _halt))
        self.assertEqual(result.state.read_xrf(5), 7)
        self.assertEqual(result.instructions_executed, 3)

    def test_redirect_in_delay_slot_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "delay slot.*redirects"):
            PhysicalFunctionalInterpreter().run(_program(_redirect(3), _redirect(4), _add(100), _halt, _halt))


if __name__ == "__main__":
    unittest.main()
