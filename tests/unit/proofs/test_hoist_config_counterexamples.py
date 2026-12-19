"""The two kernels on which ``hoist_config`` breaks a working configuration.

Both are refuted in ``lib/proofs/MerlinLib/KernelIR/Primitives.lean``; here ``check_config``
accepts the input and rejects the output. Strict xfails, so a fix makes them fail loudly.
"""

import pytest

from merlin.compiler.schedule.kernel_ir.checks import check_config
from merlin.compiler.schedule.kernel_ir.ir import Kernel, TensorArg, call, loop
from merlin.compiler.schedule.kernel_ir.primitives import Cursor, hoist_config

ARG = (TensorArg("a", (8,), "i8", "read"),)


@pytest.mark.xfail(strict=True, reason="hoist_config's clash check ignores setters inside nested loops")
def test_hoist_config_keeps_a_nested_setter_in_view():
    k = Kernel(
        "k",
        ARG,
        (
            loop(
                "i",
                2,
                call("config_a", sets={"s": 1}),
                call("mm", assumes={"s": 1}),
                loop("j", 1, call("config_b", sets={"s": 2})),
            ),
        ),
    )
    assert check_config(k).ok
    assert check_config(hoist_config(k, Cursor(loops=("i",), index=0))).ok


@pytest.mark.xfail(strict=True, reason="hoist_config moves a setter past uses that saw the pre-loop value")
def test_hoist_config_keeps_earlier_uses_configured():
    k = Kernel(
        "k",
        ARG,
        (
            call("config_0", sets={"s": 0}),
            loop("i", 1, call("mm", assumes={"s": 0}), call("config_a", sets={"s": 1})),
        ),
    )
    assert check_config(k).ok
    assert check_config(hoist_config(k, Cursor(loops=("i",), index=1))).ok
