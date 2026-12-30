"""Redundant configuration writes are removed only where decoded effects prove them idempotent."""

from dataclasses import replace

from tests.assertions import raises

from merlin.compiler.schedule.commands.ir import Const, CommandSchedule, call
from merlin.compiler.target.common.loops.configuration import (
    ConfigurationAdapter,
    ConfigurationEffects,
    eliminate_redundant_configuration,
    verify_configuration_rewrite,
)


def _project(c):
    values = {name: v.value for name, v in c.args if type(v) is Const}
    if c.instr == "config":
        return ConfigurationEffects(writes=((f"cfg:{values['field']}", values["value"]),), ordered=True, pure_write=True)
    if c.instr == "compute":
        return ConfigurationEffects(reads=(("cfg:0", values["mode"]),), ordered=True)
    return None


ADAPTER = ConfigurationAdapter(_project, "test-fields", "test-qualification")


def _kernel(*body):
    return CommandSchedule("k", (), body, ())


def test_redundant_setters_are_removed_and_the_rewrite_is_verified():
    setter = call("config", field=0, value=1)
    source = _kernel(setter, call("compute", mode=1), setter, call("compute", mode=1),
                     call("opaque"), setter, call("compute", mode=1))
    result = eliminate_redundant_configuration(source, ADAPTER)
    # The repeat before the second compute goes; the one after an unknown call stays.
    assert [c.instr for c in result.kernel.body] == ["config", "compute", "compute", "opaque", "config", "compute"]
    assert result.report["removed_calls"] == 1 and result.report["barriers"] == 1
    assert verify_configuration_rewrite(source, result.kernel, ADAPTER) == {
        key: value for key, value in result.report.items() if key != "enabled"}


def test_the_checker_refuses_a_removed_write_that_changes_state():
    source = _kernel(call("config", field=0, value=1), call("config", field=0, value=2), call("compute", mode=2))
    dropped = replace(source, body=(source.body[0], source.body[2]))
    with raises(ValueError, contains="omitted write changes live state"):
        verify_configuration_rewrite(source, dropped, ADAPTER)
    assert eliminate_redundant_configuration(source, ADAPTER).kernel == source
