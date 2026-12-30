from tests.assertions import raises

from merlin.tools.circt.lower import ClosureError, closure

TEXT = '''"builtin.module"() ({
  "sv.macro.decl"() {sym_name = "SYNTHESIS"} : () -> () loc(unknown)
  "hw.module"() ({
    "hw.instance"() {argNames = [], instanceName = "a", moduleName = @Leaf, parameters = [], resultNames = []} : () -> () loc(unknown)
    "hw.output"() : () -> () loc(unknown)
  }) {module_type = !hw.modty<>, sym_name = "Top"} : () -> () loc(unknown)
  "hw.module"() ({
    "hw.output"() : () -> () loc(unknown)
  }) {module_type = !hw.modty<>, sym_name = "Leaf"} : () -> () loc(unknown)
  "hw.module"() ({
    "hw.instance"() {argNames = [], instanceName = "b", moduleName = @Missing, parameters = [], resultNames = []} : () -> () loc(unknown)
    "hw.output"() : () -> () loc(unknown)
  }) {module_type = !hw.modty<>, sym_name = "Other"} : () -> () loc(unknown)
}) : () -> ()
'''


def test_closure_keeps_only_instantiated_modules():
    text, modules = closure(TEXT, "Top")
    assert modules == ["Top", "Leaf"]
    assert 'sym_name = "Other"' not in text and "sv.macro.decl" not in text
    assert text.startswith('"builtin.module"() ({') and text.rstrip().endswith("}) : () -> ()")


def test_closure_refuses_unknown_top_and_undefined_instances():
    with raises(ClosureError, contains="top module"):
        closure(TEXT, "Absent")
    with raises(ClosureError, contains="Missing"):
        closure(TEXT, "Other")
