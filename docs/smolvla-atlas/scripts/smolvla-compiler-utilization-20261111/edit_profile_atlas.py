p = "binding.py"
s = open(p).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


rep(
    """NATIVE_PIPELINES = {
    "mandatory": ("--atlas-compile-unscheduled",),
    "optimized": ("--atlas-compile",),
}""",
    '''_BASE_PIPELINES = {
    "mandatory": ("--atlas-compile-unscheduled",),
    "optimized": ("--atlas-compile",),
}
KERNEL_CYCLE_PROFILE_OPTION = "profile-kernel-cycles=true"


def kernel_cycle_profile_selected() -> bool:
    """Whether this invocation's codegen options request profiled images."""
    from merlin.semantic_compiler.codegen import current_codegen_options

    return getattr(current_codegen_options(), "profile_kernel_cycles", False) is True


class _NativePipelines(Mapping):
    """Registered pipeline arguments under the invocation's codegen options.

    Every native image (emitted program and its qualification lowering) is
    compiled through this table, so selecting kernel cycle profiling adds the
    registered lowering option to all of them and to every recorded argv,
    tool-reuse key and receipt. Pipeline names stay the timing policy names.
    """

    def __getitem__(self, name):
        stages = _BASE_PIPELINES[name]
        if kernel_cycle_profile_selected():
            return tuple(f"{stage}={KERNEL_CYCLE_PROFILE_OPTION}" for stage in stages)
        return stages

    def __iter__(self):
        return iter(_BASE_PIPELINES)

    def __len__(self):
        return len(_BASE_PIPELINES)


NATIVE_PIPELINES = _NativePipelines()''',
)
rep(
    """from collections import Counter
""",
    """from collections import Counter
from collections.abc import Mapping
""",
)
rep(
    """    codegen_capabilities = ("reduction_unroll", "tuning_profile", "program_size_limit_bytes", "io_memory_bytes")""",
    """    codegen_capabilities = ("reduction_unroll", "tuning_profile", "program_size_limit_bytes", "io_memory_bytes",
                            "profile_kernel_cycles")""",
)
open(p, "w").write(s)
