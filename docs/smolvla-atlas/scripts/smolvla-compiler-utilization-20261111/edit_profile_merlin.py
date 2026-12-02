import re


def edit(p, pairs):
    s = open(p).read()
    for a, b in pairs:
        assert s.count(a) == 1, (p, a)
        s = s.replace(a, b)
    open(p, "w").write(s)


edit(
    "semantic_compiler/codegen.py",
    [
        (
            """    io_memory_bytes: int | None = None

    def __post_init__(self):""",
            """    io_memory_bytes: int | None = None
    # Instrument every emitted image with the registered Atlas in-program
    # kernel cycle profile. Profiled images are distinct artifacts: their
    # binaries, materialization keys and application identity all differ.
    profile_kernel_cycles: bool = False

    def __post_init__(self):""",
        ),
        (
            """            raise ValueError("device I/O memory window must have a positive byte size")
""",
            """            raise ValueError("device I/O memory window must have a positive byte size")
        if type(self.profile_kernel_cycles) is not bool:
            raise ValueError("kernel cycle profiling must be an explicit Boolean")
""",
        ),
        (
            """        getattr(args, "io_memory_bytes", None),
    )""",
            """        getattr(args, "io_memory_bytes", None),
        bool(getattr(args, "profile_kernel_cycles", False)),
    )""",
        ),
    ],
)
edit(
    "targetgen/native_codegen_cli.py",
    [
        (
            """def add_native_codegen_commands(sub, handlers):""",
            """def add_profile_argument(parser):
    \"\"\"Profiled images are separately identified; replay must name the same choice.\"\"\"
    parser.add_argument(
        "--profile-kernel-cycles",
        action="store_true",
        help="instrument every emitted image with the target's in-program kernel cycle profile",
    )


def add_native_codegen_commands(sub, handlers):""",
        ),
        (
            """    add_io_memory_argument(native_compile)
    native_compile.add_argument("--target-source", required=True, help="selected target source checkout")""",
            """    add_io_memory_argument(native_compile)
    add_profile_argument(native_compile)
    native_compile.add_argument("--target-source", required=True, help="selected target source checkout")""",
        ),
        (
            """    add_io_memory_argument(native_verify)
    native_verify.set_defaults(func=handlers["native_verify"])""",
            """    add_io_memory_argument(native_verify)
    add_profile_argument(native_verify)
    native_verify.set_defaults(func=handlers["native_verify"])""",
        ),
    ],
)
edit(
    "targetgen/cli.py",
    [
        (
            """                ("io_memory_bytes", options.io_memory_bytes is not None),
            )
            if active
        }""",
            """                ("io_memory_bytes", options.io_memory_bytes is not None),
                ("profile_kernel_cycles", options.profile_kernel_cycles),
            )
            if active
        }""",
        ),
    ],
)
edit(
    "compile/semantic_application.py",
    [
        (
            """    if emit_region_loop:
        manifest["dispatch_loop"] = True
    (destination / "manifest.json").write_bytes(_json(manifest))""",
            """    if emit_region_loop:
        manifest["dispatch_loop"] = True
    if current_codegen_options().profile_kernel_cycles:
        manifest["kernel_cycle_profile"] = KERNEL_CYCLE_PROFILE
    (destination / "manifest.json").write_bytes(_json(manifest))""",
        ),
        (
            """    if manifest.get("native_snapshot_sha256") != _sha((snapshot.root / "manifest.json").read_bytes()):
        raise ValueError("application snapshot differs from its compiler identity")""",
            """    if manifest.get("native_snapshot_sha256") != _sha((snapshot.root / "manifest.json").read_bytes()):
        raise ValueError("application snapshot differs from its compiler identity")
    expected_profile = KERNEL_CYCLE_PROFILE if current_codegen_options().profile_kernel_cycles else None
    if manifest.get("kernel_cycle_profile") != expected_profile:
        raise ValueError("application kernel cycle profiling differs from the selected codegen options")""",
        ),
        (
            """from merlin.semantic_compiler.codegen import current_codegen_options
""",
            """from merlin.semantic_compiler.codegen import current_codegen_options

# Registered Atlas DBG1/C00 delta instrumentation; a profiled application is a
# separately identified artifact from its functional counterpart.
KERNEL_CYCLE_PROFILE = "dbg1-c00-delta32-v1"
""",
        ),
    ],
)
