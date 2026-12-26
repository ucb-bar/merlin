"""Contract-selected execution of prebuilt RoCC simulators and logical LLVM kernels.

This module contains no target compiler or compute implementation. Runtime units
are a closed set of core console/startup primitives; simulator and software ABI
choices come from the selected contract. File/transcript checks establish local
identity, not emitter correspondence, hardware timing or runtime qualification.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import selectors
import signal
import stat
import subprocess
import time
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from merlin.common import invocation_record as I
from merlin.common import stat_memo
from merlin.common.digest import sha256_file
from merlin.common.paths import checkout_root, python_source_dir
from merlin.targetgen.contract.build_recipe import HarnessBuildRecipe, KernelStackFramePolicy
from merlin.targetgen.contract.readback_policy import (
    COHERENT_DUMP_V1,
    COHERENT_PACKET_V1,
    COHERENT_PACKET_V2,
    FULL_VALUES_B64,
    OUT_DIGEST_V1,
    ReadbackPolicy,
)

_RUNTIME = {
    "startup": "spike/crt.S",
    "htif_console": "spike/htif.c",
    "printf": "spike/printf_min.c",
    "libc": "spike/libc_min.c",
}
_HEADERS = {
    "htif": "spike/htif.h",
    "out_b64": "out_b64.h",
    "out_bin": "out_bin.h",
    "out_bin_memory": "out_bin_memory.h",
    "out_packet_v2": "out_packet_v2.h",
}
_CFLAGS = frozenset(
    {
        "-O0",
        "-O1",
        "-O2",
        "-O3",
        "-Os",
        "-Og",
        "-g",
        "-ffreestanding",
        "-nostdlib",
        "-nostartfiles",
        "-fno-builtin",
        "-fno-tree-vectorize",
        "-fno-vectorize",
        "-fno-slp-vectorize",
        "-fno-tree-loop-distribute-patterns",
        "-ffunction-sections",
        "-fdata-sections",
        "-fno-pie",
        "-fno-pic",
        "-fno-stack-protector",
        "-mno-relax",
        "-std=c11",
        "-std=gnu11",
    }
)
_LDFLAGS = frozenset({"-Wl,--gc-sections", "-Wl,--no-relax", "-Wl,--build-id=none", "-no-pie"})
_READOUT = {"scalar_abi", "epilogue_capability", "operand_sum", "stage_routes"}
_SCOPE = "selected process and complete console only; hardware, timing and runtime qualification unestablished"


class RoCCExecutionError(ValueError):
    """A selected execution input is missing, unsupported or changed."""


def _require(condition, message):
    if not condition:
        raise RoCCExecutionError(message)


def _fields(value, required, optional=()):
    _require(
        type(value) is dict and set(required) <= set(value) <= set(required) | set(optional),
        "execution selection has unsupported or missing fields",
    )


def _positive(value):
    _require(type(value) is int and 0 < value < 2**63, "execution budget requires a positive bounded integer")


def _path(value):
    _require(
        type(value) is str and "\0" not in value and Path(value).is_absolute() and ".." not in Path(value).parts,
        "execution selection requires an explicit absolute path",
    )
    return Path(value)


def _sha(value):
    _require(
        type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value),
        "execution selection requires an exact SHA256 digest",
    )


def _pin_shape(value):
    _fields(value, {"path", "sha256"})
    _path(value["path"])
    _sha(value["sha256"])


def _regular(path):
    try:
        okay = (
            not any(p.is_symlink() for p in (path, *path.parents))
            and path.resolve() == path
            and stat.S_ISREG(path.stat().st_mode)
        )
    except OSError:
        okay = False
    _require(okay, "selected execution member is not a canonical regular file")


def _digest(path):
    _regular(path)
    return stat_memo.cached("file_sha256", str(path), lambda: stat_memo.file_signature(path), lambda: sha256_file(path))


def _check_pin(pin, *, executable=False):
    path = _path(pin["path"])
    _require(_digest(path) == pin["sha256"], "selected execution member changed")
    _require(not executable or os.access(path, os.X_OK), "selected execution tool is not executable")
    return path


def _full_call_selected(block):
    return "core_aten_execution_provider" in block or bool(os.environ.get("MERLIN_CORE_ATEN_EXECUTION_PROVIDER"))


def _provider_writable_roots(contract, candidate_writable_roots=()):
    """Exclude every operator-declared candidate write grant and workspace.

    These are absolute roots, independent of target and authoring layout. The
    deployment owner supplies the complete union as contract data; filesystem
    mode bits describe the operator's access, not the candidate's permissions.
    """
    roots = contract.get("candidate_writable_roots", [])
    _require(type(roots) is list, "candidate writable roots must be an explicit path list")
    roots = [*roots, *(str(Path(root).absolute()) for root in candidate_writable_roots if root is not None)]
    for variable in ("MERLIN_COMMON_WORKSPACE", "MERLIN_SANDBOX_WORKSPACE"):
        workspace = os.environ.get(variable)
        if workspace:
            roots.append(workspace)
    return tuple(_path(root).resolve() for root in roots)


def _provider_placement(contract, path, candidate_writable_roots=()):
    for writable in _provider_writable_roots(contract, candidate_writable_roots):
        _require(
            not path.resolve().is_relative_to(writable),
            "pinned Core ATen execution provider lies under a candidate-writable root",
        )


def _resource(identifier, roster):
    # Do not honor runtime/repo overrides that could turn an ID into vendor code.
    owner = checkout_root()
    root = owner / "merlin/runtime" if owner is not None else python_source_dir() / "merlin/_data/runtime"
    return root / "baremetal" / roster[identifier]


def _units(rows, roster):
    _require(type(rows) is list and rows, "execution recipe requires explicit core runtime selections")
    names = []
    for row in rows:
        _fields(row, {"id", "sha256"})
        _require(
            type(row["id"]) is str and row["id"] in roster, "execution recipe includes an unsupported runtime unit"
        )
        _sha(row["sha256"])
        names.append(row["id"])
    _require(len(set(names)) == len(names), "execution recipe repeats a runtime unit")


def _strings(value):
    _require(
        type(value) is list and all(type(x) is str and x and "\0" not in x for x in value),
        "execution selection requires exact string arguments",
    )


def _validate_toolchain(block, abi):
    _fields(
        block,
        {
            "compiler",
            "runtime_units",
            "headers",
            "link_script",
            "load_address",
            "cflags",
            "ldflags",
            "kernel_stack_frame",
        },
    )
    _pin_shape(block["compiler"])
    _pin_shape(block["link_script"])
    _positive(block["load_address"])
    _units(block["runtime_units"], _RUNTIME)
    _units(block["headers"], _HEADERS)
    _require(
        {"startup", "htif_console"} <= {r["id"] for r in block["runtime_units"]}
        and "htif" in {r["id"] for r in block["headers"]},
        "execution recipe omits the selected startup or console ABI",
    )
    required_headers = (
        {"htif", "out_b64"}
        if abi.readback_policy.transport == FULL_VALUES_B64
        else {"htif", "out_bin", "out_bin_memory"}
    )
    _require(
        required_headers <= {row["id"] for row in block["headers"]},
        "execution recipe omits its complete selected readback header roster",
    )
    _strings(block["cflags"])
    _strings(block["ldflags"])
    flags = block["cflags"]
    for prefix in ("-march=", "-mabi="):
        _require(
            sum(flag.startswith(prefix) and len(flag) > len(prefix) for flag in flags) == 1,
            "execution recipe requires one explicit ISA and ABI selection",
        )
    for prefix in ("--target=", "-fuse-ld="):
        _require(
            sum(flag.startswith(prefix) for flag in flags) <= 1,
            "execution recipe contains ambiguous compiler selectors",
        )
    for flag in flags:
        _require(
            flag in _CFLAGS
            or any(
                flag.startswith(prefix)
                and flag[len(prefix) :].isascii()
                and all(c.isalnum() or c in "_-." for c in flag[len(prefix) :])
                and flag[len(prefix) :]
                for prefix in ("-march=", "-mabi=", "-mcmodel=", "--target=", "-fuse-ld=")
            ),
            "execution recipe contains an unsupported compiler option",
        )
    _require(
        all(flag in _LDFLAGS for flag in block["ldflags"]), "execution recipe contains an unsupported linker option"
    )
    stack = block["kernel_stack_frame"]
    _fields(stack, {"entry_symbol", "max_static_bytes"})
    _require(stack["entry_symbol"] == abi.pointer_abi.entry_symbol, "execution recipe and harness entry differ")
    _positive(stack["max_static_bytes"])


def _execution_timeout_ceiling(block):
    """Only reviewed host selection can extend the legacy process ceiling."""
    if "execution_resources" not in block:
        return 600
    resources = block["execution_resources"]
    _fields(resources, {"max_native_timeout_s"}, {"max_model_spike_timeout_s"})
    ceiling = resources["max_native_timeout_s"]
    _require(
        type(ceiling) is int and 0 < ceiling <= 86400,
        "selected native process ceiling must be an integer within 1..86400 seconds",
    )
    return ceiling


def _model_spike_timeout_ceiling(block):
    """A separately selected process bound for whole-model functional Spike runs."""
    _execution_timeout_ceiling(block)
    resources = block.get("execution_resources", {})
    ceiling = resources.get("max_model_spike_timeout_s", 600)
    _require(
        type(ceiling) is int and 0 < ceiling <= 172800,
        "selected model Spike process ceiling must be an integer within 1..172800 seconds",
    )
    return ceiling


_ELF = "{elf}"


def _elf_plusarg_name(token):
    """The NAME of a ``+NAME={elf}`` token, or None when the token is not exactly that form."""
    name, separator, value = token.partition("=")
    if not (separator and value == _ELF and name.startswith("+") and len(name) > 1):
        return None
    if any(c in "{}=" or c.isspace() or not c.isprintable() for c in name):
        return None
    return name


def _validate_elf_operands(argv):
    """One positional ELF operand, plus optional ``+NAME={elf}`` plusargs naming that same ELF.

    The only substitution is the caller's ELF path, as an exact whole-value replacement:
    every other token stays brace-free, so no other placeholder or partial template can be
    declared, and the process is still started without a shell. However many tokens name
    the ELF, it remains the single hashed process input checked before and after the run.
    """
    _require(argv.count(_ELF) == 1, "execution command requires exactly one ELF operand")
    plusargs = []
    for token in argv:
        if token == _ELF or "{" not in token and "}" not in token:
            continue
        name = _elf_plusarg_name(token)
        _require(name is not None, "execution command substitutes only the ELF path, as {elf} or +NAME={elf}")
        plusargs.append(name)
    _require(len(plusargs) == len(set(plusargs)), "execution command repeats an ELF plusarg")


def _validate_engine(engine, block, *, timeout_ceiling=600, spike_timeout_ceiling=600):
    required = {"binary", "argv", "environment", "cwd", "max_timeout_s", "max_console_bytes", "failure_markers"}
    _fields(block, required | ({"receipt"} if engine in {"gsim", "verilator"} else set()), {"readback_transport"})
    if "readback_transport" in block:
        _require(
            engine == "gsim"
            and block["readback_transport"] in {COHERENT_DUMP_V1, COHERENT_PACKET_V1, COHERENT_PACKET_V2},
            "selected readback override requires the coherent GSim full-value transport",
        )
    _pin_shape(block["binary"])
    if engine in {"gsim", "verilator"}:
        _pin_shape(block["receipt"])
    _path(block["cwd"])
    _strings(block["argv"])
    _validate_elf_operands(block["argv"])
    _require(
        type(block["environment"]) is dict
        and all(
            type(k) is str and k and "=" not in k and "\0" not in k and type(v) is str and "\0" not in v
            for k, v in block["environment"].items()
        ),
        "execution requires an explicit process environment",
    )
    _positive(block["max_timeout_s"])
    _require(
        block["max_timeout_s"] <= (spike_timeout_ceiling if engine == "spike" else timeout_ceiling),
        "execution deadline exceeds the bounded process limit",
    )
    _positive(block["max_console_bytes"])
    _strings(block["failure_markers"])
    if engine == "spike":
        _require(
            any(token.startswith("--isa=") and len(token) > 6 for token in block["argv"])
            and not any(token.startswith(("--extension", "--extlib")) for token in block["argv"]),
            "functional execution requires an explicit ISA and a single selected extension",
        )


def _validate_readout(block):
    _fields(block, (), _READOUT)
    for key in ("scalar_abi", "operand_sum"):
        if key in block:
            _require(block[key] is None or type(block[key]) is dict, "readout observation is not a data mapping")
    for key in ("epilogue_capability", "stage_routes"):
        if key in block:
            _require(
                block[key] is None or type(block[key]) is list and all(type(r) is dict for r in block[key]),
                "readout observation is not a complete data roster",
            )


def _gsim_startup_transport():
    selected = os.environ.get("MERLIN_GSIM_STARTUP_PRELOAD")
    _require(selected in {None, "", "0", "1"}, "selected gSIM startup preload must be 0 or 1")
    return "original_dram_elf_preload_v1" if selected == "1" else None


@dataclass(frozen=True)
class BoundRoCCBackend:
    target: str
    _selection_json: str
    rocc_semantics: object
    __name__ = __name__
    __file__ = __file__
    EXECUTION_CAPABILITIES = {
        "whole_program_kernel_abi": "core logical pointer harness with original full input/output membership"
    }
    REQUIRES_EXPLICIT_LOGICAL_INPUTS = True

    def _data(self):
        return json.loads(self._selection_json)

    def _block(self):
        return self._data()["contract"]["runner"]["chipyard_rocc"]

    def operand_source_relocations(self, original_facts_path):
        """Reopen the original selected observer's byte-identical source moves."""
        from merlin.targetgen.rocc.selected_operand_protocol import (
            selected_source_relocations,
        )
        from merlin.targetgen.rocc.semantics import BoundSemantics

        data = self._data()
        selection = data["contract"].get("rocc_operand_selection")
        if selection is None:
            return None
        path = Path(original_facts_path)
        _require(path.is_file() and not path.is_symlink(), "selected original facts are missing or indirect")
        _require(_digest(path) == selection["original_facts"]["sha256"], "execution uses different original facts")
        original = BoundSemantics(target=self.target, contract=data["contract"], facts=data["facts"])
        return selected_source_relocations(original, selection)

    def _execution_firrtl_sha256(self):
        """The FIRRTL an engine of the runner's configuration must be built from (see :func:`bind`)."""
        return _execution_binding(self._data()["facts"], self._block()["config"])["firrtl"]["sha256"]

    @property
    def ORACLE(self):
        return {
            engine: {
                "engine": engine,
                "kind": "functional" if engine == "spike" else "rtl",
                "fidelity": "functional_model" if engine == "spike" else "elaborated_rtl",
                "derived_from_rtl": engine in {"gsim", "verilator"},
                "scope": _SCOPE,
            }
            for engine in self._block()["engines"]
        }

    def _readout(self, key):
        return self._block().get("readout", {}).get(key)

    def readback_policy(self):
        from merlin.runtime.harness_render import validate_contract

        return validate_contract(self._data()["contract"]).readback_policy

    def engine_readback_policy(self, simulator, *, cb=None):
        """Only an explicit sealed engine declaration overrides the default."""
        block = self._engine(simulator)
        transport = block.get("readback_transport", self.readback_policy().transport)
        if transport in {COHERENT_DUMP_V1, COHERENT_PACKET_V1, COHERENT_PACKET_V2} and cb is not None:
            from merlin.runtime.harness_render import _roster, _tensor

            normalized, _ = _roster(cb)
            if any(
                not _tensor(normalized["tensors"][name])[0]
                or normalized["tensors"][name]["dtype"] not in {"i8", "i16", "i32", "i64", "f32"}
                for name in normalized["kernel_abi"]["outputs"]
            ):
                return self.readback_policy()
        if transport in (COHERENT_PACKET_V1, COHERENT_PACKET_V2):
            required = {"htif", "out_b64", "out_bin", "out_bin_memory"}
            if transport == COHERENT_PACKET_V2:
                required.add("out_packet_v2")
            _require(
                required <= {row["id"] for row in self._block()["toolchain"]["headers"]},
                "selected packet transport omits its original complete codec header roster",
            )
        return ReadbackPolicy(transport)

    def memory_readback_transport(self, simulator, *, policy_transport=None):
        transport = self.engine_readback_policy(simulator).transport
        if policy_transport not in (None, transport) or transport not in {
            COHERENT_DUMP_V1,
            COHERENT_PACKET_V1,
            COHERENT_PACKET_V2,
        }:
            return None
        return "gsim_" + transport if simulator == "gsim" else None

    def readout_scalar_abi(self):
        return self._readout("scalar_abi")

    def readout_epilogue_capability(self):
        return self._readout("epilogue_capability")

    def readout_operand_sum(self):
        return self._readout("operand_sum")

    def epilogue_stage_routes(self):
        return self._readout("stage_routes") or []

    def harness_build_recipe(self):
        block = self._block()["toolchain"]
        compiler = _check_pin(block["compiler"], executable=True)
        script = _check_pin(block["link_script"])
        _require(script.stat().st_size <= 1024 * 1024, "selected linker layout exceeds the bounded input limit")
        with script.open("rb") as stream:
            text = stream.read(1024 * 1024 + 1)
        _require(len(text) <= 1024 * 1024, "selected linker layout exceeds the bounded input limit")
        words = "".join(c if c.isalnum() or c == "_" else " " for c in text.decode("utf-8")).split()
        _require(
            not {"INPUT", "GROUP", "SEARCH_DIR", "INCLUDE", "STARTUP"}.intersection(words),
            "selected linker layout includes external compilation inputs",
        )
        units, headers = [], []
        for rows, roster, dest in ((block["runtime_units"], _RUNTIME, units), (block["headers"], _HEADERS, headers)):
            for row in rows:
                path = _resource(row["id"], roster)
                _check_pin({"path": str(path), "sha256": row["sha256"]})
                dest.append(path)
        return HarnessBuildRecipe(
            compiler=compiler,
            include_roots=tuple(dict.fromkeys(p.parent for p in headers)),
            support_sources=tuple(units),
            header_dependencies=tuple(headers),
            link_script=script,
            load_address=block["load_address"],
            cflags=tuple(block["cflags"]),
            ldflags=tuple(block["ldflags"]),
            error_cls=RoCCExecutionError,
            kernel_stack_frame=KernelStackFramePolicy(**block["kernel_stack_frame"]),
        )

    def gcc_path(self):
        return _check_pin(self._block()["toolchain"]["compiler"], executable=True)

    def core_aten_execution_provider(self):
        """Reopen the explicitly pinned full-call provider before trusting executable code."""
        return self.core_aten_execution_provider_source()[0]

    def execution_provider_writable_roots(self, candidate_writable_roots=()):
        return _provider_writable_roots(self._data()["contract"], candidate_writable_roots)

    def core_aten_execution_provider_source(self, selected=None, candidate_writable_roots=()):
        """Return the path and exact verified source bytes from one read, never bytecode."""
        pin = self._block().get("core_aten_execution_provider")
        _require(pin is not None, "selected Core ATen execution provider has no contract pin")
        path = _path(pin["path"])
        _require(
            selected is None or Path(selected) == path,
            "selected Core ATen execution provider path differs from the contract pin",
        )
        _provider_placement(self._data()["contract"], path, candidate_writable_roots)
        try:
            _regular(path)
            source = path.read_bytes()
        except (OSError, RoCCExecutionError) as exc:
            raise RoCCExecutionError("pinned Core ATen execution provider file is unavailable") from exc
        _require(
            hashlib.sha256(source).hexdigest() == pin["sha256"], "pinned Core ATen execution provider SHA256 mismatch"
        )
        return path, source

    def verify_execution_inputs(self):
        """Check selected build and engine identities without executing tools."""
        self.harness_build_recipe()
        if _full_call_selected(self._block()):
            self.core_aten_execution_provider()
        return {engine: self._engine_identity(engine) for engine in self._block()["engines"]}

    def render_harness(
        self,
        cb,
        *,
        target,
        inputs=None,
        readback_policy=None,
        warm_profile=None,
        source_owned_mutables=(),
        blobs=None,
        host_storage_limit_bytes=None,
    ):
        _require(target == self.target, "logical harness target differs from the selected backend")
        if warm_profile is not None:
            raise NotImplementedError("selected logical harness has no qualified warm profile transport")
        from merlin.runtime.harness_render import render_harness

        contract = self._data()["contract"]
        budget = (contract.get("logical_harness") or {}).get("storage_budget_bytes")
        if host_storage_limit_bytes is not None:
            _require(
                type(host_storage_limit_bytes) is int and 0 < host_storage_limit_bytes <= 256 << 20,
                "prospective logical host storage exceeds its fixed software ceiling",
            )
            budget = min(budget, host_storage_limit_bytes) if budget is not None else host_storage_limit_bytes
        return render_harness(
            cb,
            target=target,
            inputs=inputs,
            contract=contract,
            readback_policy=readback_policy,
            source_owned_mutables=source_owned_mutables,
            blobs=blobs,
            **({"max_storage_bytes": budget} if budget is not None else {}),
        )

    def complete_call_timing(self):
        from merlin.runtime.complete_call_timing import from_contract

        return from_contract(self._data()["contract"])

    def build_source_paths(self):
        from merlin.runtime import complete_call_timing, direct_kernel_harness, harness_render, kernel_call_timing

        # These files decide the emitted harness bytes. The counter's selected
        # Rocket/ISA source pins are verified by the timing selections and
        # carried in contract data; they are not renderer sources.
        self.complete_call_timing()
        kernel_call_timing.from_contract(self._data()["contract"])
        return (
            Path(complete_call_timing.__file__).resolve(),
            Path(direct_kernel_harness.__file__).resolve(),
            Path(harness_render.__file__).resolve(),
            Path(kernel_call_timing.__file__).resolve(),
        )

    def _engine(self, engine):
        selection = self._block()
        block = selection["engines"].get(engine)
        _require(block is not None, "requested execution engine is not selected")
        _validate_engine(
            engine,
            block,
            timeout_ceiling=_execution_timeout_ceiling(selection),
            spike_timeout_ceiling=_model_spike_timeout_ceiling(selection),
        )
        return block

    def execution_timeout_limit(self, simulator):
        """The immutable selected engine's process deadline ceiling."""
        return self._engine(simulator)["max_timeout_s"]

    def execution_argv_template(self, simulator):
        """Original command, optionally preloading this same verified ELF before hart release."""
        argv = list(self._engine(simulator)["argv"])
        if simulator == "gsim" and _gsim_startup_transport() is not None:
            _require(
                not any(arg.startswith("+loadmem=") for arg in argv),
                "selected gSIM startup preload conflicts with another ELF selection",
            )
            # The original registered native harness writes only declared DRAM
            # during load_program(). Later TSI/coherent reads remain live RTL.
            argv.append("+loadmem={elf}")
        return tuple(argv)

    def _engine_identity(self, engine):
        block = self._engine(engine)
        binary = _check_pin(block["binary"], executable=True)
        identity = {
            "engine": engine,
            "binary": block["binary"],
            "selection_sha256": hashlib.sha256(self._selection_json.encode()).hexdigest(),
        }
        if "readback_transport" in block:
            identity["readback_transport"] = block["readback_transport"]
        if "execution_resources" in self._block():
            identity["execution_resources"] = {
                **self._block()["execution_resources"],
                "selected_engine_timeout_s": block["max_timeout_s"],
            }
        if engine == "gsim":
            from merlin.targetgen import gsim_emulator as GE

            receipt = _check_pin(block["receipt"])
            status, _, lineage = GE._validate_receipt(self.target, binary, block["binary"]["sha256"], receipt)
            _require(
                status == "bound"
                and lineage["schema_version"] == GE.STRICT_RECEIPT_SCHEMA
                and lineage["firrtl_sha256"] == self._execution_firrtl_sha256(),
                "selected engine has no strict receipt for the original FIRRTL",
            )
            # The existing strict checker checks pin bytes, but the actual binary operand
            # must also equal the receipt's artifact path, not an equal-byte sibling.
            doc = json.loads(receipt.read_text(encoding="utf-8"))
            _require(
                doc["artifacts"]["binary"]["path"] == str(binary),
                "selected engine receipt identifies another executable",
            )
            identity["receipt"] = lineage
            startup = _gsim_startup_transport()
            if startup is not None:
                self.execution_argv_template(engine)  # Refuse conflicting selected startup operands.
                identity["startup_transport"] = startup
        elif engine == "verilator":
            from merlin.runtime.backends.rtl_build_receipt import validate

            receipt = _check_pin(block["receipt"])
            try:
                identity["receipt"] = validate(
                    target=self.target,
                    config=self._block()["config"],
                    original_fir_sha256=self._execution_firrtl_sha256(),
                    binary=binary,
                    receipt=receipt,
                    checked_pin=_check_pin,
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise RoCCExecutionError("selected elaborated RTL build identity is unavailable or changed") from exc
        else:
            from merlin.targetgen import spike_extension, target_registry

            contract = self._data()["contract"]
            selected = contract["runner"]["spike_extension"]
            library = _check_pin({"path": selected["extlib"], "sha256": selected["sha256"]})
            with target_registry.observed_contract(self.target, contract):
                extension = spike_extension.resolve(
                    self.target, default_library_dir=library.parent, default_extension_name=selected["extension_name"]
                )
            _require(
                extension.declared and extension.extlib == library, "functional extension selection is unavailable"
            )
            identity["extension"] = {
                "path": str(library),
                "sha256": selected["sha256"],
                "flags": list(extension.spike_flags()),
            }
        return identity

    def execution_engine_identity(self, engine):
        """Reopen the selected engine's build identity; execution gates remain separate."""
        return self._engine_identity(engine)

    def execution_input_paths(self, engine):
        """Every member the selected engine's identity check and process reopen, after verifying them.

        A caller that runs this backend inside a restricted filesystem view exposes exactly these
        paths; the identity check still runs there and refuses anything changed or absent. Absolute
        paths named by the selected command (a bare operand or a ``+NAME=<path>`` value) are included
        because the process reads them. An engine whose receipt kind is not enumerable here refuses.
        """
        identity = self._engine_identity(engine)
        block = self._engine(engine)
        paths = {_path(block["binary"]["path"]), _path(block["cwd"])}
        if _full_call_selected(self._block()):
            paths.add(self.core_aten_execution_provider())
        for token in block["argv"]:
            value = token.partition("=")[2] if "=" in token else token
            if value.startswith("/") and "{" not in value and Path(value).exists():
                paths.add(_path(value))
        if engine == "spike":
            paths.add(_path(identity["extension"]["path"]))
        elif engine == "verilator":
            receipt = _path(block["receipt"]["path"])
            paths.add(receipt)
            paths.update(_receipt_members(receipt))
        else:
            raise RoCCExecutionError("selected engine has no enumerable execution inputs")
        return tuple(sorted(paths))

    def _status(self, engine):
        try:
            self._engine_identity(engine)
            return True, "selected prebuilt execution inputs are byte-bound; runtime and timing unqualified"
        except (OSError, ValueError, KeyError, TypeError):
            return False, "selected prebuilt execution inputs are unavailable or changed"

    def available(self, simulator=None):
        if simulator is not None:
            return self._status(simulator)[0]
        return any(self._status(engine)[0] for engine in self._block()["engines"])

    def gsim_status(self):
        return self._status("gsim")

    def spike_status(self):
        return self._status("spike")

    def verilator_status(self):
        return self._status("verilator")

    def gsim_selected_firrtl_status(self):
        return self.gsim_status()

    def gsim_resolution(self):
        from merlin.targetgen.gsim_emulator import Resolution

        identity = self._engine_identity("gsim")
        return Resolution(
            target=self.target,
            path=_path(identity["binary"]["path"]),
            source="contract",
            ok=True,
            reason="selected prebuilt engine has strict file and transcript identity; runtime and timing unqualified",
            receipt=identity["receipt"],
            receipt_status="bound",
            digest=identity["binary"]["sha256"],
            flavour="binary",
        )

    def gsim_path(self):
        self._engine_identity("gsim")
        return _path(self._engine("gsim")["binary"]["path"])

    def spike_path(self):
        self._engine_identity("spike")
        return _path(self._engine("spike")["binary"]["path"])

    def spike_extension(self):
        """Expose the exact verified functional extension used by this runner."""
        extension = self._engine_identity("spike")["extension"]
        return tuple(extension["flags"]), _path(extension["path"]).parent

    def functional_trace_invocation(self, elf):
        """The selected functional command, logging every retired instruction and its writes to stderr."""
        flags = self._engine_identity("spike")["extension"]["flags"]
        template = (arg.replace("{elf}", str(elf)) for arg in self.execution_argv_template("spike"))
        block = self._engine("spike")
        return [block["binary"]["path"], *flags, "-l", "--log-commits", *template], dict(block["environment"])

    def verilator_path(self):
        self._engine_identity("verilator")
        return _path(self._engine("verilator")["binary"]["path"])

    _gsim_binary = gsim_path
    _spike_binary = spike_path
    _verilator_binary = verilator_path

    def parse_output(self, console, *, readback_policy=None):
        from merlin.runtime.backends.base import parse_console
        from merlin.runtime.direct_kernel_harness import MEMORY_DAMAGE, MEMORY_DAMAGE_REASON

        limit = max(row["max_console_bytes"] for row in self._block()["engines"].values())
        data = console.encode("utf-8") if type(console) is str else console
        _require(type(data) is bytes and len(data) <= limit, "execution console exceeds its selected byte budget")
        text = data.decode("utf-8")
        damaged = [row[1] for row in map(str.split, text.splitlines()) if len(row) == 2 and row[0] == MEMORY_DAMAGE]
        _require(
            not damaged,
            f"{MEMORY_DAMAGE_REASON}: {', '.join(damaged)}. A program may write its results and readwrite "
            "scratch, never an input or the bytes before and after a tensor",
        )
        # Validate uniqueness/completion around the existing value codec; do not
        # replace it with a target parser or accept overwritten output/metric rows.
        names, metrics, done = set(), set(), False
        for line in text.splitlines():
            parts = line.split()
            if not parts:
                continue
            marker = parts[0]
            _require(marker != "OUTSUM", "selected execution requires complete output values")
            if marker in {"OUT", "OUT_B64_BEGIN", "METRIC", "DONE"} or marker.startswith("OUT_B64_"):
                _require(not done, "selected output frame continues after completion")
            if marker in {"OUT", "OUT_B64_BEGIN"}:
                index = 1 if marker == "OUT" else 2
                _require(
                    len(parts) > index and parts[index] not in names, "selected output frame repeats or omits a name"
                )
                names.add(parts[index])
            elif marker == "METRIC":
                _require(len(parts) == 3 and parts[1] not in metrics, "selected output frame repeats or omits a metric")
                metrics.add(parts[1])
            elif marker == "DONE":
                _require(len(parts) == 1, "selected output completion is malformed")
                done = True
        outputs, raw = parse_console(text, error_cls=RoCCExecutionError)
        selected = self.readback_policy() if readback_policy is None else readback_policy
        _require(
            type(selected) is ReadbackPolicy
            and selected
            in {
                ReadbackPolicy(OUT_DIGEST_V1),
                self.readback_policy(),
                *(self.engine_readback_policy(e) for e in self._block()["engines"]),
            },
            "selected output parser has no declared output policy",
        )
        if selected.transport == FULL_VALUES_B64:
            _require(bool(outputs), "selected execution omitted complete output values")
        return outputs, raw

    def run_declared_model_elf(self, elf, *, timeout, capture_bytes=False):
        """Run an explicitly selected saved-model image with its own machine declarations.

        Ordinary kernel invocations retain their contract argv. Model callers
        separately verify the declared board/ISA and original-source build.
        """
        return self.run_elf(
            elf, simulator="spike", timeout=timeout, capture_bytes=capture_bytes, declared_model_machine=True
        )

    def run_elf(
        self,
        elf,
        *,
        simulator,
        timeout,
        capture_bytes=False,
        declared_model_machine=False,
        memory_readback=None,
        private_max_cycles=None,
        **kwargs,
    ):
        _require(
            not kwargs and type(capture_bytes) is bool and type(declared_model_machine) is bool,
            "selected execution received unsupported options",
        )
        _require(
            private_max_cycles is None
            or (
                simulator == "gsim"
                and memory_readback is None
                and type(private_max_cycles) is int
                and 0 < private_max_cycles <= (1 << 63) - 1
            ),
            "private gSIM cycle budget must be a positive declared integer",
        )
        _require(
            not declared_model_machine or simulator == "spike",
            "saved-model machine declarations select only the functional simulator",
        )
        block = self._engine(simulator)
        _require(
            type(timeout) in (int, float) and math.isfinite(timeout) and 0 < timeout <= block["max_timeout_s"],
            "selected execution requires a bounded deadline",
        )
        from merlin.common.execution_deadline import ExecutionDeadline

        process_deadline = ExecutionDeadline.start(timeout)
        before = self._engine_identity(simulator)
        path = Path(elf)
        elf_sha = _digest(path)
        export = None
        if memory_readback is not None:
            from merlin.runtime.backends import _chipyard_memory_readback
            from merlin.runtime.native_runtime import active_native_runtime

            _require(
                active_native_runtime() is None,
                "selected native filesystem view has no approved coherent-export mapping; "
                "select the direct execution mode explicitly or retain the original console transport",
            )
            _require(
                simulator == "gsim"
                and not capture_bytes
                and not declared_model_machine
                and self.engine_readback_policy(simulator).transport
                in {COHERENT_DUMP_V1, COHERENT_PACKET_V1, COHERENT_PACKET_V2},
                "selected engine has no declared coherent full-value transport",
            )
            export = _chipyard_memory_readback.prepare_memory_readback(path, simulator, memory_readback)
            _require(export.elf_sha256 == elf_sha, "selected memory export differs from the original ELF")
            _require(
                memory_readback.get("transport") == self.memory_readback_transport(simulator),
                "selected memory export differs from the declared engine transport",
            )
        cwd = _path(block["cwd"])
        _require(
            cwd.resolve() == cwd and not any(p.is_symlink() for p in (cwd, *cwd.parents)) and cwd.is_dir(),
            "selected execution working directory is unavailable",
        )
        flags = before.get("extension", {}).get("flags", [])
        template = self.execution_argv_template(simulator)
        if private_max_cycles is not None:
            cycle_args = [arg for arg in template if arg.startswith("+max-cycles=")]
            _require(
                len(cycle_args) == 1 and cycle_args[0].removeprefix("+max-cycles=").isdigit(),
                "selected gSIM command has no unique source-bound cycle limit",
            )
            template = tuple(f"+max-cycles={private_max_cycles}" if arg == cycle_args[0] else arg for arg in template)
        _require(
            (_gsim_startup_transport() if simulator == "gsim" else None) == before.get("startup_transport"),
            "selected startup transport changed before execution",
        )
        argv = [block["binary"]["path"], *flags, *(arg.replace("{elf}", str(path)) for arg in template)]
        if export is not None:
            _require(
                not any(arg.startswith(("+dump-", "+signature")) for arg in argv),
                "selected engine repeats memory-export arguments",
            )
            argv.extend(export.argv_suffix)
        dependencies = [Path(__file__).resolve(), _path(block["binary"]["path"])]
        process_inputs = [path]
        if export is not None:
            dependencies.append(Path(_chipyard_memory_readback.__file__).resolve())
            process_inputs.append(export.regions_path)
        if declared_model_machine:
            from merlin.llvmlower import toolchain
            from merlin.runtime.backends import spike_model

            selected_machine_tools = (toolchain.nm(), toolchain.readelf())
            machine_tools = tuple(tool.resolve(strict=True) for tool in selected_machine_tools)
            machine_tool_pins = {str(tool): _digest(tool) for tool in machine_tools}
            memory, isa, harts = (
                spike_model.declared_memory(path),
                spike_model.declared_isa(path),
                spike_model.declared_harts(path),
            )
            _require(
                memory is not None
                and isa is not None
                and memory[0] >= 0
                and memory[1] > 0
                and memory[0] + memory[1] <= 1 << 64,
                "saved model has no bounded explicit memory/ISA declaration",
            )
            _require(
                harts is None or type(harts) is int and 0 < harts <= 256,
                "saved model has an invalid declared hart count",
            )
            _require(_digest(path) == elf_sha, "saved model changed while reading machine declarations")
            _require(
                tuple(tool.resolve(strict=True) for tool in selected_machine_tools) == machine_tools
                and all(_digest(tool) == machine_tool_pins[str(tool)] for tool in machine_tools),
                "saved-model machine inspection tools changed",
            )
            selected = [arg for arg in argv[1:] if not arg.startswith(("--isa=", "-m", "-p"))]
            machine = [f"--isa={isa}", f"-m{hex(memory[0])}:{hex(memory[1])}"]
            if harts is not None:
                machine.append(f"-p{harts}")
            argv = [argv[0], *machine, *selected]
            dependencies.extend([Path(spike_model.__file__).resolve(), *machine_tools])
        if simulator in {"gsim", "verilator"}:
            dependencies.append(_path(block["receipt"]["path"]))
        else:
            dependencies.append(Path(before["extension"]["path"]))
        from merlin.runtime.native_runtime import active_native_runtime, forget_native_observation, run_in_native_view

        forget_native_observation()
        if simulator == "gsim" and export is None and active_native_runtime() is not None:
            from merlin.targetgen.rtl_engine_policy import gsim_runtime_slot

            with gsim_runtime_slot(wait_timeout_s=timeout):
                selected_result = run_in_native_view(
                    self,
                    path,
                    argv=argv,
                    environment=block["environment"],
                    cwd=cwd,
                    timeout=process_deadline.remaining("selected execution budget expired while waiting for a slot"),
                    capture_bytes=capture_bytes,
                    unlimited_stack=False,
                    raw_result=True,
                )
            if selected_result is not None:
                selected_result.check_returncode()
                _require(
                    self._engine_identity(simulator) == before and _digest(path) == elf_sha,
                    "selected engine or ELF changed during execution",
                )
                _require(
                    not any(
                        marker.encode() in selected_result.stdout + selected_result.stderr
                        for marker in block["failure_markers"]
                    ),
                    "selected execution reported a declared failure",
                )
                return selected_result.stdout if capture_bytes else selected_result.stdout.decode("utf-8")
        # Records accompany this caller's original ELF, never a discovered runtime.
        with I.observe(
            path.parent,
            stage="selected_rocc_process",
            argv=argv,
            cwd=cwd,
            env=block["environment"],
            inputs=tuple(process_inputs),
            dependencies=dependencies,
        ) as observed:
            from merlin.targetgen.rtl_engine_policy import simulation_runtime_slot

            slot = simulation_runtime_slot(simulator, wait_timeout_s=timeout)
            with slot:
                if export is not None:
                    export.revalidate()
                result = _bounded_process(
                    argv,
                    cwd=cwd,
                    env=block["environment"],
                    timeout=process_deadline.remaining("selected execution budget expired while waiting for a slot"),
                    max_bytes=block["max_console_bytes"],
                    observed=observed,
                )
            result.check_returncode()
            _require(
                self._engine_identity(simulator) == before and _digest(path) == elf_sha,
                "selected engine or ELF changed during execution",
            )
            if export is not None:
                export.revalidate(completed=True)
            I.verify(observed.path)
            I.require_environment(observed.path, environment=block["environment"])
        data = result.stdout
        _require(
            not any(marker.encode() in data + result.stderr for marker in block["failure_markers"]),
            "selected execution reported a declared failure",
        )
        return data if capture_bytes else data.decode("utf-8")


def _receipt_members(receipt):
    """Paths an already validated elaborated-RTL receipt pins, and every pin of its stage records."""
    document = json.loads(receipt.read_bytes())
    pins = [document["firrtl"], document["binary"], document["transport_library"], document["driver_source"]]
    for key in ("hdl", "model_sources", "model_archives", "transport_sources", "transport_configuration"):
        pins.extend(document[key])
    pins.extend(document["bridge_sources"])
    members = set()
    for stage in document["stages"]:
        record = _path(stage["invocation"]["path"])
        members.add(record)
        observed = json.loads(record.read_text(encoding="utf-8"))
        pins.extend((observed["executable"], observed["stdout"], observed["stderr"]))
        for key in ("inputs", "outputs", "dependencies"):
            pins.extend(observed[key])
    members.update(_path(pin["path"]) for pin in pins)
    return members


def _bounded_process(argv, *, cwd, env, timeout, max_bytes, observed):
    """Keep complete stdout frames separate from bounded process diagnostics."""
    process = subprocess.Popen(
        argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True
    )
    data = {"stdout": bytearray(), "stderr": bytearray()}
    deadline = time.monotonic() + timeout
    try:
        with selectors.DefaultSelector() as poll:
            poll.register(process.stdout, selectors.EVENT_READ, "stdout")
            poll.register(process.stderr, selectors.EVENT_READ, "stderr")
            while poll.get_map():
                left = deadline - time.monotonic()
                if left <= 0:
                    raise subprocess.TimeoutExpired(
                        argv, timeout, output=bytes(data["stdout"]), stderr=bytes(data["stderr"])
                    )
                for key, _ in poll.select(min(left, 0.1)):
                    total = len(data["stdout"]) + len(data["stderr"])
                    chunk = os.read(key.fileobj.fileno(), min(65536, max_bytes + 1 - total))
                    if not chunk:
                        poll.unregister(key.fileobj)
                    else:
                        data[key.data].extend(chunk)
                        _require(
                            len(data["stdout"]) + len(data["stderr"]) <= max_bytes,
                            "execution console exceeds its selected byte budget",
                        )
            process.wait(timeout=max(0.001, deadline - time.monotonic()))
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        observed.complete(
            subprocess.CompletedProcess(
                argv, process.returncode, stdout=bytes(data["stdout"]), stderr=bytes(data["stderr"])
            )
        )
        raise
    finally:
        process.stdout.close()
        process.stderr.close()
    result = subprocess.CompletedProcess(
        argv, process.returncode, stdout=bytes(data["stdout"]), stderr=bytes(data["stderr"])
    )
    observed.complete(result)
    return result


def _execution_binding(facts, config):
    from merlin.targetgen.rtl.unit_correspondence import ExecutionBindingError, execution_binding

    try:
        return execution_binding(facts, config=config)
    except ExecutionBindingError as exc:
        raise RoCCExecutionError(
            "selected contract or original facts identify another target or configuration"
        ) from exc


#: Set only by a caller that grades many programs against one frozen selection.
_REUSE_SEMANTICS = ContextVar("reuse_verified_semantics", default=False)


@contextlib.contextmanager
def reusing_verified_semantics():
    """Verify a selection's sources once while their stat identities hold, not at every bind."""
    token = _REUSE_SEMANTICS.set(True)
    try:
        yield
    finally:
        _REUSE_SEMANTICS.reset(token)


def _selected_files(selection):
    """Every file a pinned operand selection names, itself included."""
    files = {selection["original_facts"]["path"], selection["sidecar"]["path"]}
    pending = [json.loads(Path(selection["sidecar"]["path"]).read_bytes())]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            files.update(node[key] for key in ("path", "source") if type(node.get(key)) is str and node[key][:1] == "/")
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    return sorted(files)


def _semantics(*, target, contract, facts, snapshot):
    from merlin.targetgen.rocc.semantics import bind as bind_semantics

    selection = contract.get("rocc_operand_selection")
    if selection is None or not _REUSE_SEMANTICS.get():
        return bind_semantics(target=target, contract=contract, facts=facts)

    def signature():
        rows = [stat_memo.file_signature(path) for path in _selected_files(selection)]
        return None if None in rows else tuple(row for (row,) in rows)

    key = (target, hashlib.sha256(snapshot.encode()).hexdigest())
    # The tuple shares one object instead of copying it: BoundSemantics is read-only once bound.
    return stat_memo.cached(
        "rocc_semantics", key, signature, lambda: (bind_semantics(target=target, contract=contract, facts=facts),)
    )[0]


def bind(*, target, contract, facts):
    """Bind already selected data once; no plugin, discovery, binary check or build."""
    _require(
        type(target) is str and target and type(contract) is dict and type(facts) is dict and facts,
        "RoCC execution requires an explicit contract and original facts",
    )
    try:
        snapshot = json.dumps(
            {"contract": contract, "facts": facts}, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise RoCCExecutionError("execution selection is not finite serializable data") from exc
    selected = json.loads(snapshot)
    contract, facts = selected["contract"], selected["facts"]
    runner = contract.get("runner")
    _require(type(runner) is dict and runner.get("backend") == "chipyard_rocc", "RoCC execution family is not selected")
    _require(not contract.get("plugin"), "data-bound runtime selection cannot grant executable provider hooks")
    block = runner.get("chipyard_rocc")
    _fields(
        block,
        {"version", "config", "toolchain", "engines"},
        {"readout", "execution_resources", "core_aten_execution_provider"},
    )
    if "core_aten_execution_provider" in block:
        _pin_shape(block["core_aten_execution_provider"])
        _provider_placement(contract, _path(block["core_aten_execution_provider"]["path"]))
    _require(
        type(block["version"]) is int and block["version"] == 1 and type(block["config"]) is str and block["config"],
        "RoCC execution requires a supported version and explicit configuration",
    )
    runtime = contract.get("runtime")
    if runtime is not None:
        _require(type(runtime) is dict, "selected runtime declarations must be a mapping")
        if "rtl_sim_config" in runtime:
            _require(
                runtime["rtl_sim_config"] == block["config"], "selected runtime and execution configurations differ"
            )
    inputs = facts.get("inputs")
    body = facts.get("facts")
    consistency = facts.get("source_consistency")
    _require(
        type(inputs) is dict and type(body) is dict and type(body.get("source")) is dict and type(consistency) is dict,
        "selected original facts omit their source configuration binding",
    )
    if "source" in facts:
        _require(type(facts["source"]) is dict, "selected original facts have an ambiguous source configuration")
    _require(
        contract.get("name") == target and inputs.get("target") == target,
        "selected contract or original facts identify another target or configuration",
    )
    # Facts of the runner's own configuration bind directly. Facts of another configuration bind
    # only through their verified simulation correspondence to this runner's configuration; the
    # engine receipt must then carry that simulation's FIRRTL (checked with the engine identity).
    binding = _execution_binding(facts, block["config"])
    _sha(inputs.get("fir_sha256"))
    _sha(binding["firrtl"]["sha256"])
    from merlin.runtime.harness_render import validate_contract

    abi = validate_contract(contract)
    _require(abi.readback_policy.transport == FULL_VALUES_B64, "selected execution has no coherent readback transport")
    _validate_toolchain(block["toolchain"], abi)
    _require(
        type(block["engines"]) is dict and block["engines"] and set(block["engines"]) <= {"spike", "gsim", "verilator"},
        "RoCC execution requires explicitly supported engines",
    )
    timeout_ceiling = _execution_timeout_ceiling(block)
    spike_timeout_ceiling = _model_spike_timeout_ceiling(block)
    for engine, engine_block in block["engines"].items():
        _validate_engine(
            engine, engine_block, timeout_ceiling=timeout_ceiling, spike_timeout_ceiling=spike_timeout_ceiling
        )
    if "spike" in block["engines"]:
        extension = runner.get("spike_extension")
        _fields(extension, {"extension_name", "extlib", "sha256"})
        _require(
            type(extension["extension_name"]) is str
            and extension["extension_name"]
            and all(c.isalnum() or c == "_" for c in extension["extension_name"]),
            "functional execution requires a plain selected extension name",
        )
        _path(extension["extlib"])
        _sha(extension["sha256"])
    if "readout" in block:
        _validate_readout(block["readout"])
    semantics = _semantics(target=target, contract=contract, facts=facts, snapshot=snapshot)
    return BoundRoCCBackend(target, snapshot, semantics)
