# Adapted from merlin@929897ec4 and the tuning profile in 5aea0193e.
"""Invocation-scoped code generation choices and measured variant selection."""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from pathlib import Path

FACTORS = (1, 2, 4, 8)

IO_MEMORY_OPTIONS = (
    "io_memory_bytes",
    "io_memory_base",
    "io_memory_alignment",
    "io_memory_capacity_base",
    "io_memory_capacity_bytes",
)


@dataclass(frozen=True)
class CodegenOptions:
    reduction_unroll: str = "auto"
    program_size_limit_bytes: int | None = None
    tuning_profile: dict | None = None
    io_memory_bytes: int | None = None
    exact_float_unroll: bool = False
    execution_instruction_limit: int | None = None
    application_buffer_views: bool = False
    io_memory_base: int | None = None
    io_memory_alignment: int | None = None
    io_memory_capacity_base: int | None = None
    io_memory_capacity_bytes: int | None = None
    application_residency: bool = False
    resident_bindings: dict | None = None
    # Linked bytes of this application's whole on-chip host (code, data, heap, and stack), from the caller's link.
    measured_host_bytes: int | None = None

    def __post_init__(self):
        if type(self.application_residency) is not bool:
            raise ValueError("application residency must be Boolean")
        if self.application_residency and (
            self.io_memory_capacity_base is None
            or self.io_memory_capacity_bytes is None
        ):
            raise ValueError(
                "application residency requires declared physical capacity"
            )
        if self.reduction_unroll not in ("auto", *(str(i) for i in FACTORS)):
            raise ValueError("reduction unroll must be auto, 1, 2, 4 or 8")
        if type(self.exact_float_unroll) is not bool:
            raise ValueError("exact float unroll must be Boolean")
        if type(self.application_buffer_views) is not bool:
            raise ValueError("application buffer views must be Boolean")
        if self.execution_instruction_limit is not None and (
            type(self.execution_instruction_limit) is not int
            or self.execution_instruction_limit <= 0
        ):
            raise ValueError("execution instruction limit must be a positive integer")
        size = self.program_size_limit_bytes
        if size is not None and (type(size) is not int or size <= 0):
            raise ValueError("program size budget must be a positive integer")
        if self.tuning_profile is not None:
            check_profile(self.tuning_profile)
        if self.io_memory_bytes is not None and (
            type(self.io_memory_bytes) is not int or self.io_memory_bytes <= 0
        ):
            raise ValueError("device I/O memory window must have a positive byte size")
        for name in ("io_memory_base", "io_memory_capacity_base"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in (
            "io_memory_alignment",
            "io_memory_capacity_bytes",
            "measured_host_bytes",
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")

    def identity_record(self):
        """Record active recipe choices without changing historical default identities."""
        record = asdict(self)
        if not self.application_residency:
            del record["application_residency"]
        if self.resident_bindings is None:
            del record["resident_bindings"]
        if not self.exact_float_unroll:
            del record["exact_float_unroll"]
        if self.execution_instruction_limit is None:
            del record["execution_instruction_limit"]
        if not self.application_buffer_views:
            del record["application_buffer_views"]
        if self.measured_host_bytes is None:
            del record["measured_host_bytes"]
        for name in IO_MEMORY_OPTIONS[1:]:
            if record[name] is None:
                del record[name]
        return record


def check_profile(profile):
    if (
        not isinstance(profile, dict)
        or profile.get("schema") != "merlin.native_tuning_profile"
    ):
        raise ValueError("unsupported tuning profile")
    if not isinstance(profile.get("key"), dict) or profile.get("objective") not in (
        "device_cycles",
        "warm_host_ticks",
    ):
        raise ValueError(
            "tuning profile needs its compilation key and measurement objective"
        )
    if not isinstance(profile.get("variants"), list):
        raise TypeError("tuning profile needs a list of measured variants")
    seen = set()
    for row in profile["variants"]:
        if not isinstance(row, dict):
            raise TypeError("tuning variant must be an object")
        factor = row.get("factor")
        if type(factor) is not int or factor not in FACTORS or factor in seen:
            raise ValueError("tuning factors must be distinct members of 1, 2, 4, 8")
        seen.add(factor)
        if row.get("status") != "passed":
            continue
        digest = row.get("program_sha256")
        if digest is not None and (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("measured program identity must be a SHA256 hex digest")
        samples = row.get(profile["objective"])
        if (
            row.get("correctness") != "passed"
            or type(row.get("bytes")) is not int
            or row["bytes"] <= 0
            or not isinstance(samples, list)
            or len(samples) != 5
            or any(type(v) is not int or v < 0 for v in samples)
        ):
            raise ValueError(
                "eligible tuning variant needs correctness and five measurements"
            )
    if seen != set(FACTORS):
        raise ValueError("tuning profile must account for all four factors")


_DEFAULT_OPTIONS = CodegenOptions()
_OPTIONS = ContextVar("native_codegen_options", default=_DEFAULT_OPTIONS)
_MATERIALIZATIONS = ContextVar("native_materializations", default=None)


@contextmanager
def codegen_options(options: CodegenOptions):
    """Share immutable options through nested target-region compilations."""
    token = _OPTIONS.set(options)
    cache_token = _MATERIALIZATIONS.set({})
    try:
        yield
    finally:
        _MATERIALIZATIONS.reset(cache_token)
        _OPTIONS.reset(token)


def current_codegen_options():
    return _OPTIONS.get()


def materialization_cache():
    """Optional invocation-local cache; providers own exact keys and replay checks."""
    return _MATERIALIZATIONS.get()


def options_from_args(args):
    """Read generic and provider-defined options from their declared fields."""
    factory = getattr(args, "_codegen_options_type", CodegenOptions)
    prepare = getattr(factory, "prepare_args", None)
    if prepare is not None:
        args = copy(args)
        prepare(args)
    supplied = {
        field.name: getattr(args, field.name)
        for field in fields(factory)
        if hasattr(args, field.name)
    }
    if path := supplied.get("tuning_profile"):
        supplied["tuning_profile"] = json.loads(Path(path).read_text())
    return factory(**supplied)


def choose_reduction_unroll(key: dict):
    options = current_codegen_options()
    profile = options.tuning_profile
    factor, reason = 1, "no_matching_profile"
    if options.reduction_unroll != "auto":
        factor, reason = int(options.reduction_unroll), "explicit_factor"
    elif profile is not None and profile["key"] == key:
        eligible = [row for row in profile["variants"] if row["status"] == "passed"]
        if not eligible:
            raise ValueError("matching tuning profile has no checked variant")
        # Different requested factors can emit identical code, for example a
        # contraction that fits one hardware tile. Timing noise must not select
        # a fictitious optimization. Keep the smallest factor for each image.
        distinct = {}
        for row in sorted(eligible, key=lambda row: row["factor"]):
            identity = row.get("program_sha256", ("factor", row["factor"]))
            distinct.setdefault(identity, row)
        objective = profile["objective"]
        best = min(
            distinct.values(),
            key=lambda row: (sorted(row[objective])[2], row["bytes"], row["factor"]),
        )
        factor, reason = best["factor"], "measured_profile"
    record = {
        "reduction_unroll": factor,
        "selection": reason,
        "program_size_limit_bytes": options.program_size_limit_bytes,
    }
    if profile is not None:
        record["tuning_profile_sha256"] = sha256(
            json.dumps(profile, sort_keys=True).encode()
        ).hexdigest()
    return factor, record
