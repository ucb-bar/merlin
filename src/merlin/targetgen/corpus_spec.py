"""Target-agnostic capsule-corpus builder.

ONE builder turns an abstract capsule *entry* (op + shapes-in-tiles + epilogue — the target-agnostic test
definition, declared per target in ``capsules/<target>/corpus_profile.yaml``) plus a *binding* DERIVED from
the target's descriptor (dtypes, tile dim, compare policy, instruction classes, oracle tiers) into a
concrete capsule dict + interface MLIR. It replaces the two forked per-target generators (one
integer, one float): the LOGIC here is shared and carries no target
name or dtype literal in its control flow; the per-target DATA (numeric datapath, which capsules, dtypes)
lives in the descriptor + the profile.

Golden VALUES are not computed here (the integer engine lives in :mod:`capsule_golden`; the float engine
needs the external ``specir`` refmodel, available only at generation time) — the driver
``merlin/contract/capsules/generate_corpus.py`` computes them and writes ``golden.yaml``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from merlin.targetgen.capsule_dram import dtype_bits

from .capsule_intent import _semantic_block as _semantic_block
from .column_sum_capsule import build_column_sum, column_sum_program
from .scalar_affine_capsule import build_scalar_affine, scalar_affine_program
from .conv_backward_spatial_capsule import build_conv_backward_spatial
from .movement_chain_capsule import build_movement_chain
from .conv_backward_capsule import build_conv_backward, conv_backward_program
from .prefix_sum_capsule import build_prefix_sum, prefix_sum_program
from .tensor_sub_capsule import build_tensor_sub, tensor_sub_program
from .window_sum_capsule import build_window_sum

# canonical dtype token -> (capsule.yaml spelling, MLIR spelling, is_integer). Keyed on the dtype, never
# on a target — a target selects its dtypes via its compute-unit contract.
# Element widths come from the format registry through `dtype_info`, not this
# spelling table. Sub-byte formats must retain their actual widths in address
# calculations.
_DTYPE = {
    "int8": ("i8", "i8", True),
    "i8": ("i8", "i8", True),
    "int32": ("i32", "i32", True),
    "i32": ("i32", "i32", True),
    "fp8_e4m3": ("fp8_e4m3", "f8E4M3FN", False),
    "fp8_e5m2": ("fp8_e5m2", "f8E5M2", False),
    # MX microscaling operand widths (block-scaled). ``mxfp*`` are the manifest tokens; ``fp*_e*m*`` the
    # canonical layout spellings — same code<->value map, so both resolve to the OCP MX MLIR type names.
    "mxfp8": ("mxfp8", "f8E4M3FN", False),
    "mxfp6": ("mxfp6", "f6E3M2FN", False),
    "mxfp4": ("mxfp4", "f4E2M1FN", False),
    "fp6_e3m2": ("fp6_e3m2", "f6E3M2FN", False),
    "fp4_e2m1": ("fp4_e2m1", "f4E2M1FN", False),
    "e8m0": ("e8m0", "f8E8M0FNU", False),
    "fp16": ("fp16", "f16", False),
    "f16": ("fp16", "f16", False),
    "bf16": ("bf16", "bf16", False),
    "f32": ("f32", "f32", False),
    "fp32": ("f32", "f32", False),  # alias: a contract may spell single precision "fp32"
}


def dtype_info(token: str) -> tuple[str, str, int | None, bool]:
    """(capsule spelling, MLIR spelling, byte width, is_integer) for a canonical dtype token.

    The width is DERIVED from ``merlin.common.quant_formats`` rather than declared here, so this module
    and the capsule DRAM address map cannot disagree about how large a tensor is. It is ``None`` for a
    sub-byte format (mxfp4, mxfp6), where bytes-per-element has no integer answer and rounding it up
    would over-stride a packed tensor -- size those whole-tensor via ``capsule_dram.tensor_nbytes``.
    """
    if token not in _DTYPE:
        raise KeyError(f"unknown dtype token {token!r} (extend corpus_spec._DTYPE)")
    capsule_spelling, mlir_spelling, integer = _DTYPE[token]
    bits = dtype_bits(capsule_spelling)
    return (capsule_spelling, mlir_spelling, bits // 8 if bits % 8 == 0 else None, integer)


@dataclass(frozen=True)
class CorpusBinding:
    """Per-target axes DERIVED from the descriptor (nothing hand-set per target)."""

    target: str
    tile_dim: int | None  # None when no input states an edge, and for source-only components
    operand_dtype: str  # canonical token, e.g. "int8" / "fp8_e4m3"
    accum_dtype: str  # canonical token, e.g. "i32" / "bf16"
    integer: bool  # numeric regime (drives compare policy + golden engine)
    tiers: list[str]  # required_oracle_tiers for this target
    compare: str  # "exact_int" | "tolerance_float"
    atol: float | None = None
    rtol: float | None = None
    scaling: str | None = None  # compute-unit SCALE_KIND (block_e8m0 -> the MX numeric regime) or None
    requant_output_dtype: str | None = None  # narrow output an acc_scale epilogue requants to (e.g. i8)
    # The round-half-up arithmetic shift the ABI's INTEGER ``requant`` epilogue stage applies. Declared
    # per target in the profile's ``datapath`` block (a capsule entry may override it); ``None`` means the
    # target has not declared one, and a capsule asking for the stage then FAILS TO BUILD rather than
    # inheriting a default. That is the point: three engines (golden, reference, simulator) each carry
    # their own fallback of 4, so an undeclared shift makes them agree with each other by coincidence
    # while the backend under test sees no shift at all and cannot know what to emit.
    requant_shift: int | None = None
    # Does the compute unit admit SUBNORMAL operands, or does it see zero where the operand's exponent
    # field is zero? A measured property of the datapath, declared per target in the profile's
    # ``datapath`` block; the float golden engine decodes operands the same way the hardware does.
    subnormal_operand_flush: bool = False
    # Oracle tiers that CANNOT corroborate a result for this target, each with the reason. A tier whose
    # model disagrees with the RTL about the machine itself (not about precision) grades a correct kernel
    # as wrong every time; running it anyway turns the ladder into noise. Declared per target in the
    # profile's ``datapath`` block, carried into every capsule, and honoured by the runner as an honest
    # ``skipped``/not_applicable — never as a pass.
    inapplicable_tiers: dict[str, str] = field(default_factory=dict)
    # Corpus-wide defaults for the per-capsule generalization-intent block (``must_accelerate``,
    # ``generalization_axis``, ``eligible``). Authorial, not derivable — declared once in the profile's
    # ``datapath.semantic_defaults`` so a target states its posture in one place instead of repeating it
    # on every entry; a capsule's own ``semantic:`` overrides it.
    semantic_defaults: dict = field(default_factory=dict)
    # Elements per E8M0 block scale, DERIVED from the manifest's declared scale group; None when the
    # target declares no block scaling, or declares it without a group. Never assumed -- a different
    # microscaling profile uses a different run length, and a guessed one silently mis-shapes the
    # scale operands.
    scale_block: int | None = None
    # instruction-class source: a callable (op, output_dtype, epilogue, movement) -> [class,...]
    classes_for: Callable[..., list[str]] = field(default=lambda **_: [])
    # Explicit data-only readout selection. None preserves legacy backend discovery;
    # an empty mapping is an explicit absence and must not discover another provider.
    readout_inputs: dict | None = None
    # No input states a tile edge, so only an entry that spells out every extent can be built.
    explicit_extents: bool = False

    def cap_dtype(self, token: str) -> str:
        return dtype_info(token)[0]

    def mlir_dtype(self, token: str) -> str:
        return dtype_info(token)[1]


# The OCP microscaling operand tokens: a value in one of these formats is a PAIR -- quantized elements
# plus a shared E8M0 exponent per fixed-length block of them -- so a capsule in one of these dtypes needs
# its scale streams declared as operands. One source of truth: the corpus generator routes an entry to the
# MX golden by the same predicate, so the dtypes that get an MX golden are exactly the ones that get
# scale operands.
BLOCK_SCALED_DTYPES = frozenset({"mxfp4", "mxfp6", "mxfp8"})


def is_block_scaled(token: str | None) -> bool:
    """Whether an operand dtype token is a block-scaled (microscaling) format."""
    return str(token or "") in BLOCK_SCALED_DTYPES


def _scale_block_elems(contract: dict) -> int | None:
    """Elements per E8M0 block scale, DERIVED from the target's manifest, or None.

    A block-scaled compute unit (``scaling: block_e8m0``) carries one shared exponent per fixed-length run
    of K elements. The run length is the target's OWN declared scale ``group`` -- searched for in the
    manifest rather than assumed, because a different microscaling profile uses a different one and a
    guessed length silently mis-shapes every scale operand.

    Returns None when the target declares no block-scaled unit, or declares one without a group. The
    caller then declares NO scale operands and the capsule keeps its present shape: fail closed, never a
    baked constant.
    """
    units = contract.get("compute_units") or []
    if not any(str((u or {}).get("scaling") or "").startswith("block") for u in units):
        return None

    def _group(o) -> int | None:
        """The first declared ``group`` at any depth -- the manifest names its MX interface block
        per target, so the group is found by KEY, not by a path spelled here."""
        if isinstance(o, dict):
            g = o.get("group")
            if isinstance(g, int) and g > 0:
                return g
            for v in o.values():
                found = _group(v)
                if found is not None:
                    return found
        elif isinstance(o, list):
            for v in o:
                found = _group(v)
                if found is not None:
                    return found
        return None

    return _group(contract)


def _structural_mesh_rows(facts: dict) -> int | None:
    """Read source-bound grid geometry without treating it as a compute array."""
    body = facts.get("facts") or {}
    observations = [
        o
        for o in body.get("structural_observations") or []
        if isinstance(o, dict) and o.get("kind") == "mesh_tile_grid"
    ]
    if not observations:
        return None
    consistency = facts.get("source_consistency") or {}
    fir_sha = (facts.get("inputs") or {}).get("fir_sha256")
    production = consistency.get("production") or {}
    if (
        consistency.get("status") != "verified"
        or not isinstance(fir_sha, str)
        or len(fir_sha) != 64
        or production.get("firrtl_sha256") != fir_sha
        or (body.get("source") or {}).get("fir_sha256") != fir_sha
    ):
        raise ValueError("structural mesh lacks a matching verified FIRRTL source")
    if len(observations) != 1:
        raise ValueError("structural mesh geometry is ambiguous")
    observation = observations[0]
    rows, cols, instances = (observation.get(k) for k in ("rows", "cols", "instances"))
    if (
        observation.get("source") != "selected_firrtl"
        or observation.get("firrtl_sha256") != fir_sha
        or any(type(v) is not int or v < 1 for v in (rows, cols, instances))
        or rows * cols != instances
    ):
        raise ValueError("structural mesh geometry does not match its selected FIRRTL")
    return rows


def _tile_dim(
    target: str,
    contract: dict,
    *,
    operand: str | None = None,
    facts: dict | None = None,
    software_spec: dict | None = None,
) -> int | None:
    """The edge capsule shapes are sized against: the fixed array's, else the one the software spec states.

    A unit without a fixed array (SIMT, vector) is blocked by a software choice, which only the software
    spec can supply (``software_tile_edge``). ``None`` when it states none: the edge is unknown."""
    edge = _hardware_tile_dim(target, contract, operand=operand, facts=facts)
    if edge is not None:
        return edge
    from merlin.targetgen.software_spec import software_tile_edge
    from merlin.targetgen.target_registry import load_software_spec

    return software_tile_edge(load_software_spec(target) if software_spec is None else software_spec)


def _hardware_tile_dim(
    target: str, contract: dict, *, operand: str | None = None, facts: dict | None = None
) -> int | None:
    """Tile dim for sizing capsule shapes. When the target has a FIXED HARDWARE mesh, it is DERIVED
    (``capabilities.mesh.rows`` / ``.tile.rows`` from the manifest, else the CIRCT ``arrays[mesh].rows``
    fact or a source-bound structural mesh observation) — so a 16x16 mesh's 16 comes from its RTL facts,
    never a literal. A target with NO fixed hardware
    mesh (a SIMT / vector target, whose matmul tiling is a SOFTWARE choice, not a
    hardware dimension) has nothing to derive and gets ``None``. Both derivation sources are keyed on ``target``."""
    # A matrix extension driven as INSTRUCTIONS has two different tile notions at once, and they are
    # different NUMBERS: the spatial array's own edge (the manifest's mesh/tile rows — 16 for the unit
    # this was measured on) and the LOGICAL tile a kernel addresses, which is VLMAX for the element width
    # (32 on the same hardware at VLEN 256). Sizing capsules against the array edge on the instruction
    # surface would bracket the wrong boundary — the tile-edge cases would sit mid-tile and prove nothing.
    # So a unit that declares which hardware CONFIG it is elaborated as gets its edge from that config's
    # own Scala, and a declared-but-underivable geometry raises instead of falling back to a mesh row.
    from merlin.common.quant_formats import get as quant_format

    units = contract.get("compute_units") or []
    if operand is not None:
        selected_format = quant_format(operand).name
        selected = [u for u in units if any(quant_format(dt).name == selected_format for dt in (u.get("dtypes") or []))]
        if units and not selected:
            raise ValueError(f"{target}: operand dtype {operand!r} is admitted by no compute unit")
    else:
        selected = units[:1]
    if selected and not any(u.get("kind") in {"systolic", "spatial"} for u in selected):
        return None
    unit, config = _declared_matrix_unit(contract), _declared_hardware_config(contract)
    if unit and config and facts is None:
        from merlin.targetgen.plugins import load_declared

        return int(load_declared(target, "matrix_lowering").geometry(unit=unit, config=config)[0])
    caps = contract.get("capabilities") or {}
    for geom in (caps.get("mesh") or {}, caps.get("tile") or {}):  # systolic mesh OR spatial tile
        if geom.get("rows"):
            return int(geom["rows"])
    selected_facts = None
    try:
        from merlin.targetgen.rtl.facts import load_facts

        selected_facts = load_facts(target) if facts is None else facts
        body = selected_facts.get("facts") or {}
        arrays = body.get("arrays") or []
        m = next((a for a in arrays if a.get("name") == "mesh"), {})
        if m.get("rows"):
            return int(m["rows"])
        # Spatial tile extractors publish a field bundle, not a systolic
        # arrays[] record. Keep the two fact shapes distinct.
        spatial_rows = (((body.get("fields") or {}).get("tile_dim") or {}).get("value") or {}).get("rows")
        if spatial_rows:
            return int(spatial_rows)
    except Exception:  # noqa: BLE001 — handled below according to the declared compute-unit kind
        pass
    if selected_facts is not None:
        structural_rows = _structural_mesh_rows(selected_facts)
        if structural_rows is not None:
            return structural_rows
    # A software tile is legitimate only when no unit selected by the operand
    # is fixed. A missing RTL array is missing evidence, not evidence for a
    # software one. This also covers single-unit
    # contracts whose geometry is intentionally absent from the authored contract.
    if any(u.get("kind") in {"systolic", "spatial"} for u in selected):
        raise ValueError(f"{target}: fixed compute unit has no derived tile geometry in its contract or RTL facts")
    return None


def _inapplicable_tiers(datapath: dict, required) -> dict[str, str]:
    """``{tier: reason}`` for the oracle tiers this target declares CANNOT corroborate a result.

    Each entry must carry a non-empty reason — a tier switched off without one is indistinguishable from
    a tier switched off because it was failing. A tier that is both REQUIRED and inapplicable is a
    contradiction in the declaration and raises rather than resolving silently either way."""
    raw = datapath.get("inapplicable_oracle_tiers") or {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"datapath.inapplicable_oracle_tiers must be a {{tier: reason}} mapping, got {type(raw).__name__}"
        )
    out: dict[str, str] = {}
    for tier, reason in raw.items():
        if not str(reason or "").strip():
            raise ValueError(
                f"inapplicable oracle tier {tier!r} declares no reason; a tier is only "
                f"skippable with the reason it cannot corroborate a result"
            )
        if tier in set(required or ()):
            raise ValueError(f"oracle tier {tier!r} is declared BOTH required and inapplicable")
        out[str(tier)] = str(reason).strip()
    return out


def derived_accumulator(contract: dict, operand: str, facts: dict | None = None) -> str | None:
    """The accumulate dtype the target itself states for ``operand``, or ``None`` when nothing does.

    Two sources, in order: the primary compute unit's declared ``accumulate`` matrix, then the RTL
    facts' ``datapaths`` (the ``input``/``accumulator`` pair a CIRCT extraction reports). The facts pair
    is used only when its input element format IS the operand's, so an integer accumulator is never
    attached to a floating operand because the unit also carries one. ``None`` is an answer: a caller
    that must not guess (a captured group stated as a capsule) refuses on it.
    """
    from merlin.common.quant_formats import get as quant_format

    cu = (contract.get("compute_units") or [{}])[0]
    for acc in cu.get("accumulate") or []:
        if acc.get("acc"):
            return str(acc["acc"])
    body = facts if isinstance(facts, dict) else {}
    body = body.get("facts") if isinstance(body.get("facts"), dict) else body
    rows = {str(row.get("name")): row for row in (body.get("datapaths") or []) if isinstance(row, dict)}
    source, accumulator = rows.get("input") or {}, rows.get("accumulator") or {}
    if not source.get("dtype") or not accumulator.get("dtype"):
        return None
    try:
        same = quant_format(str(source["dtype"])).name == quant_format(operand).name
    except (KeyError, ValueError):
        same = False
    return str(accumulator["dtype"]) if same else None


def _accum_dtype(contract: dict, operand: str, facts: dict | None = None) -> str:
    """Accumulate dtype the target states (:func:`derived_accumulator`), else the widening default for an
    integer operand (i32) — a family property (``widening_integer_accumulate``), not a target one."""
    stated = derived_accumulator(contract, operand, facts)
    if stated is not None:
        return stated
    return "i32" if dtype_info(operand)[3] else "f32"


def entry_binding(entry: dict, binding: CorpusBinding) -> tuple[str, CorpusBinding]:
    """Route an entry to its numeric regime and return the per-entry binding (operand/accum overridden).

    ``int`` (integer mesh), ``specir`` (fp8), ``mx`` (microscaling block-scaled FP), ``simt`` (IEEE
    fp16/bf16/f32), routed purely by the entry's operand dtype token -- no target name. One definition,
    used by the Phase 0 writer and by every caller that states a single entry as a capsule, so a group
    asked of a package and the capsule that certifies it are built under the same binding.
    """
    import dataclasses

    tok = entry.get("operand_dtype") or binding.operand_dtype
    regime = regime_for_dtype(tok)
    acc = {"mx": "bf16", "simt": "f32"}.get(regime, binding.accum_dtype)
    if regime == "int" and not dtype_info(acc)[3]:
        # The binding describes another unit's datapath: an integer operand never accumulates in a float.
        acc = _accum_dtype({}, tok)
    eb = dataclasses.replace(
        binding,
        operand_dtype=tok,
        accum_dtype=acc,
        integer=(regime == "int"),
        compare=("exact_int" if regime == "int" else "tolerance_float"),
    )
    if eb.explicit_extents and _is_edge_free(entry, eb):
        eb = dataclasses.replace(eb, tile_dim=1)
    return regime, eb


def _is_edge_free(entry: dict, binding: CorpusBinding) -> bool:
    """Whether ``entry`` states every extent itself: two different edges then build the same capsule."""
    import dataclasses

    builder = BUILDERS.get(entry.get("op", "matmul"))
    if builder is None or entry.get("op") == "component_program":
        return False
    try:
        first, second = (builder(entry, dataclasses.replace(binding, tile_dim=edge)) for edge in (2, 3))
    except (TypeError, ValueError):
        return False
    return first == second


def _declared_hardware_config(contract: dict) -> str | None:
    """The elaborated hardware configuration a compute unit declares (a config class in the unit's own
    generator). Which config a target IS is a statement about the hardware being targeted, not a fact to
    derive; what it IMPLIES — tile edge, operand alignment — is derived from that config's declaration."""
    for cu in contract.get("compute_units") or []:
        cfg = cu.get("hardware_config")
        if cfg:
            return str(cfg)
    return None


def _declared_matrix_unit(contract: dict) -> str | None:
    """The ``matrix_unit`` a compute unit declares, if any — the name of a block in ``matrix_units.yaml``.

    Declared per compute unit rather than per target because a target can carry both a matrix extension
    and something else, and it is the UNIT that has the encodings.
    """
    for cu in contract.get("compute_units") or []:
        name = cu.get("matrix_unit")
        if name:
            return str(name)
    return None


def _classes_source(te, contract: dict, *, taxonomy: dict | None = None) -> Callable[..., list[str]]:
    """The instruction-class deriver for a matmul-family op. Two regimes, chosen by what the target ships:
    a self-hosted-ISA target (an ``isa_definition.py`` is present) derives its classes from the taxonomy;
    a RoCC/command target derives the RoCC semantic classes from its ``encoding`` map. Never hardcoded."""
    # Explicit effect declarations avoid provider discovery and legacy issue schedules.
    enc = contract.get("encoding") or {}
    if "corpus_required_classes" in enc or "class_family" in enc:
        from merlin.targetgen.corpus_effect_classes import source

        return source(enc)

    from merlin.targetgen import isa_taxonomy as IT

    from .corpus_instruction_roles import selected_classes

    explicit_roles = selected_classes(contract)
    if explicit_roles is not None:
        return explicit_roles

    # A compute unit may declare that it IS a matrix extension whose encodings are derived by the
    # matrix-unit reader (``matrix_units.yaml``). That surface ships no isa_definition.py and no RoCC
    # ``encoding`` map, so both regimes below saw nothing and the class list came out empty — the state in
    # which a coverage expectation is satisfied by emitting no instructions at all. Checked FIRST and
    # allowed to raise: a declared unit whose classes cannot be derived must stop corpus generation, not
    # quietly produce an unfalsifiable corpus.
    unit = _declared_matrix_unit(contract)
    if unit and taxonomy is None:
        return IT.matrix_unit_classes_for(unit, support_target=te.target)
    if taxonomy is None:
        try:
            tax = IT.derive_isa_taxonomy(te)
        except Exception:  # noqa: BLE001
            tax = {}
    else:
        tax = taxonomy
    if tax.get("by_class"):

        def _from_taxonomy(*, op="matmul", output_dtype=None, epilogue=(), movement=False):
            return IT.required_classes_for_op(
                tax, op=op, output_dtype=output_dtype, epilogue=tuple(epilogue), movement=movement
            )

        return _from_taxonomy
    # A self-hosted ISA with missing model tooling is not a command-ISA target.
    # In particular, an unknown taxonomy must not be misdiagnosed as a missing
    # RoCC issue order or silently generate capsules with no required classes.
    if "self_hosted_isa" in (contract.get("features") or ()) or any(
        str(header).endswith("isa_definition.py") for header in (getattr(te, "isa_headers", ()) or ())
    ):
        IT.require_taxonomy(tax, f"target {getattr(te, 'target', '?')!r}", needs="Phase 0 instruction-class derivation")
    # Command target: its OWN contract declares the corpus obligation and issue order. A common
    # transport says nothing about whether this machine is weight-stationary, has configuration
    # instructions, or even names its work as a load/compute/store sequence. Do not infer a
    # device's requirements from a shared literal or silently remove undeclared classes.
    enc = contract.get("encoding") or {}
    sem_vals = set((enc.get("semantic_class") or {}).values())
    sub_vals = set((enc.get("config_subtype") or {}).values())
    pool = sem_vals | sub_vals
    sequence = enc.get("corpus_issue_order")
    if not isinstance(sequence, list) or not sequence or any(not isinstance(c, str) or not c for c in sequence):
        raise ValueError("command target must declare non-empty encoding.corpus_issue_order")
    if len(sequence) != len(set(sequence)):
        raise ValueError("encoding.corpus_issue_order contains duplicate instruction classes")
    missing = set(sequence) - pool
    if missing:
        raise ValueError(f"encoding.corpus_issue_order names undeclared instruction classes: {sorted(missing)}")
    classes = list(sequence)
    # A class the target scopes to EPILOGUE STAGES is owed only by a capsule carrying one of them (an
    # accumulator-seed load by a contraction whose readout adds a bias). Which class and which stages are
    # the target's own declaration; nothing here names either.
    scoped = enc.get("stage_scoped_classes") or {}
    if not isinstance(scoped, dict) or any(
        not isinstance(stages, list) or not stages or any(not isinstance(s, str) or not s for s in stages)
        for stages in scoped.values()
    ):
        raise ValueError("encoding.stage_scoped_classes must map classes to non-empty lists of stage names")
    unordered = set(scoped) - set(classes)
    if unordered:
        raise ValueError(f"encoding.stage_scoped_classes names classes outside corpus_issue_order: {sorted(unordered)}")
    scoped = {cls: frozenset(stages) for cls, stages in scoped.items()}
    from .rtl_checks_generic import protocol_from_contract

    protocol = protocol_from_contract(contract)
    compute_setup = protocol.classes("config_compute") if protocol is not None else frozenset()

    def _from_encoding(*, op="matmul", output_dtype=None, epilogue=(), movement=False):
        # ⚠️ NOT `list(classes)` unconditionally. This deriver was written for the matmul family and is
        # reached for EVERY op on a RoCC target, so it used to answer the weight-stationary systolic
        # sequence for a pure data copy: measured, six tracked capsules (two of them HIDDEN) required
        # PRELOAD + COMPUTE_PRELOADED of a `movement` capsule that performs no arithmetic at all. That is
        # the fabricated requirement `isa_taxonomy.required_role_slots` fails closed to avoid, in the
        # direction running the capsule cannot catch: a backend that correctly moves the tile and issues
        # no multiply is marked non-conformant. `build_movement` even passes `movement=True` for exactly
        # this reason -- the argument was accepted and discarded.
        #
        # Which classes belong to the contraction is READ from the shared class vocabulary
        # (`semantic_families._ISA_CLASS_FAMILY`, whose whole job is this mapping) rather than named
        # here. A class that table does not recognise -- CONFIG*/FLUSH plumbing, or a spelling it has
        # not learned -- is KEPT: dropping what we cannot classify is the silent-drop this repo's
        # parsing rule forbids.
        from merlin.targetgen import semantic_families as _sf

        prims = _sf.primitives_of(_sf.from_op(op) or "")
        carried = {str(stage) for stage in epilogue or ()}
        owed = [c for c in classes if c not in scoped or scoped[c] & carried]
        if movement or (prims and "contraction" not in prims):
            # The array's own configuration has no effect on a program that never runs the array.
            return [c for c in owed if _sf.from_isa_class(c) != "contraction" and c not in compute_setup]
        return owed

    return _from_encoding


#: Keys of the profile's ``datapath`` block that are CORPUS-AUTHORING choices, not facts about how the
#: hardware computes. The block mixes the two, and only the second kind may be handed to a caller that did
#: not ask for it: ``required_oracle_tiers`` is which tiers the graded corpus demands (a tile certification
#: wants the tiers that actually resolve, which is the fallback), ``semantic_defaults`` is the corpus's
#: ``must_accelerate`` posture, and ``requant_output_dtype`` is a per-op epilogue handoff the caller passes
#: when its own chain needs one. ``inapplicable_tiers`` goes with ``required_oracle_tiers`` because the two
#: are a MATCHED PAIR -- :func:`_inapplicable_tiers` fails closed when a tier is both required and
#: inapplicable, so taking one without the other is incoherent by construction (atlas declares L2
#: inapplicable, and L2 is in the tiers that actually resolve). Held back as a DENYLIST, so a numeric
#: datapath fact added to the profile later reaches every consumer by default -- which is the failure this
#: whole change is about.
_DATAPATH_AUTHORING_KEYS = frozenset(
    {"required_oracle_tiers", "inapplicable_oracle_tiers", "semantic_defaults", "requant_output_dtype", "requant_shift"}
)


def profile_datapath(profile: dict, *, numeric_only: bool = False) -> dict:
    """Project an explicitly loaded author's profile without discovering or reading files.

    ``numeric_only`` drops corpus-generation controls, preserving the entire declared numerical
    regime (including subnormal handling and comparison tolerances). These are author-declared
    assumptions, not hardware-verified facts. Loading the public recipe and binding its provenance
    belongs to the experiment edge; private sidecars are never needed for this projection.
    """
    if not isinstance(profile, dict):
        raise TypeError("profile_datapath requires an explicitly loaded profile mapping, not a target name")
    block = dict(profile.get("datapath") or {})
    if numeric_only:
        for key in _DATAPATH_AUTHORING_KEYS:
            block.pop(key, None)
    return block


def derive_binding(
    te,
    datapath: dict,
    *,
    contract: dict | None = None,
    facts: dict | None = None,
    taxonomy: dict | None = None,
    software_spec: dict | None = None,
    defer_classes: bool = False,
) -> CorpusBinding:
    """Derive the per-target binding from the descriptor + the profile's ``datapath`` block (compare +
    tolerances + optional requant-output dtype — the numeric contract the manifest does not yet carry)."""
    from merlin.targetgen.oracle_policy import inferred_oracle_tiers
    from merlin.targetgen.target_experiment import load_capability_manifest

    c = load_capability_manifest(te.target).contract if contract is None else contract
    cu = (c.get("compute_units") or [{}])[0]
    # The profile may pin the DEFAULT operand/accumulate dtypes (a target with several compute units — e.g.
    # a SIMT cluster with a contained MX PE — needs the profile to say which regime a capsule set drives);
    # both fall back to the primary compute unit's declared datapath, never a target literal.
    declared_dtypes = [dt for unit in (c.get("compute_units") or []) for dt in (unit.get("dtypes") or [])]
    if not declared_dtypes:
        raise ValueError(f"{te.target}: no compute-unit operand dtypes declared; cannot derive a corpus binding")
    operand = datapath.get("operand_dtype") or (cu.get("dtypes") or [None])[0]
    if operand is None:
        raise ValueError(f"{te.target}: primary compute unit has no operand dtype; select an admitted datapath")
    from merlin.common.quant_formats import get as quant_format

    if quant_format(operand).name not in {quant_format(dt).name for dt in declared_dtypes}:
        raise ValueError(f"{te.target}: corpus operand dtype {operand!r} is not admitted by any compute unit")
    accum = datapath.get("accum_dtype") or _accum_dtype(c, operand, facts)
    integer = dtype_info(accum)[3]
    scaling = datapath.get("scaling") or cu.get("scaling")
    tiers = datapath.get("required_oracle_tiers") or sorted(inferred_oracle_tiers(te.target, te.sim_via))
    readout_inputs = None
    if (c.get("runner") or {}).get("backend") == "chipyard_rocc":
        from merlin.runtime.backends.chipyard_rocc import readout_metadata

        readout_inputs = readout_metadata(c)
    tile = _tile_dim(te.target, c, operand=operand, facts=facts, software_spec=software_spec)
    return CorpusBinding(
        target=te.target,
        tile_dim=tile,
        explicit_extents=tile is None,
        operand_dtype=operand,
        accum_dtype=accum,
        integer=integer,
        tiers=list(tiers),
        compare=datapath.get("compare", "exact_int" if integer else "tolerance_float"),
        atol=datapath.get("atol"),
        rtol=datapath.get("rtol"),
        scaling=(scaling if scaling and scaling != "none" else None),
        scale_block=_scale_block_elems(c),
        requant_output_dtype=datapath.get("requant_output_dtype"),
        requant_shift=(None if datapath.get("requant_shift") is None else int(datapath["requant_shift"])),
        subnormal_operand_flush=bool(datapath.get("subnormal_operand_flush", False)),
        inapplicable_tiers=_inapplicable_tiers(datapath, tiers),
        semantic_defaults=dict(datapath.get("semantic_defaults") or {}),
        classes_for=(lambda **kw: _classes_source(te, c, taxonomy=taxonomy)(**kw))
        if defer_classes
        else _classes_source(te, c, taxonomy=taxonomy),
        readout_inputs=readout_inputs,
    )


# ---------------------------------------------------------------------------------------------------
# capsule builders — one per op shape; each takes the abstract entry + binding and returns the capsule
# dict + interface MLIR. Shapes are given in TILE units in the profile and scaled by binding.tile_dim.
# ---------------------------------------------------------------------------------------------------


def regime_for_dtype(token: str) -> str:
    """The numeric regime a dtype token routes to: ``int`` | ``specir`` | ``mx`` | ``simt``.

    Routed purely by the token -- no target name anywhere in it. Lifted here from the generator so the
    SYNTHESIZER can ask the same question the WRITER will answer with: an op with no direct-MLIR builder
    can only be written by the PyTorch path, and that path is float-only, so a synthesizer that could not
    see the regime emitted entries nothing could write.
    """
    from merlin.runtime.fp8_formats import canonical_float

    if is_block_scaled(token):
        return "mx"
    try:
        canon = canonical_float(token)
    except KeyError:
        canon = None
    if canon in ("fp8_e4m3", "fp8_e5m2"):
        return "specir"
    if canon in ("fp16", "bf16", "f32"):
        return "simt"
    return "int"


def shape_quantum(token: str, *, tile_dim: int | None, scale_block: int | None) -> dict:
    """The SHAPE GRANULARITY this dtype's datapath imposes: ``{"row": int, "reduction": int}``.

    A dtype is not only a value encoding; on a block-scaled datapath it is also a constraint on which
    extents can exist AT ALL. Two independent granularities, each derived, neither guessed:

    * ``reduction`` -- one E8M0 exponent covers a whole run of ``scale_block`` contraction elements, and
      that run length is the TARGET'S OWN declared scale group (``_scale_block_elems``). A K with a
      remainder emits a scale stream covering fewer elements than the operand codes do, and the shortfall
      is silent, so the golden refuses it. The reduction also walks the array edge, hence the lcm.
    * ``row`` -- sub-byte codes are stored two per byte (the packer nibble-packs fp4 AND the LUT-indexed
      fp6 alike), so the datapath addresses rows in PAIRS and its row tile is twice the array edge. At a
      smaller row extent the reference computes zero tiles and returns an all-zero result, which is a
      golden any broken kernel matches.

    Returns ``{"row": 1, "reduction": 1}`` -- no constraint -- for a dtype whose regime imposes none, and
    fails closed (a granularity of 1) rather than inventing one when the target declares no scale group
    or no tile edge. The caller is `conformance.required_cells` (which alignment classes can exist) and
    `corpus_synth.extents_for` (what shape to give the ones that can).
    """
    free = {"row": 1, "reduction": 1}
    if regime_for_dtype(token) != "mx":
        return free
    if not scale_block or int(scale_block) <= 0:
        # THE MANIFEST NOT SAYING IS NOT THE SAME AS THERE BEING NO GROUP. A target can declare a
        # block-scaled unit and no group anywhere (measured: one does), and treating that as "no
        # granularity" required three alignment classes per MX dtype and produced eight capsules the
        # golden refuses on sight. The second source is the reference the golden itself enforces.
        from merlin.targetgen import mx_oracle as _mo

        scale_block = _mo.block_group()
    if not tile_dim or int(tile_dim) <= 0 or not scale_block or int(scale_block) <= 0:
        return free  # nothing derivable -> claim no constraint
    from merlin.runtime.fp8_formats import canonical_float, storage_bits

    try:
        bits = int(storage_bits(canonical_float(token)))
    except KeyError:
        return free
    edge = int(tile_dim)
    per_byte = 2 if bits < 8 else 1  # the packer's own nibble pairing
    return {"row": edge * per_byte, "reduction": _lcm(int(scale_block), edge)}


def _lcm(a: int, b: int) -> int:
    import math

    return abs(a * b) // math.gcd(a, b) if a and b else max(a, b, 1)


def _numeric_policy(binding: CorpusBinding, output_dtype: str, acc_scale: float | None) -> dict:
    np_: dict[str, Any] = {"compare": binding.compare, "dtype": binding.cap_dtype(output_dtype)}
    if not binding.integer:
        if binding.atol is not None:
            np_["atol"] = binding.atol
        if binding.rtol is not None:
            np_["rtol"] = binding.rtol
    if acc_scale is not None:
        np_["acc_scale"] = acc_scale
    return np_


#: The epilogue stages that COMMIT THE ACCUMULATOR BACK TO A NARROW WIDTH. ``acc_scale`` scales the i32
#: accumulator by a float and reads it out; ``requant`` shifts it right (round-half-up). Different
#: arithmetic, one structural consequence -- the committed dtype is the target's declared
#: ``requant_output_dtype``, not the accumulator's -- so they are named together rather than tested for
#: one at a time.
REQUANTIZING_STAGES: tuple[str, ...] = ("acc_scale", "requant")

#: The epilogue stages the capsule BUILDERS in this module can actually carry onto a contraction. Not a
#: guess about hardware and not the ABI vocabulary (:data:`merlin.runtime.commandbuffer.EPILOGUE_STAGES`
#: is that, and is wider): it is the writer's vocabulary, and a stage outside it could be required by a
#: target's conformance spec and then never written into a capsule.
#:
#: ONE DEFINITION, read by both consumers. It used to be two hand-kept copies -- one in
#: ``conformance._epilogue_axis`` (which decides WHICH stages a target is required to fuse) and one in
#: ``corpus_synth._fused_carrier`` (which decides which stage carries a fused-only family) -- each
#: annotated "mirrors the other". They drifted in the way two copies do: ``requant`` was in the ABI, in
#: the schema, in all three engines and in the interface verifier, and in neither of these tuples, so the
#: one epilogue stage an external campaign actually found dropped was the one no capsule could demand.
BUILDER_EPILOGUE_STAGES: tuple[str, ...] = ("relu", "acc_scale", "bias_add", "maxpool", "requant")


def requant_shift_for(entry: dict, binding: CorpusBinding, epilogue: list[str], *, op: str) -> int | None:
    """The integer ``requant`` shift a capsule DECLARES, or ``None`` when it has no requant stage.

    FAIL CLOSED IN BOTH DIRECTIONS, for the same reason :func:`_pool_epilogue` does.

    * A ``requant`` stage with no declared shift raises. It would not have raised anywhere downstream:
      the golden engine, the reference and the simulator each carry their OWN fallback of 4, so the
      capsule's golden and the value the reference computes from the backend's command buffer would
      agree -- with each other, by coincidence -- while the backend under test was handed a stage whose
      one parameter nobody told it. The capsule passes, and it passes for the wrong reason.
    * A declared shift with no stage raises. A parameter read by nothing is the same silent-wrong-answer
      shape pointing the other way: the capsule looks like it requants and commits the raw accumulator.

    The value is the ENTRY's when it declares one, else the target's own ``datapath.requant_shift``. One
    declared number reaches the golden (via the capsule's operation attributes) and the reference (via
    the emitted interface, hence the backend's commit) -- never two defaults that happen to match.
    """
    declared = entry.get("requant_shift")
    staged = "requant" in epilogue
    if not staged:
        if declared is not None:
            raise ValueError(
                f"{op}: {entry.get('name', op)!r} declares requant_shift={declared!r} but its epilogue "
                f"{list(epilogue)} has no 'requant' stage. The shift would be read by nothing and the "
                f"capsule would commit the raw accumulator while looking like it requantized"
            )
        return None
    shift = declared if declared is not None else binding.requant_shift
    if shift is None:
        raise ValueError(
            f"{op}: {entry.get('name', op)!r} declares a 'requant' epilogue stage but neither the entry "
            f"nor target {binding.target!r}'s datapath declares requant_shift. The stage is NOT given a "
            f"default here: the golden, the reference and the simulator each fall back to their own "
            f"shift, so an undeclared one makes them agree with each other while the backend under test "
            f"is handed a stage with no parameter -- a pass earned by coincidence"
        )
    return int(shift)


def _readout_selectors(binding: CorpusBinding):
    """The target's declared readouts, or ``None`` when it describes none (UNKNOWN, never 'anything goes')."""
    from merlin.targetgen.readout_facet import ReadoutSupportError, epilogue_readouts, validated_readouts

    if binding.readout_inputs is not None:
        return validated_readouts(binding.readout_inputs.get("readouts")) or None

    try:
        return epilogue_readouts(binding.target) or None
    except ReadoutSupportError:
        raise  # selected support owes readout facts and cannot serve them: refuse, never "unknown"
    except Exception:  # noqa: BLE001 -- an unreadable declaration evidences nothing
        return None


def _readout_routes(binding: CorpusBinding):
    from merlin.targetgen.readout_facet import epilogue_stage_routes, validated_stage_routes

    if binding.readout_inputs is not None:
        return validated_stage_routes(binding.readout_inputs.get("stage_routes"))
    return epilogue_stage_routes(binding.target)


def _readout_selector_for(
    binding: CorpusBinding, epilogue: list[str], *, available_operand_roles: frozenset[str] = frozenset()
) -> str | None:
    """The dtype a fused contraction must commit at, from readout and scoped stage routes.

    ``None`` when the target declares no readouts: the caller then falls back to the stage heuristics
    below, which is the pre-existing behaviour for a target that has described nothing, and the same
    UNKNOWN posture the grade-time check takes.

    RAISES when the target DOES declare readouts and no application path applies every stage. That capsule would
    declare a computation this hardware cannot perform, and writing it anyway is exactly how twelve
    such capsules reached a graded corpus and were then refused one at a time, hours into an agent run,
    by a check that had the declaration available the whole time. Generation is where this is cheap to
    find out.
    """
    from merlin.verify.epilogue_applicability import selectors_applying

    readouts = _readout_selectors(binding)
    if not readouts:
        return None
    routes = tuple(route for route in _readout_routes(binding) if route.operand_role in available_operand_roles)
    applying = selectors_applying(readouts, epilogue, routes=routes, composition="contraction")
    if applying:
        return applying[0]
    raise ValueError(
        f"{binding.target!r} declares no readout or contraction route that applies "
        f"the epilogue {sorted(set(epilogue))}: "
        + "; ".join(f"{r.selector!r} applies {sorted(r.applies)}" for r in readouts)
        + f". A capsule fusing {sorted(set(epilogue))} onto this target would declare a computation its "
        "hardware does not perform, so it is NOT written. Either the stage is not fusable here (drop it "
        "from the conformance spec's epilogue axis, or carry it as a host stage) or the backend's "
        "readout/route declarations under-declare what the hardware does."
    )


def _resolve_output_dtype(
    binding: CorpusBinding,
    epilogue: list[str],
    entry: dict | None = None,
    *,
    available_operand_roles: frozenset[str] = frozenset(),
) -> str:
    """Output dtype: the entry's own declaration if it makes one, else the accumulate dtype, unless a
    REQUANTIZING epilogue narrows the accumulator (the target declares that narrow dtype in its datapath
    as ``requant_output_dtype``, e.g. i8 for an integer mesh).

    BOTH requantizing stages narrow, and reading only one of them was a real gap. ``acc_scale`` (the
    float readout multiply) and ``requant`` (the integer round-half-up shift) are two spellings of the
    same handoff -- commit the wide accumulator back to the operand's narrow width -- and only
    ``acc_scale`` was consulted here. A capsule declaring the integer stage therefore committed an i32
    output: it declared the WIDE dtype for the one stage whose whole job is to narrow, so the property
    under test was absent from the capsule that was supposed to test it, and a backend that dropped the
    narrowing would have matched the declaration exactly.

    **An entry's declaration wins, and that ordering is the fix for a real defect.** This function used
    to read only the epilogue, so a profile entry that explicitly declared ``output_dtype: i8`` had the
    declaration silently discarded and got the accumulator width instead. Nothing failed at generation
    time -- a well-formed capsule came out, just not the one the entry asked for. It surfaced only
    downstream, when `2f06e353` first regenerated the three hand-authored gemmini pooling capsules from
    their profile entries and turned every one of them from ``i8`` to ``i32``: the backend refuses a
    native max-pool that is not an i8 store (pooling runs in the store DMA at the input width, not over
    the full-width accumulator container), so the capsules became uncompilable and 16 tests went red.

    Only the requantizing stages have a derivable answer here -- the target *declares* its requant
    output width.
    Every other reason a commit narrows is a property of the capsule, which is why the entry has to be
    able to say so, and why a declaration it makes must not be second-guessed. Unknown tokens raise
    (``dtype_info``) rather than falling back, so a typo is a generation failure and not another
    silently substituted default.
    """
    declared = (entry or {}).get("output_dtype")
    if (entry or {}).get("outcome") == "refuse":
        # A MUST-REFUSE capsule states, on purpose, a computation no readout performs: that is what it
        # tests (merlin.targetgen.expected_refusal). The readout check below, which keeps every other
        # capsule honest, is exactly the fact it relies on, so it is not applied; the committed width is
        # the entry's own, else the requantized width the stages would narrow to.
        if declared:
            dtype_info(str(declared))
            return str(declared)
        if binding.requant_output_dtype and any(st in epilogue for st in REQUANTIZING_STAGES):
            return binding.requant_output_dtype
        return binding.accum_dtype
    if declared:
        dtype_info(str(declared))  # raises on an unknown token -- fail closed, never fall back
        # AN AUTHOR MAY CHOOSE THE WIDTH; NOBODY MAY CHOOSE ONE THE HARDWARE CANNOT HONOUR. The
        # declaration still wins over the derivation below -- that ordering fixed a real defect where an
        # explicit i8 was silently replaced by the accumulator width -- but a declared width at which no
        # readout applies the declared stages is not a preference, it is an error, and it is only
        # discoverable here. MEASURED: two model-derived capsules carried `bias_add` at i32 from their
        # capture and reached a graded corpus, where the grade-time readout check refused them.
        if epilogue:
            _selectors = _readout_selectors(binding)
            if _selectors is not None:
                from merlin.verify.epilogue_applicability import selectors_applying

                routes = tuple(
                    route for route in _readout_routes(binding) if route.operand_role in available_operand_roles
                )
                _ok = selectors_applying(
                    _selectors,
                    epilogue,
                    routes=routes,
                    composition="contraction",
                )
                if str(declared) not in _ok:
                    raise ValueError(
                        f"{(entry or {}).get('name', '?')!r} declares output_dtype {str(declared)!r} with "
                        f"epilogue {sorted(set(epilogue))}, but on {binding.target!r} no readout applies "
                        f"those stages at that width (readouts applying them: {list(_ok) or 'none'}). The "
                        f"capsule would declare a computation this hardware does not perform."
                    )
        return str(declared)
    # DERIVED, not guessed: the target declares which readout applies which stages, and the selector IS
    # the committed dtype. The stage heuristics below predate that declaration and only ever covered the
    # stages someone had thought of -- `relu` was in none of them, so a capsule fusing an activation
    # committed the raw accumulator width and declared a program the hardware cannot run.
    if epilogue:
        selector = _readout_selector_for(binding, epilogue, available_operand_roles=available_operand_roles)
        if selector is not None:
            dtype_info(selector)  # same fail-closed check an entry's own declaration gets
            return selector
    if binding.requant_output_dtype and any(st in epilogue for st in REQUANTIZING_STAGES):
        return binding.requant_output_dtype
    if "maxpool" in epilogue:
        # A fused max-pool is not an accumulator-side stage: it runs in the STORE DMA, which reads the
        # target's own operand width (the RTL's `inputType`), not the full-width accumulator container.
        # So the committed dtype is the operand dtype, derived from the descriptor rather than named
        # here. This is what the three hand-authored pooling entries were saying with their explicit
        # `output_dtype: i8`, and deriving it means the SYNTHESIZED pooling capsule -- which declares no
        # dtype and cannot, since the axis that builds it knows nothing about a store path -- gets the
        # same answer instead of an accumulator-width commit the backend refuses to compile.
        return binding.operand_dtype
    return binding.accum_dtype


def _default_modes(binding: CorpusBinding, output_dtype: str, epilogue: list[str]) -> dict:
    """The mode flags a capsule gets when its profile entry declares none: relu/acc_scale from the
    epilogue (+ the integer-narrow-output flag for an integer target). An entry MAY instead declare
    ``modes`` verbatim (e.g. ``{k_accumulate: true}``), which is used as-is."""
    modes = {"relu": "relu" in epilogue, "acc_scale": "acc_scale" in epilogue}
    if binding.integer:
        modes["i8"] = binding.cap_dtype(output_dtype) == "i8"
    return modes


def _pool_epilogue(entry: dict, *, rows: int, in_dims: tuple[int, int] | None, op: str) -> tuple[dict[str, Any], int]:
    """``(pool-geometry attributes, the row count the op commits)`` for a ``maxpool`` epilogue.

    Pooling on this class of target is FUSED onto the store path -- the store config carries
    ``pool_size``/``pool_stride``/``pool_out_dim``/``porows``/``pocols``/``orows``/``ocols``/``upad``/
    ``lpad`` and the mvout writes the pooled window -- so a standalone pooling capsule is not the
    honest capsule for it (the eligibility oracle refuses one as a false fallback). The geometry
    therefore rides on the fused op's own attributes, in the ABI's own vocabulary.

    ``in_dims`` is the spatial extent the committed ROWS unflatten to. A conv2d DERIVES it (it is the
    conv's own ``Ho x Wo``); a contraction has no spatial extent of its own, so its entry must DECLARE
    ``pool_in_dims`` -- 25 rows is 5x5 or 25x1 and nothing else in the capsule says which. There is no
    default for the window either: a pool size or stride this generator picked would be a target fact
    invented in library code, and every engine downstream would then be grading a window nobody chose.

    Declaring a ``pool_*`` knob WITHOUT the stage also raises. A parameter that is read by nothing is
    the same silent-wrong-answer shape as a stage applied by nobody, just pointing the other way.
    """
    from merlin.runtime.tensor import pool_out_dims

    stages = [str(x) for x in (entry.get("epilogue") or [])]
    declared = sorted(k for k in entry if k.startswith("pool_"))
    if "maxpool" not in stages:
        if declared:
            raise ValueError(
                f"{entry.get('name', op)}: declares {declared} but no 'maxpool' epilogue stage; the "
                f"pool geometry would be carried into the capsule and read by nothing"
            )
        return {}, rows
    if in_dims is None:
        want = entry.get("pool_in_dims")
        if not isinstance(want, (list, tuple)) or len(want) != 2:
            raise ValueError(
                f"{entry.get('name', op)}: a 'maxpool' epilogue on {op} needs pool_in_dims = [H, W] "
                f"(the extent the {rows} committed rows unflatten to); got {want!r}"
            )
        in_dims = (int(want[0]), int(want[1]))
    elif entry.get("pool_in_dims") is not None:
        raise ValueError(
            f"{entry.get('name', op)}: pool_in_dims is DERIVED for {op} (it is the op's own output "
            f"extent {list(in_dims)}); declaring it invites the two to disagree"
        )
    size, stride = entry.get("pool_size"), entry.get("pool_stride")
    for key, val in (("pool_size", size), ("pool_stride", stride)):
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            raise ValueError(
                f"{entry.get('name', op)}: a 'maxpool' epilogue needs {key} = [h, w]; got {val!r}. "
                f"There is no default -- the window is a property of the workload, not of this builder"
            )
    padding = list(entry.get("pool_padding", [0, 0, 0, 0]))
    if len(padding) != 4:
        raise ValueError(f"{entry.get('name', op)}: pool_padding must be [top, left, bottom, right]; got {padding!r}")
    attrs: dict[str, Any] = {
        "pool_in_dims": [int(in_dims[0]), int(in_dims[1])],
        "pool_size": [int(x) for x in size],
        "pool_stride": [int(x) for x in stride],
        "pool_padding": [int(x) for x in padding],
    }
    if entry.get("pool_pad_value") is not None:
        attrs["pool_pad_value"] = int(entry["pool_pad_value"])
    plane = in_dims[0] * in_dims[1]
    if plane <= 0 or rows % plane:
        raise ValueError(
            f"{entry.get('name', op)}: {rows} committed rows are not a whole number of "
            f"{in_dims[0]}x{in_dims[1]} planes, so pool_in_dims does not describe this operation"
        )
    Ho, Wo = pool_out_dims(in_dims[0], in_dims[1], attrs["pool_size"], attrs["pool_stride"], attrs["pool_padding"])
    if Ho < 1 or Wo < 1:
        raise ValueError(
            f"{entry.get('name', op)}: window {attrs['pool_size']} stride {attrs['pool_stride']} "
            f"padding {attrs['pool_padding']} leaves no output position over "
            f"{in_dims[0]}x{in_dims[1]}"
        )
    return attrs, (rows // plane) * Ho * Wo


def _pool_mlir_attrs(pool_attrs: dict[str, Any]) -> str:
    """Render pool geometry as interface-grammar attribute text (``, pool_size = [2, 2]`` ...).

    Integer LISTS, unquoted: the grammar's attribute parser reads ``[2, 2]`` back as ints and ``["2",
    "2"]`` back as strings, and a geometry that arrived as strings would fail arity/typing checks far
    from here with a message about the window rather than about the spelling.
    """
    out = ""
    for k, v in pool_attrs.items():
        if isinstance(v, list):
            out += f", {k} = [{', '.join(str(int(x)) for x in v)}]"
        else:
            out += f", {k} = {int(v)} : i64"
    return out


def _matmul_inputs(lhs: str, weight: str, M: int, K: int, N: int, idt: str, binding: CorpusBinding) -> list[dict]:
    """The declared leaf operands of a matmul capsule.

    On a BLOCK-SCALED datapath the operand format is (elements, per-block scales); declaring only the
    elements hands a backend half a number and asks it for the product. The scale streams are therefore
    declared operands in their own right, shaped by the target's own derived scale group -- one shared
    exponent per run of ``scale_block`` K elements, per lhs row and per weight column.

    Declared only when the target's manifest yields BOTH a block-scaled compute unit and a scale group,
    and the contraction depth divides into whole blocks. Otherwise the operand list is exactly what it
    has always been, so an unscaled target's capsules are unchanged."""
    inputs = [
        {"name": weight, "role": "weight", "shape": [K, N], "dtype": idt},
        {"name": lhs, "role": "input", "shape": [M, K], "dtype": idt},
    ]
    blk = binding.scale_block if is_block_scaled(binding.operand_dtype) else None
    if blk and K % blk == 0:
        g = K // blk
        inputs += [
            {"name": f"{lhs}_scale", "role": "scale", "scale_of": lhs, "block": blk, "shape": [g, M], "dtype": "e8m0"},
            {
                "name": f"{weight}_scale",
                "role": "scale",
                "scale_of": weight,
                "block": blk,
                "shape": [g, N],
                "dtype": "e8m0",
            },
        ]
    return inputs


#: Epilogue stage spellings that consume a per-column bias VECTOR. Both are accepted because
#: :func:`merlin.targetgen.capsule_golden._apply_epilogue` accepts both, and a builder that declared the
#: operand for only one spelling would leave the other's golden reaching for a tensor nobody declared.
_BIAS_STAGES = ("bias_add", "bias")


def _bias_operand(entry: dict, epilogue: list[str], N: int, binding: CorpusBinding, op: str) -> tuple[str | None, str]:
    """``(bias tensor name, its capsule dtype)`` for a capsule whose epilogue adds a bias, else
    ``(None, "")``.

    The dtype is the ACCUMULATOR's, not the operand's, because that is the domain the addition happens
    in: the bias lands on the accumulator before any requant, which is exactly what
    ``Tensor.add_bias`` does (it returns ``self.dtype``). Declaring it in the operand dtype would
    describe a different computation from the one the golden performs -- on an int8/i32 datapath, a
    visibly different one.

    ``fused_matmul_bias`` implies the stage: the op name IS the declaration that a bias is added, so a
    capsule need not repeat it in ``epilogue`` to get its operand.
    """
    fused_by_name = op == "fused_matmul_bias"
    if not fused_by_name and not any(s in _BIAS_STAGES for s in epilogue):
        return None, ""
    return entry.get("bias", "B"), binding.cap_dtype(binding.accum_dtype)


def build_matmul(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """A single weight-stationary matmul/linear capsule (op ∈ {matmul, linear, fused_matmul_bias}).

    ``fused_matmul_bias`` is the same weight-stationary contraction with its bias epilogue forced on --
    a distinct op name rather than a flag because the L5 fusion claim compares it against the two
    capsules it replaces, and a group whose members differ only by an attribute cannot be named."""
    from merlin.targetgen.contract import matmul_interface as MSE

    D = binding.tile_dim
    M = entry.get("M_tiles", 1) * D if "M" not in entry else entry["M"]
    K = entry.get("K_tiles", 1) * D if "K" not in entry else entry["K"]
    N = entry.get("N_tiles", 1) * D if "N" not in entry else entry["N"]
    lhs, weight, out = entry.get("lhs", "A0"), entry.get("weight", "W"), entry.get("out", "Y0")
    epilogue = list(entry.get("epilogue", []))
    op = entry.get("op", "matmul")
    if op == "fused_matmul_bias" and not any(s in _BIAS_STAGES for s in epilogue):
        # Ahead of _resolve_output_dtype, which reads the epilogue to decide the committed dtype.
        epilogue.insert(0, "bias_add")
    readout = MSE.acc_scale_parameters(entry, epilogue, N, op=entry.get("name", op))
    acc_scale = readout.get("acc_scale")
    output_dtype = _resolve_output_dtype(
        binding,
        epilogue,
        entry,
        available_operand_roles=frozenset({"bias"})
        if any(stage in _BIAS_STAGES for stage in epilogue)
        else frozenset(),
    )
    odt = binding.cap_dtype(output_dtype)
    idt = binding.cap_dtype(binding.operand_dtype)
    bias, bias_dt = _bias_operand(entry, epilogue, N, binding, op)
    attrs: dict[str, Any] = {"lhs": lhs, "weight": weight, "out": out, "epilogue": epilogue, "output_dtype": odt}
    if bias:
        attrs["bias"] = bias
    # A pooling epilogue rides on the SAME attributes the store path configures, and it changes the
    # committed extent -- the commit result type below is the POOLED row count, not M. A contraction
    # carries no spatial extent of its own, so the entry declares pool_in_dims (see _pool_epilogue).
    pool_attrs, commit_rows = _pool_epilogue(entry, rows=M, in_dims=None, op=op)
    attrs.update(pool_attrs)
    # The integer requant stage's one parameter. Declared on the capsule so the golden reads the SAME
    # number the emitted interface hands the backend (and hence the reference), never two defaults.
    requant_shift = requant_shift_for(entry, binding, epilogue, op=op)
    if requant_shift is not None:
        attrs["requant_shift"] = requant_shift
    attrs.update(readout)
    if entry.get("semantic"):
        attrs["semantic"] = entry["semantic"]
    expected = {
        "instruction_classes": binding.classes_for(op=op, output_dtype=odt, epilogue=epilogue, movement=False),
        "modes": dict(entry["modes"]) if "modes" in entry else _default_modes(binding, output_dtype, epilogue),
    }
    if entry.get("forbidden"):
        expected["forbidden_classes"] = entry["forbidden"]
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": (
            _matmul_inputs(lhs, weight, M, K, N, idt, binding)
            + ([{"name": bias, "role": "bias", "shape": [N], "dtype": bias_dt}] if bias else [])
        ),
        "operation": {"op": op, "attributes": attrs},
        "numeric_policy": _numeric_policy(binding, output_dtype, acc_scale),
        "expected": expected,
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    mlir = MSE.emit_interface_mlir(
        lhs=lhs,
        weight=weight,
        out=out,
        M=M,
        K=K,
        N=N,
        epilogue=epilogue,
        output_dtype=odt,
        acc_scale=acc_scale,
        acc_scale_by_column=readout.get("acc_scale_by_column"),
        comment=entry.get("comment", ""),
        pool_attrs=pool_attrs or None,
        commit_rows=commit_rows,
        requant_shift=requant_shift,
        bias=bias,
        bias_dtype=(binding.mlir_dtype(binding.accum_dtype) if bias else None),
        target=binding.target,
        operand_dtype=binding.mlir_dtype(binding.operand_dtype),
        acc_dtype=binding.mlir_dtype(binding.accum_dtype),
        scale_block=(binding.scale_block if is_block_scaled(binding.operand_dtype) else None),
    )
    return cap, mlir


def _iface_prelude(target: str, comment: str) -> list[str]:
    head = (
        'module attributes {merlin_iface.version = "0.1", '
        f'merlin_iface.target = "{target}", merlin_iface.abi_version = "0.1"}} {{'
    )
    return [f"// {comment}", head] if comment else [head]


def build_resident_reuse(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """One resident weight reused across two matmuls (op == resident_reuse).

    ⚠️ AN EXTENT MAY BE DECLARED EITHER WAY, and reading only the ``_tiles`` spelling silently drops
    the other. `expand_sweeps` resolves an ``axes:`` entry to the BARE name (`K`, `N`, `M`), so a sweep
    declaring ``K: ["4*tile", "8*tile"]`` reached `entry["K"]` while this builder read
    ``entry["K_tiles"]``, defaulted to 1, and emitted the tile edge for BOTH points. Measured: PC00_k64
    and PC01_k128 had BYTE-IDENTICAL interfaces and differed only in their name and a prose string --
    the two "separation regimes" `gate.capacity: at_least_two_separation_regimes` demands were one
    regime with two labels, so a paired differential over them would have measured the same program
    twice. Same failure shape as the holdout sets that turned out to be renames.
    """
    D = binding.tile_dim
    K = entry.get("K", entry.get("K_tiles", 1) * D)
    N = entry.get("N", entry.get("N_tiles", 1) * D)
    weight = entry.get("weight", "W")
    idt, adt = binding.cap_dtype(binding.operand_dtype), binding.cap_dtype(binding.accum_dtype)
    midt, madt = binding.mlir_dtype(binding.operand_dtype), binding.mlir_dtype(binding.accum_dtype)
    inputs = [{"name": weight, "role": "weight", "shape": [K, N], "dtype": idt}]
    matmuls = []
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L.append(f'  %{weight} = merlin_iface.tensor {{name = "{weight}", role = "weight"}} : tensor<{K}x{N}x{midt}>')
    for idx, mm in enumerate(entry["matmuls"]):
        an, oname = mm["lhs"], mm["out"]
        M = mm.get("M", mm.get("M_tiles", 1) * D)
        epi = list(mm.get("epilogue", []))
        inputs.append({"name": an, "role": "input", "shape": [M, K], "dtype": idt})
        # DERIVED PER MATMUL, not the accumulator width. This builder is the SECOND place a fused
        # epilogue's commit dtype is chosen, and it was missed when the first was fixed: a resident-reuse
        # capsule carrying `relu` committed at i32, which the grade-time readout check then refused
        # because the full-width readout applies no stage. Same derivation as `_resolve_output_dtype`
        # uses everywhere else, so the two cannot drift apart again.
        _odt = _resolve_output_dtype(binding, epi, mm)
        matmuls.append({"lhs": an, "out": oname, "epilogue": epi, "output_dtype": _odt})
        L.append(f'  %{an} = merlin_iface.tensor {{name = "{an}", role = "input"}} : tensor<{M}x{K}x{midt}>')
    L.append(
        f'  %{weight}_res = merlin_iface.resident_pack %{weight} {{layout = "packed_rhs"}} '
        f": (tensor<{K}x{N}x{midt}>) -> !merlin_iface.resident"
    )
    for idx, mm in enumerate(entry["matmuls"]):
        an, oname = mm["lhs"], mm["out"]
        M = mm.get("M", mm.get("M_tiles", 1) * D)
        _epi_list = list(mm.get("epilogue", []))
        epi = ", ".join(f'"{e}"' for e in _epi_list)
        # The emitted interface must state the SAME commit dtype as the record above, or the capsule
        # declares one width and hands the compiler another.
        _odt = _resolve_output_dtype(binding, _epi_list, mm)
        _modt = binding.mlir_dtype(_odt)
        L.append(
            f"  %acc{idx} = merlin_iface.matmul %{an}, %{weight}_res "
            f": (tensor<{M}x{K}x{midt}>, !merlin_iface.resident) -> !merlin_iface.acc<{madt}>"
        )
        L.append(
            f'  %{oname} = merlin_iface.commit %acc{idx} {{name = "{oname}", epilogue = [{epi}], '
            f'output_dtype = "{_odt}"}} : (!merlin_iface.acc<{madt}>) -> tensor<{M}x{N}x{_modt}>'
        )
    L.append(f"  merlin_iface.evict %{weight}_res : (!merlin_iface.resident) -> ()")
    L.append("}")
    attrs = {"weight": weight, "matmuls": matmuls, "semantic": entry.get("semantic", "resident_reuse")}
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": inputs,
        "operation": {"op": "resident_reuse", "attributes": attrs},
        "numeric_policy": _numeric_policy(binding, binding.accum_dtype, None),
        "expected": {
            "instruction_classes": binding.classes_for(op="matmul", output_dtype=adt),
            "modes": {
                "resident_reuse": sum((mm.get("M", mm.get("M_tiles", 1) * D) + D - 1) // D for mm in entry["matmuls"])
                > 1
            },
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    return cap, "\n".join(L) + "\n"


#: The attributes each MOVEMENT ``form`` states (``merlin.runtime.integer_ops._MOVE_FORMS``, plus the pad
#: ``value_code``). A movement entry that declares a ``form`` carries them under these entry keys.
_MOVE_FORM_KEYS: dict[str, tuple[str, ...]] = {
    "identity": (),
    "permute": ("perm",),
    "slice": ("offsets", "sizes", "strides"),
    "pad": ("low", "high", "mode", "value_code"),
    "broadcast": (),
    "repeat": ("repeats",),
    "reshape": (),
    "upsample": ("scales",),
    "as_strided": ("sizes", "strides", "storage_offset"),
}


def _mlir_attr(value: Any) -> str:
    """One interface attribute value: ``[0, 1]``, ``"mode"`` or ``1 : i64``."""
    if isinstance(value, list):
        return "[" + ", ".join(str(v) if type(v) is int else _mlir_attr(v) for v in value) + "]"
    if isinstance(value, str):
        return f'"{value}"'
    return f"{value} : i64"


def _tensor_type(shape: list[int], dtype: str) -> str:
    return "tensor<" + "".join(f"{d}x" for d in shape) + f"{dtype}>"


def _integer_movement_capsule(
    entry: dict, binding: CorpusBinding, *, op: str, inputs: list[tuple[str, list[int]]], attrs: dict, out_shape: list[int],
    iface_attrs: str, operands: list[str],
) -> tuple[dict, str]:  # fmt: skip
    """The shared body of the shape-general integer movement capsules (movement forms, concat, insert_slice).

    Operands and result share the operand dtype: these ops move values and widen nothing. The golden is
    ``merlin.runtime.integer_ops`` (one definition for every engine); ``attrs`` is the capsule operation."""
    out = entry.get("out", "Y0")
    idt, midt = binding.cap_dtype(binding.operand_dtype), binding.mlir_dtype(binding.operand_dtype)
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": [{"name": n, "role": "input", "shape": list(sh), "dtype": idt} for n, sh in inputs],
        "operation": {"op": op, "attributes": {"out": out, **attrs, "output_dtype": idt, "shape": list(out_shape)}},
        "numeric_policy": _numeric_policy(binding, binding.operand_dtype, None),
        "expected": {
            "instruction_classes": binding.classes_for(op="movement", movement=True),
            "modes": {"movement": True},
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L += [
        f'  %{n} = merlin_iface.tensor {{name = "{n}", role = "input"}} : {_tensor_type(sh, midt)}' for n, sh in inputs
    ]
    L += [
        f'  %{out} = merlin_iface.{op} {", ".join("%" + o for o in operands)} {{name = "{out}", {iface_attrs}'
        f'output_dtype = "{idt}"}} : ({", ".join(_tensor_type(dict(inputs)[o], midt) for o in operands)}) '
        f"-> {_tensor_type(out_shape, midt)}",
        "}",
    ]
    return cap, "\n".join(L) + "\n"


def _build_movement_form(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """A shape-general movement capsule (op == movement with ``form``): ``X`` of ``shape`` -> permute / slice
    / pad / broadcast / repeat, exact integer values (nothing widened or requantized)."""
    from merlin.runtime import integer_ops
    from merlin.runtime.tensor import Tensor

    form, shape = entry["form"], list(entry["shape"])
    if form not in _MOVE_FORM_KEYS:
        raise ValueError(f"{entry.get('name')}: movement form must be one of {sorted(_MOVE_FORM_KEYS)}, got {form!r}")
    src = entry.get("src", "X")
    fa = {k: entry[k] for k in _MOVE_FORM_KEYS[form] if k in entry}
    if form in ("broadcast", "reshape"):
        out_shape = list(entry["out_shape"])
        probe = integer_ops.move(Tensor(tuple(shape), [0] * math.prod(shape), "i8"), {"form": form}, out_shape)
    else:
        probe = integer_ops.move(Tensor(tuple(shape), [0] * math.prod(shape), "i8"), {"form": form, **fa}, None)
    out_shape = list(probe.shape)
    iface = f'form = "{form}", ' + "".join(f"{k} = {_mlir_attr(v)}, " for k, v in fa.items())
    return _integer_movement_capsule(
        entry, binding, op="movement", inputs=[(src, shape)],
        attrs={"src": src, "semantic": entry.get("semantic", "mvin_mvout"), "form": form, **fa},
        out_shape=out_shape, iface_attrs=iface, operands=[src],
    )  # fmt: skip


def build_concat(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """Tensors joined along one axis (op == concat): ``sources`` (names), ``shapes``, ``axis``; torch.cat."""
    import numpy as np

    names, shapes, axis = list(entry["sources"]), [list(s) for s in entry["shapes"]], entry["axis"]
    out_shape = list(np.concatenate([np.zeros(s, dtype=np.int8) for s in shapes], axis=axis).shape)
    return _integer_movement_capsule(
        entry, binding, op="concat", inputs=list(zip(names, shapes, strict=True)), attrs={"sources": names, "axis": axis},
        out_shape=out_shape, iface_attrs=f"axis = {axis} : i64, ", operands=names,
    )  # fmt: skip


def build_fill(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """One quantized code written everywhere (op == fill): ``shape`` and ``value_code``; full / full_like /
    scalar_tensor / fill.Scalar with a nonzero code, zero_fill with code 0. No source operand."""
    shape, code = [int(d) for d in entry["shape"]], int(entry["value_code"])
    return _integer_movement_capsule(
        entry, binding, op="fill", inputs=[], attrs={"value_code": code}, out_shape=shape,
        iface_attrs=f"value_code = {code} : i64, ", operands=[],
    )  # fmt: skip


def build_insert_slice(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """A tensor written into a strided slice of another (op == insert_slice): slice_scatter / select_scatter
    with the selected dim kept at size 1. ``dest``/``src`` names, ``dest_shape``/``src_shape``, ``offsets``,
    ``strides`` (>= 1)."""
    dest, src = entry.get("dest", "D"), entry.get("src", "S")
    offsets, strides = list(entry["offsets"]), list(entry["strides"])
    return _integer_movement_capsule(
        entry, binding, op="insert_slice", inputs=[(dest, list(entry["dest_shape"])), (src, list(entry["src_shape"]))],
        attrs={"dest": dest, "src": src, "offsets": offsets, "strides": strides},
        out_shape=list(entry["dest_shape"]),
        iface_attrs=f"offsets = {_mlir_attr(offsets)}, strides = {_mlir_attr(strides)}, ", operands=[dest, src],
    )  # fmt: skip


def build_movement(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """A load->store dequant movement capsule (op == movement): operand dtype in, accumulate dtype out.

    An entry that declares a ``form`` (and its ``shape``) is the shape-general integer movement instead."""
    if entry.get("form") not in (None, "identity") or entry.get("preserve_dtype"):
        return _build_movement_form(entry, binding)
    D = binding.tile_dim
    M = entry.get("M", entry.get("M_tiles", 1) * D)
    N = entry.get("N", entry.get("N_tiles", 1) * D)
    src, out = entry.get("src", "X"), entry.get("out", "Y0")
    idt, odt = binding.cap_dtype(binding.operand_dtype), binding.cap_dtype(binding.accum_dtype)
    midt, modt = binding.mlir_dtype(binding.operand_dtype), binding.mlir_dtype(binding.accum_dtype)
    attrs = {"out": out, "src": src, "semantic": entry.get("semantic", "mvin_mvout"), "output_dtype": odt}
    expected = {"instruction_classes": binding.classes_for(op="movement", movement=True), "modes": {"movement": True}}
    if entry.get("forbidden"):
        expected["forbidden_classes"] = entry["forbidden"]
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": [{"name": src, "role": "input", "shape": [M, N], "dtype": idt}],
        "operation": {"op": "movement", "attributes": attrs},
        "numeric_policy": _numeric_policy(binding, binding.accum_dtype, None),
        "expected": expected,
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L += [
        f'  %{src} = merlin_iface.tensor {{name = "{src}", role = "input"}} : tensor<{M}x{N}x{midt}>',
        f'  %{out} = merlin_iface.movement %{src} {{name = "{out}", semantic = "mvin_mvout", '
        f'output_dtype = "{odt}"}} : (tensor<{M}x{N}x{midt}>) -> tensor<{M}x{N}x{modt}>',
        "}",
    ]
    return cap, "\n".join(L) + "\n"


def build_attention_qk(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """Q @ K^T attention scores (op == attention_qk): the device does the transpose internally."""
    D = binding.tile_dim
    # Both spellings, for the reason spelled out in `build_resident_reuse`: a sweep declares the bare
    # axis name, and reading only `_tiles` turns a declared extent into the tile edge without a word.
    M = entry.get("M", entry.get("M_tiles", 1) * D)
    Kd = entry.get("K", entry.get("K_tiles", 1) * D)
    # Queries and keys need not have the same sequence length (prefill against
    # a carried KV cache is rectangular). Preserve the old square default.
    N = entry.get("N", entry["N_tiles"] * D if "N_tiles" in entry else M)
    q, k, out = entry.get("q", "Q"), entry.get("k", "K"), entry.get("out", "Y0")
    idt, odt = binding.cap_dtype(binding.operand_dtype), binding.cap_dtype(binding.accum_dtype)
    midt, modt = binding.mlir_dtype(binding.operand_dtype), binding.mlir_dtype(binding.accum_dtype)
    attrs = {"q": q, "k": k, "out": out, "epilogue": [], "output_dtype": odt}
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": [
            {"name": q, "role": "input", "shape": [M, Kd], "dtype": idt},
            {"name": k, "role": "input", "shape": [N, Kd], "dtype": idt},
        ],
        "operation": {"op": "attention_qk", "attributes": attrs},
        "numeric_policy": _numeric_policy(binding, binding.accum_dtype, None),
        "expected": {
            "instruction_classes": binding.classes_for(op="matmul", output_dtype=odt),
            "modes": entry.get("modes", {}),
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L += [
        f'  %{q} = merlin_iface.tensor {{name = "{q}", role = "input"}} : tensor<{M}x{Kd}x{midt}>',
        f'  %{k} = merlin_iface.tensor {{name = "{k}", role = "input"}} : tensor<{N}x{Kd}x{midt}>',
        f'  %{out} = merlin_iface.attention_qk %{q}, %{k} {{name = "{out}", output_dtype = "{odt}"}} '
        f": (tensor<{M}x{Kd}x{midt}>, tensor<{N}x{Kd}x{midt}>) -> tensor<{M}x{N}x{modt}>",
        "}",
    ]
    return cap, "\n".join(L) + "\n"


def build_rmsnorm(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """A row RMSNorm capsule (op == rmsnorm): X[M,K] * rsqrt(mean(X^2)+eps) * gamma[1,K] -> [M,K]. A SIMT
    (elementwise/reduction) op — its golden is ordinary IEEE float, computed by the driver."""
    D = binding.tile_dim
    M = entry.get("M", entry.get("M_tiles", 1) * D)
    K = entry.get("K", entry.get("K_tiles", 1) * D)
    x, gamma, out = entry.get("src", "X"), entry.get("gamma", "G"), entry.get("out", "Y0")
    eps = entry.get("eps", 1.0 / 65536.0)
    idt = binding.cap_dtype(binding.operand_dtype)
    odt = binding.cap_dtype(binding.accum_dtype)
    midt, modt = binding.mlir_dtype(binding.operand_dtype), binding.mlir_dtype(binding.accum_dtype)
    attrs = {"src": x, "gamma": gamma, "out": out, "eps": eps, "semantic": "rmsnorm", "output_dtype": odt}
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": [
            {"name": x, "role": "input", "shape": [M, K], "dtype": idt},
            {"name": gamma, "role": "weight", "shape": [1, K], "dtype": idt},
        ],
        "operation": {"op": "rmsnorm", "attributes": attrs},
        "numeric_policy": _numeric_policy(binding, binding.accum_dtype, None),
        "expected": {"instruction_classes": [], "modes": {"rmsnorm": True}},
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L += [
        f'  %{x} = merlin_iface.tensor {{name = "{x}", role = "input"}} : tensor<{M}x{K}x{midt}>',
        f'  %{gamma} = merlin_iface.tensor {{name = "{gamma}", role = "weight"}} : tensor<1x{K}x{midt}>',
        f'  %{out} = merlin_iface.rmsnorm %{x}, %{gamma} {{name = "{out}", eps = {eps:.9e} : f64, '
        f'output_dtype = "{odt}"}} : (tensor<{M}x{K}x{midt}>, tensor<1x{K}x{midt}>) -> tensor<{M}x{K}x{modt}>',
        "}",
    ]
    return cap, "\n".join(L) + "\n"


def build_bias_add(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """A standalone per-column bias add (op == bias_add): X[M,N] + B[N] -> [M,N].

    The unfused half of the L5 fusion pair. It exists so ``fused_matmul_bias`` has something to be
    compared against: the claim is that the fused capsule costs less than the two capsules it replaces,
    and a comparison group with only a fused member is a declaration with no content.

    ⚠️ ITS OPERANDS DEFAULT TO THE ACCUMULATOR DOMAIN, not the operand one. As the unfused half of the
    fusion pair this op IS the bias stage of the fused capsule standing on its own, and that stage runs
    on the accumulator before any requant -- ``Tensor.add_bias`` returns ``self.dtype`` for exactly that
    reason. Declaring X in the operand dtype would price a different computation from the one the fused
    member performs, visibly so on an int8/i32 datapath, and the two members' cycles would then not be
    summable. The fusion-pair entries declare no dtype, so they keep that domain.

    AN ENTRY OUTSIDE A COMPARISON GROUP OVERRIDES IT with its own declared dtype, because a capsule
    synthesized for a conformance cell is ABOUT that cell's operand dtype. Measured on atlas: the three
    ``elementwise_map/fp8_e4m3`` cells chose this op (the only elementwise builder writable at fp8) and
    it emitted bf16 tensors -- so the capsules were built, named for the cells, and covered none of
    them, while the corpus separately reported an ``elementwise_map/bf16`` cell nothing had asked for.
    A capsule that silently answers a different dtype than the one it is named for is worse than a
    missing one.

    The comparison group is the exception and it is the ONE case the accumulator paragraph above is
    about: there this capsule exists to be subtracted from a fused one, and a member priced in a
    different domain from the stage it stands in for makes the two members' cycles unsummable.
    """
    D = binding.tile_dim
    M = entry.get("M", entry.get("M_tiles", 1) * D)
    N = entry.get("N", entry.get("N_tiles", 1) * D)
    src, bias, out = entry.get("src", "X"), entry.get("bias", "B"), entry.get("out", "Y0")
    _dom = binding.accum_dtype if entry.get("comparison_group") else (entry.get("operand_dtype") or binding.accum_dtype)
    adt, madt = binding.cap_dtype(_dom), binding.mlir_dtype(_dom)
    epilogue = list(entry.get("epilogue", [])) or ["bias_add"]
    attrs: dict[str, Any] = {"src": src, "bias": bias, "out": out, "epilogue": epilogue, "output_dtype": adt}
    if entry.get("semantic"):
        attrs["semantic"] = entry["semantic"]
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": [
            {"name": src, "role": "input", "shape": [M, N], "dtype": adt},
            {"name": bias, "role": "bias", "shape": [N], "dtype": adt},
        ],
        "operation": {"op": "bias_add", "attributes": attrs},
        # The policy is written for the dtype the OUTPUT is actually in, which is `_dom` -- the same
        # value the tensors carry. Pinning it to the accumulator while the tensors moved would grade an
        # fp8 output against an integer/bf16 comparison.
        "numeric_policy": _numeric_policy(binding, _dom, None),
        # Derived like every other op's: on a target with a binary tensor-compute role this resolves to
        # that class, and on one that has no such role it resolves to the data motion alone rather than
        # to the systolic sequence this op does not use.
        "expected": {
            "instruction_classes": binding.classes_for(op="bias_add", output_dtype=adt),
            "modes": dict(entry["modes"]) if "modes" in entry else {},
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L += [
        f'  %{src} = merlin_iface.tensor {{name = "{src}", role = "input"}} : tensor<{M}x{N}x{madt}>',
        f'  %{bias} = merlin_iface.tensor {{name = "{bias}", role = "bias"}} : tensor<{N}x{madt}>',
        f'  %{out} = merlin_iface.bias_add %{src}, %{bias} {{name = "{out}", '
        f'output_dtype = "{adt}"}} : (tensor<{M}x{N}x{madt}>, tensor<{N}x{madt}>) '
        f"-> tensor<{M}x{N}x{madt}>",
        "}",
    ]
    return cap, "\n".join(L) + "\n"


def build_residual_add(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """A quantized residual add (op == residual_add): ``X0[M,N] , X1[M,N] -> Y[M,N]``.

    Both operands are in the OPERAND dtype (they are two activations, each already quantized), each
    is carried into the output's domain by its own multiplier, and the reference rounds the sum
    once (``Tensor.residual_add_scaled``). ``bound_lsb`` is REQUIRED and has no default: it is the
    declared number of output steps a target's result may lie from that reference, and it becomes
    the comparison tolerance (``compare: bounded_int``). Zero demands the capture's arithmetic; one
    admits a unit that scales and rounds each operand on the way in and then adds integers, which
    is what a systolic unit's accumulating load does. A bound chosen after seeing a result is not a
    gate, so the entry states it.
    """
    from merlin.runtime.commandbuffer import residual_add_params

    D = binding.tile_dim
    M = entry.get("M", entry.get("M_tiles", 1) * D)
    N = entry.get("N", entry.get("N_tiles", 1) * D)
    lhs, rhs, out = entry.get("lhs", "X0"), entry.get("rhs", "X1"), entry.get("out", "Y0")
    epilogue = list(entry.get("epilogue", []))
    attrs: dict[str, Any] = {
        "lhs": lhs,
        "rhs": rhs,
        "out": out,
        "epilogue": epilogue,
        "lhs_scale": entry.get("lhs_scale"),
        "rhs_scale": entry.get("rhs_scale"),
        "bound_lsb": entry.get("bound_lsb"),
    }
    lhs_scale, rhs_scale, bound = residual_add_params(attrs, op=str(entry.get("name", "residual_add")))
    idt, midt = binding.cap_dtype(binding.operand_dtype), binding.mlir_dtype(binding.operand_dtype)
    attrs["output_dtype"] = idt
    if entry.get("semantic"):
        attrs["semantic"] = entry["semantic"]
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": [
            {"name": lhs, "role": "input", "shape": [M, N], "dtype": idt},
            {"name": rhs, "role": "input", "shape": [M, N], "dtype": idt},
        ],
        "operation": {"op": "residual_add", "attributes": attrs},
        # The declared bound IS the comparison: absolute, in output steps, nothing relative.
        "numeric_policy": {"compare": "bounded_int", "dtype": idt, "atol": bound, "rtol": 0},
        "expected": {
            "instruction_classes": binding.classes_for(op="residual_add", output_dtype=idt),
            "modes": dict(entry["modes"]) if "modes" in entry else {"relu": "relu" in epilogue},
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    epi = ", ".join(f'"{e}"' for e in epilogue)
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L += [
        f'  %{lhs} = merlin_iface.tensor {{name = "{lhs}", role = "input"}} : tensor<{M}x{N}x{midt}>',
        f'  %{rhs} = merlin_iface.tensor {{name = "{rhs}", role = "input"}} : tensor<{M}x{N}x{midt}>',
        f'  %{out} = merlin_iface.residual_add %{lhs}, %{rhs} {{name = "{out}", epilogue = [{epi}], '
        f"lhs_scale = {lhs_scale} : f32, rhs_scale = {rhs_scale} : f32, bound_lsb = {bound} : i64, "
        f'output_dtype = "{idt}"}} : (tensor<{M}x{N}x{midt}>, tensor<{M}x{N}x{midt}>) '
        f"-> tensor<{M}x{N}x{midt}>",
        "}",
    ]
    return cap, "\n".join(L) + "\n"


def build_residual_seam(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """A contraction and a residual add as TWO regions, the way a captured model contains them.

    ``A0[M,K] @ W[K,N] -> commit(epilogue) -> Yc[M,N]``, then ``Yc + X1[M,N] -> Y0[M,N]`` as a region
    of its own. Every other capsule that evidences a fused-only family hands the compiler an interface
    where the stage is ALREADY written into the contraction's ``epilogue`` attribute -- the compiler is
    told to fuse, not asked. That tests the emitter and not the decision, and the decision is what a
    deployable compiler was measured getting wrong: on a captured ResNet-50 it left 116 regions on the
    host, 16 of them the residual adds this shape contains, refusing each with "no datapath" while a
    hand-built route ran all of them on the same hardware.

    So the two regions are SEPARATE here and the capsule declares nothing about how they are placed.
    Its demand comes from the profile entry's ``generalization.must_accelerate`` / ``lanes.require``,
    which is the existing machinery; what this builder adds is a capsule those can be asserted ON. A
    backend that fuses the add onto the readout passes; one that computes it on the host is refused by
    the same gate that refuses a declined contraction, because the region is eligible and was declined.

    ``epilogue`` is the CONTRACTION's readout and must narrow, because the add's two operands have to
    meet in one domain and ``X1`` is a declared operand-dtype leaf. That is not a restriction invented
    here -- it is what makes the capsule carry the requant/scale family as well as the add.
    """
    from merlin.runtime.commandbuffer import residual_add_params

    D = binding.tile_dim
    M = int(entry.get("M", entry.get("M_tiles", 1) * D))
    K = int(entry.get("K", entry.get("K_tiles", 1) * D))
    N = int(entry.get("N", entry.get("N_tiles", 1) * D))
    lhs, weight = entry.get("lhs", "A0"), entry.get("weight", "W")
    rhs, mid, out = entry.get("rhs", "X1"), entry.get("mid", "Yc"), entry.get("out", "Y0")
    epilogue = list(entry.get("epilogue", []))
    add_epilogue = list(entry.get("add_epilogue", []))
    # The readout has to land in the operand's domain, and saying so here -- with the entry in hand --
    # is the difference between a refusal naming the stage and a shape error inside an engine.
    commit_dtype = _resolve_output_dtype(binding, epilogue, entry)
    idt = binding.cap_dtype(binding.operand_dtype)
    cdt = binding.cap_dtype(commit_dtype)
    if cdt != idt:
        raise ValueError(
            f"{entry.get('name', 'residual_seam')}: the contraction commits {cdt!r} but the residual "
            f"operand {rhs!r} is {idt!r}. The add's operands must meet in one domain, so the entry's "
            f"epilogue {epilogue} has to narrow the accumulator -- there is no implied cast here"
        )
    attrs: dict[str, Any] = {
        "lhs": lhs,
        "weight": weight,
        "rhs": rhs,
        "mid": mid,
        "out": out,
        "epilogue": epilogue,
        "add_epilogue": add_epilogue,
        "output_dtype": idt,
        "lhs_scale": entry.get("lhs_scale"),
        "rhs_scale": entry.get("rhs_scale"),
        "bound_lsb": entry.get("bound_lsb"),
        "semantic": entry.get("semantic", "contraction_then_residual"),
    }
    # The add's own arithmetic is validated by the ABI's reader, exactly as a standalone add's is: the
    # multipliers and the bound have no defaults in the builder or in any engine.
    lhs_scale, rhs_scale, bound = residual_add_params(
        {"lhs_scale": attrs["lhs_scale"], "rhs_scale": attrs["rhs_scale"],
         "bound_lsb": attrs["bound_lsb"], "epilogue": add_epilogue},
        op=str(entry.get("name", "residual_seam")),
    )  # fmt: skip
    requant_shift = requant_shift_for(entry, binding, epilogue, op="residual_seam")
    if requant_shift is not None:
        attrs["requant_shift"] = requant_shift
    acc_scale = entry.get("acc_scale")
    if "acc_scale" in epilogue:
        if acc_scale is None:
            raise ValueError(
                f"{entry.get('name', 'residual_seam')}: an 'acc_scale' epilogue stage needs its "
                f"`acc_scale` multiplier; a stage declared without one would be applied at an assumed 1.0"
            )
        attrs["acc_scale"] = acc_scale
    elif acc_scale is not None:
        raise ValueError(
            f"{entry.get('name', 'residual_seam')}: declares acc_scale = {acc_scale!r} but no "
            f"'acc_scale' epilogue stage; the multiplier would be carried into the capsule and read by nothing"
        )
    midt, madt = binding.mlir_dtype(binding.operand_dtype), binding.mlir_dtype(binding.accum_dtype)
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": [
            {"name": weight, "role": "weight", "shape": [K, N], "dtype": idt},
            {"name": lhs, "role": "input", "shape": [M, K], "dtype": idt},
            {"name": rhs, "role": "input", "shape": [M, N], "dtype": idt},
        ],
        "operation": {"op": "residual_seam", "attributes": attrs},
        # The add is the last arithmetic, so the capsule's tolerance is the add's declared bound.
        "numeric_policy": {"compare": "bounded_int", "dtype": idt, "atol": bound, "rtol": 0},
        "expected": {
            "instruction_classes": binding.classes_for(
                op="matmul", output_dtype=idt, epilogue=epilogue, movement=False
            ),
            "modes": dict(entry["modes"]) if "modes" in entry else _default_modes(binding, commit_dtype, epilogue),
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    epi = ", ".join(f'"{e}"' for e in epilogue)
    add_epi = ", ".join(f'"{e}"' for e in add_epilogue)
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L += [
        f'  %{lhs} = merlin_iface.tensor {{name = "{lhs}", role = "input"}} : tensor<{M}x{K}x{midt}>',
        f'  %{weight} = merlin_iface.tensor {{name = "{weight}", role = "weight"}} : tensor<{K}x{N}x{midt}>',
        f'  %{rhs} = merlin_iface.tensor {{name = "{rhs}", role = "input"}} : tensor<{M}x{N}x{midt}>',
        f'  %{weight}_res = merlin_iface.resident_pack %{weight} {{layout = "packed_rhs"}} '
        f": (tensor<{K}x{N}x{midt}>) -> !merlin_iface.resident",
        f"  %acc = merlin_iface.matmul %{lhs}, %{weight}_res "
        f": (tensor<{M}x{K}x{midt}>, !merlin_iface.resident) -> !merlin_iface.acc<{madt}>",
        f'  %{mid} = merlin_iface.commit %acc {{name = "{mid}", epilogue = [{epi}], '
        f'output_dtype = "{idt}"'
        + (f", requant_shift = {requant_shift} : i64" if requant_shift is not None else "")
        + (f", acc_scale = {acc_scale} : f32" if "acc_scale" in epilogue else "")
        + f"}} : (!merlin_iface.acc<{madt}>) -> tensor<{M}x{N}x{midt}>",
        f'  %{out} = merlin_iface.residual_add %{mid}, %{rhs} {{name = "{out}", '
        f"epilogue = [{add_epi}], lhs_scale = {lhs_scale} : f32, rhs_scale = {rhs_scale} : f32, "
        f'bound_lsb = {bound} : i64, output_dtype = "{idt}"}} '
        f": (tensor<{M}x{N}x{midt}>, tensor<{M}x{N}x{midt}>) -> tensor<{M}x{N}x{midt}>",
        f"  merlin_iface.evict %{weight}_res : (!merlin_iface.resident) -> ()",
        "}",
    ]
    return cap, "\n".join(L) + "\n"


def _attention_mx_inputs(
    q: str, k: str, v: str, M: int, H: int, Skv: int, Dv: int, idt: str, binding: CorpusBinding
) -> list[dict]:
    """Declared leaf operands of a fused block-scaled attention capsule.

    Two MX stages contract over different axes, so they carry different scale streams: the QK stage over
    the head dim ``H`` (scaling q's rows and k's rows), the PV stage over the key count ``Skv`` (scaling
    v's columns). The PV stage's LHS is ``P`` -- the softmax output, an INTERMEDIATE the kernel produces
    and requantizes -- and the exponent it is requantized against was chosen when the golden was built.
    It is therefore declared too: a value the kernel cannot derive is an input, whatever produced it."""
    inputs = [
        {"name": q, "role": "input", "shape": [M, H], "dtype": idt},
        {"name": k, "role": "input", "shape": [Skv, H], "dtype": idt},
        {"name": v, "role": "input", "shape": [Skv, Dv], "dtype": idt},
    ]
    blk = binding.scale_block if is_block_scaled(binding.operand_dtype) else None
    if blk and H % blk == 0 and Skv % blk == 0:
        hg, sg = H // blk, Skv // blk
        inputs += [
            {"name": f"{q}_scale", "role": "scale", "scale_of": q, "block": blk, "shape": [hg, M], "dtype": "e8m0"},
            {"name": f"{k}_scale", "role": "scale", "scale_of": k, "block": blk, "shape": [hg, Skv], "dtype": "e8m0"},
            {"name": f"{v}_scale", "role": "scale", "scale_of": v, "block": blk, "shape": [sg, Dv], "dtype": "e8m0"},
            {"name": "P_scale", "role": "scale", "scale_of": "P", "block": blk, "shape": [sg, M], "dtype": "e8m0"},
        ]
    return inputs


def build_attention_mx(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """A fused MX flash-attention capsule (op == attention_mx): O = softmax(Q @ K^T / sqrt(H) [+ soft-cap])
    @ V, with the two matmuls on the block-scaled MX PE (E8M0 per 32-element K group, bf16 accumulate) and
    a bf16 row-softmax between them. The interface is a fused merlin_iface program (attention_qk -> softmax
    -> attention_pv) in mxfp8; the golden is composed by the driver from mx_ref (QK & PV) + a numpy bf16
    softmax. Dims: M queries, H head dim (%32), Skv keys (%32), Dv value dim (%16)."""
    D = binding.tile_dim
    M = entry.get("M", entry.get("M_tiles", 1) * D)
    H = entry.get("H", entry.get("head_dim", 2 * D))
    Skv = entry.get("Skv", entry.get("keys", 2 * D))
    Dv = entry.get("Dv", D)
    q, k, v, out = entry.get("q", "Q"), entry.get("k", "K"), entry.get("v", "V"), entry.get("out", "Y0")
    idt = binding.cap_dtype(binding.operand_dtype)  # mxfp8
    odt = binding.cap_dtype(binding.accum_dtype)  # bf16
    midt, modt = binding.mlir_dtype(binding.operand_dtype), binding.mlir_dtype(binding.accum_dtype)
    import math

    scale = float(entry.get("scale", 1.0 / math.sqrt(H)))
    softcap = entry.get("softcap")
    attrs: dict[str, Any] = {
        "q": q,
        "k": k,
        "v": v,
        "out": out,
        "scale": scale,
        "block_scale": "e8m0",
        "output_dtype": odt,
    }
    if softcap is not None:
        attrs["softcap"] = float(softcap)
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": _attention_mx_inputs(q, k, v, M, H, Skv, Dv, idt, binding),
        "operation": {"op": "attention_mx", "attributes": attrs},
        "numeric_policy": _numeric_policy(binding, binding.accum_dtype, None),
        # two matmuls (QK, PV) drive the MX PE; the softmax rides the SIMT/vector lanes (no matmul classes).
        "expected": {
            "instruction_classes": binding.classes_for(op="matmul", output_dtype=odt),
            "modes": entry.get("modes", {}),
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    sc_attr = f", scale = {scale} : f32"
    cap_attr = f", softcap = {float(softcap)} : f32" if softcap is not None else ""
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L += [
        f'  %{q} = merlin_iface.tensor {{name = "{q}", role = "input"}} : tensor<{M}x{H}x{midt}>',
        f'  %{k} = merlin_iface.tensor {{name = "{k}", role = "input"}} : tensor<{Skv}x{H}x{midt}>',
        f'  %{v} = merlin_iface.tensor {{name = "{v}", role = "input"}} : tensor<{Skv}x{Dv}x{midt}>',
    ]
    _blk = binding.scale_block if is_block_scaled(binding.operand_dtype) else None
    if _blk and H % _blk == 0 and Skv % _blk == 0:
        _hg, _sg = H // _blk, Skv // _blk
        L += [
            f'  %{q}_scale = merlin_iface.tensor {{name = "{q}_scale", role = "scale", '
            f'scale_of = "{q}", block = {_blk} : i64}} : tensor<{_hg}x{M}xi8>',
            f'  %{k}_scale = merlin_iface.tensor {{name = "{k}_scale", role = "scale", '
            f'scale_of = "{k}", block = {_blk} : i64}} : tensor<{_hg}x{Skv}xi8>',
            f'  %{v}_scale = merlin_iface.tensor {{name = "{v}_scale", role = "scale", '
            f'scale_of = "{v}", block = {_blk} : i64}} : tensor<{_sg}x{Dv}xi8>',
            f'  %P_scale = merlin_iface.tensor {{name = "P_scale", role = "scale", '
            f'scale_of = "P", block = {_blk} : i64}} : tensor<{_sg}x{M}xi8>',
        ]
    L += [
        f'  %S = merlin_iface.attention_qk %{q}, %{k} {{name = "S", block_scale = "e8m0", '
        f'output_dtype = "{odt}"}} : (tensor<{M}x{H}x{midt}>, tensor<{Skv}x{H}x{midt}>) '
        f"-> tensor<{M}x{Skv}x{modt}>",
        f'  %P = merlin_iface.softmax %S {{name = "P", axis = 1 : i64{sc_attr}{cap_attr}}} '
        f": (tensor<{M}x{Skv}x{modt}>) -> tensor<{M}x{Skv}x{modt}>",
        f'  %{out} = merlin_iface.attention_pv %P, %{v} {{name = "{out}", block_scale = "e8m0", '
        f'output_dtype = "{odt}"}} : (tensor<{M}x{Skv}x{modt}>, tensor<{Skv}x{Dv}x{midt}>) '
        f"-> tensor<{M}x{Dv}x{modt}>",
        "}",
    ]
    return cap, "\n".join(L) + "\n"


def build_rmsnorm_qkv(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """Fused pre-norm QKV projection (op == rmsnorm_qkv): H = rmsnorm(X, gamma); Y = H @ Wqkv. A SIMT
    op (rmsnorm on the vector lanes feeding a matmul); golden is ordinary IEEE float (driver-composed).
    Interface chains the two EXISTING merlin_iface ops (rmsnorm -> matmul)."""
    D = binding.tile_dim
    M = entry.get("M", entry.get("M_tiles", 1) * D)
    K = entry.get("K", entry.get("K_tiles", 1) * D)
    N = entry.get("N", entry.get("N_tiles", 1) * D)
    x, gamma, weight, out = (
        entry.get("src", "X"),
        entry.get("gamma", "G"),
        entry.get("weight", "Wqkv"),
        entry.get("out", "Y0"),
    )
    eps = entry.get("eps", 1.0 / 65536.0)
    idt, odt = binding.cap_dtype(binding.operand_dtype), binding.cap_dtype(binding.accum_dtype)
    midt, modt = binding.mlir_dtype(binding.operand_dtype), binding.mlir_dtype(binding.accum_dtype)
    attrs = {
        "src": x,
        "gamma": gamma,
        "weight": weight,
        "out": out,
        "eps": eps,
        "semantic": "rmsnorm_qkv",
        "output_dtype": odt,
    }
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": [
            {"name": x, "role": "input", "shape": [M, K], "dtype": idt},
            {"name": gamma, "role": "weight", "shape": [1, K], "dtype": idt},
            {"name": weight, "role": "weight", "shape": [K, N], "dtype": idt},
        ],
        "operation": {"op": "rmsnorm_qkv", "attributes": attrs},
        "numeric_policy": _numeric_policy(binding, binding.accum_dtype, None),
        "expected": {
            "instruction_classes": binding.classes_for(op="matmul", output_dtype=odt),
            "modes": entry.get("modes", {"rmsnorm": True}),
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L += [
        f'  %{x} = merlin_iface.tensor {{name = "{x}", role = "input"}} : tensor<{M}x{K}x{midt}>',
        f'  %{gamma} = merlin_iface.tensor {{name = "{gamma}", role = "weight"}} : tensor<1x{K}x{midt}>',
        f'  %{weight} = merlin_iface.tensor {{name = "{weight}", role = "weight"}} : tensor<{K}x{N}x{midt}>',
        f'  %H = merlin_iface.rmsnorm %{x}, %{gamma} {{name = "H", eps = {eps:.9e} : f64, '
        f'output_dtype = "{odt}"}} : (tensor<{M}x{K}x{midt}>, tensor<1x{K}x{midt}>) -> tensor<{M}x{K}x{modt}>',
        f'  %{weight}_res = merlin_iface.resident_pack %{weight} {{layout = "packed_rhs"}} '
        f": (tensor<{K}x{N}x{midt}>) -> !merlin_iface.resident",
        f"  %acc0 = merlin_iface.matmul %H, %{weight}_res "
        f": (tensor<{M}x{K}x{modt}>, !merlin_iface.resident) -> !merlin_iface.acc<{modt}>",
        f'  %{out} = merlin_iface.commit %acc0 {{name = "{out}", epilogue = [], output_dtype = "{odt}"}} '
        f": (!merlin_iface.acc<{modt}>) -> tensor<{M}x{N}x{modt}>",
        f"  merlin_iface.evict %{weight}_res : (!merlin_iface.resident) -> ()",
        "}",
    ]
    return cap, "\n".join(L) + "\n"


def build_rope_qkv(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """Fused QKV projection + RoPE (op == rope_qkv): H = X @ Wqkv; Y = rope(H) (GPT-NeoX/Llama rotation,
    theta=10000, position = row). SIMT float; golden driver-composed. Interface chains matmul -> rope."""
    D = binding.tile_dim
    M = entry.get("M", entry.get("M_tiles", 1) * D)
    K = entry.get("K", entry.get("K_tiles", 1) * D)
    N = entry.get("N", entry.get("N_tiles", 1) * D)
    x, weight, out = entry.get("src", "X"), entry.get("weight", "Wqkv"), entry.get("out", "Y0")
    theta = float(entry.get("rope_theta", 10000.0))
    idt, odt = binding.cap_dtype(binding.operand_dtype), binding.cap_dtype(binding.accum_dtype)
    midt, modt = binding.mlir_dtype(binding.operand_dtype), binding.mlir_dtype(binding.accum_dtype)
    attrs = {"src": x, "weight": weight, "out": out, "rope_theta": theta, "semantic": "rope_qkv", "output_dtype": odt}
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": [
            {"name": x, "role": "input", "shape": [M, K], "dtype": idt},
            {"name": weight, "role": "weight", "shape": [K, N], "dtype": idt},
        ],
        "operation": {"op": "rope_qkv", "attributes": attrs},
        "numeric_policy": _numeric_policy(binding, binding.accum_dtype, None),
        "expected": {
            "instruction_classes": binding.classes_for(op="matmul", output_dtype=odt),
            "modes": entry.get("modes", {"rope": True}),
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L += [
        f'  %{x} = merlin_iface.tensor {{name = "{x}", role = "input"}} : tensor<{M}x{K}x{midt}>',
        f'  %{weight} = merlin_iface.tensor {{name = "{weight}", role = "weight"}} : tensor<{K}x{N}x{midt}>',
        f'  %{weight}_res = merlin_iface.resident_pack %{weight} {{layout = "packed_rhs"}} '
        f": (tensor<{K}x{N}x{midt}>) -> !merlin_iface.resident",
        f"  %acc0 = merlin_iface.matmul %{x}, %{weight}_res "
        f": (tensor<{M}x{K}x{midt}>, !merlin_iface.resident) -> !merlin_iface.acc<{modt}>",
        f'  %H = merlin_iface.commit %acc0 {{name = "H", epilogue = [], output_dtype = "{odt}"}} '
        f": (!merlin_iface.acc<{modt}>) -> tensor<{M}x{N}x{modt}>",
        f'  %{out} = merlin_iface.rope %H {{name = "{out}", theta = {theta} : f64, '
        f'output_dtype = "{odt}"}} : (tensor<{M}x{N}x{modt}>) -> tensor<{M}x{N}x{modt}>',
        f"  merlin_iface.evict %{weight}_res : (!merlin_iface.resident) -> ()",
        "}",
    ]
    return cap, "\n".join(L) + "\n"


def _batched_mx_inputs(
    lhs: str, weight: str, B: int, M: int, H: int, N: int, idt: str, binding: CorpusBinding
) -> list[dict]:
    """Declared leaf operands of a BATCHED matmul; one scale stream per batch where the format has them.

    Same reasoning as :func:`_matmul_inputs` -- the elements alone are half the operand -- with the batch
    dimension leading, because each batch is an independent GEMM with its own block scales."""
    inputs = [
        {"name": weight, "role": "weight", "shape": [B, H, N], "dtype": idt},
        {"name": lhs, "role": "input", "shape": [B, M, H], "dtype": idt},
    ]
    blk = binding.scale_block if is_block_scaled(binding.operand_dtype) else None
    if blk and H % blk == 0:
        g = H // blk
        inputs += [
            {
                "name": f"{lhs}_scale",
                "role": "scale",
                "scale_of": lhs,
                "block": blk,
                "shape": [B, g, M],
                "dtype": "e8m0",
            },
            {
                "name": f"{weight}_scale",
                "role": "scale",
                "scale_of": weight,
                "block": blk,
                "shape": [B, g, N],
                "dtype": "e8m0",
            },
        ]
    return inputs


def build_gemv_batched(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """A batched contraction (op == gemv_batched): B independent GEMMs ``A_b[M,H] @ W_b[H,N]``, output
    preserving source-visible rank as ``[B, M, N]``. Interface presents the batched tensors + a batched
    matmul op; a target may iterate the B tiles internally, but may not flatten the operation's ABI.

    DATATYPE-AGNOSTIC, and it was not. It was written for the block-scaled datapath and declared
    ``block_scale = "e8m0"`` unconditionally, so the only rank-3 capsule this corpus could produce was
    an MX one. That is what made ``contraction.batched`` an unfillable requirement on every integer and
    fp8 target: not a missing rewrite, a missing golden and an operand declaration that assumed one
    datapath. The block-scale attribute and the scale streams now appear only where the operand format
    actually carries them (``is_block_scaled``), exactly as ``_batched_mx_inputs`` already decided the
    scale operands."""
    D = binding.tile_dim
    B = int(entry.get("B", 2))
    M = entry.get("M", entry.get("M_tiles", 1) * D)
    H = entry.get("H", entry.get("K", 2 * D))
    N = entry.get("N", D)
    lhs, weight, out = entry.get("lhs", "A0"), entry.get("weight", "W"), entry.get("out", "Y0")
    idt, odt = binding.cap_dtype(binding.operand_dtype), binding.cap_dtype(binding.accum_dtype)
    midt, modt = binding.mlir_dtype(binding.operand_dtype), binding.mlir_dtype(binding.accum_dtype)
    scaled = is_block_scaled(binding.operand_dtype)
    attrs = {"lhs": lhs, "weight": weight, "out": out, "batch": B, "semantic": "gemv_batched", "output_dtype": odt}
    if scaled:
        attrs["block_scale"] = "e8m0"
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": _batched_mx_inputs(lhs, weight, B, M, H, N, idt, binding),
        "operation": {"op": "gemv_batched", "attributes": attrs},
        "numeric_policy": _numeric_policy(binding, binding.accum_dtype, None),
        "expected": {
            "instruction_classes": binding.classes_for(op="matmul", output_dtype=odt),
            "modes": entry.get("modes", {}),
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L += [
        f'  %{lhs} = merlin_iface.tensor {{name = "{lhs}", role = "input"}} : tensor<{B}x{M}x{H}x{midt}>',
        f'  %{weight} = merlin_iface.tensor {{name = "{weight}", role = "weight"}} : tensor<{B}x{H}x{N}x{midt}>',
    ]
    _blk = binding.scale_block if is_block_scaled(binding.operand_dtype) else None
    if _blk and H % _blk == 0:
        # The batched form carries one scale stream per batch: the op declares `block_scale = "e8m0"`
        # already, and these are the streams that attribute refers to.
        _g = H // _blk
        L += [
            f'  %{lhs}_scale = merlin_iface.tensor {{name = "{lhs}_scale", role = "scale", '
            f'scale_of = "{lhs}", block = {_blk} : i64}} : tensor<{B}x{_g}x{M}xi8>',
            f'  %{weight}_scale = merlin_iface.tensor {{name = "{weight}_scale", role = "scale", '
            f'scale_of = "{weight}", block = {_blk} : i64}} : tensor<{B}x{_g}x{N}xi8>',
        ]
    _bs = 'block_scale = "e8m0", ' if scaled else ""
    L += [
        f'  %{out} = merlin_iface.matmul_batched %{lhs}, %{weight} {{name = "{out}", batch = {B} : i64, '
        f'{_bs}output_dtype = "{odt}"}} '
        f": (tensor<{B}x{M}x{H}x{midt}>, tensor<{B}x{H}x{N}x{midt}>) -> "
        f"tensor<{B}x{M}x{N}x{modt}>",
        "}",
    ]
    return cap, "\n".join(L) + "\n"


def build_conv2d(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """A conv2d capsule (op == conv2d): NHWC IFM and a weight laid out ``[tap_h, tap_w, channel] x Cout``
    (``[KH*KW*Ci, Cout]``), output ``[Ho*Wo, Cout]``. Reuses the runtime's canonical conv geometry so the golden
    (capsule_golden conv2d branch) and the harness agree. Native operand dtype (e.g. int8)."""
    from merlin.runtime.commandbuffer import conv_out_dims

    ifm, weight, out = entry.get("ifm", "IFM"), entry.get("weight", "W"), entry.get("out", "Y0")
    ci = entry.get("ci", entry.get("Cin", 4))
    cout = entry.get("N", entry.get("Cout", binding.tile_dim))
    H, W = entry.get("Himg", 8), entry.get("Wimg", 8)
    kh, kw = entry.get("kh", 3), entry.get("kw", 3)
    stride = list(entry.get("stride", [1, 1]))
    padding = list(entry.get("padding", [0, 0, 0, 0]))
    dilation = list(entry.get("dilation", [1, 1]))
    Ho, Wo = conv_out_dims(H, W, kh, kw, stride, padding, dilation)
    Kdim = kh * kw * ci
    epilogue = list(entry.get("epilogue", []))
    output_dtype = _resolve_output_dtype(
        binding,
        epilogue,
        entry,
        available_operand_roles=frozenset({"bias"})
        if any(stage in _BIAS_STAGES for stage in epilogue)
        else frozenset(),
    )
    idt, odt = binding.cap_dtype(binding.operand_dtype), binding.cap_dtype(output_dtype)
    midt, modt = binding.mlir_dtype(binding.operand_dtype), binding.mlir_dtype(output_dtype)
    attrs = {
        "ifm": ifm,
        "weight": weight,
        "out": out,
        "ci": ci,
        "kh": kh,
        "kw": kw,
        "stride": stride,
        "padding": padding,
        "dilation": dilation,
        "layout": "nhwc",
        "epilogue": epilogue,
        "output_dtype": odt,
        "semantic": "conv2d",
    }
    # A pooling epilogue is fused onto the conv's store path (the fused conv loop takes the window and
    # stores the pooled result), so it rides on this op's own attributes. ``pool_in_dims`` is DERIVED
    # from the conv's output extent rather than declared: the golden sees only the flat [N*Ho*Wo, Co]
    # product and has to trust the declaration, so deriving it is what keeps the golden and the
    # simulator pooling the same image. The result extent below is the POOLED one.
    pool_attrs, out_rows = _pool_epilogue(entry, rows=Ho * Wo, in_dims=(Ho, Wo), op="conv2d")
    attrs.update(pool_attrs)
    requant_shift = requant_shift_for(entry, binding, epilogue, op="conv2d")
    if requant_shift is not None:
        attrs["requant_shift"] = requant_shift
    # THE READOUT A CONVOLUTION SHARES WITH A CONTRACTION. A bias per output channel and the f32
    # multiplier are what every quantized CNN layer carries, and this builder used to drop both: the
    # bias had no operand, and an `acc_scale` stage was emitted with no multiplier, which every engine
    # then read as 1.0. A stage with no parameter is refused here, where the entry is still in hand.
    bias, bias_dt = _bias_operand(entry, epilogue, cout, binding, "conv2d")
    if bias:
        attrs["bias"] = bias
    from merlin.targetgen.contract import matmul_interface as MSE

    readout = MSE.acc_scale_parameters(entry, epilogue, cout, op=entry.get("name", "conv2d"))
    attrs.update(readout)
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "public"),
        "interface_mlir": "capsule.interface.mlir",
        "inputs": [
            {"name": weight, "role": "weight", "shape": [Kdim, cout], "dtype": idt},
            {"name": ifm, "role": "input", "shape": [1, H, W, ci], "dtype": idt},
            *([{"name": bias, "role": "bias", "shape": [cout], "dtype": bias_dt}] if bias else []),
        ],
        "operation": {"op": "conv2d", "attributes": attrs},
        "numeric_policy": _numeric_policy(binding, output_dtype, entry.get("acc_scale")),
        "expected": {
            "instruction_classes": binding.classes_for(
                op="conv2d", output_dtype=odt, epilogue=epilogue, movement=False
            ),
            # One array tile of depth is a single product: only a deeper window has partial sums to add.
            "modes": dict(entry["modes"])
            if "modes" in entry
            else {"conv2d": True, "k_accumulate": Kdim > binding.tile_dim},
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    epi = ", ".join(f'"{e}"' for e in epilogue)
    L = _iface_prelude(binding.target, entry.get("comment", ""))
    L += [
        f'  %{ifm} = merlin_iface.tensor {{name = "{ifm}", role = "input"}} : tensor<1x{H}x{W}x{ci}x{midt}>',
        f'  %{weight} = merlin_iface.tensor {{name = "{weight}", role = "weight"}} : tensor<{Kdim}x{cout}x{midt}>',
        *(
            [
                f'  %{bias} = merlin_iface.tensor {{name = "{bias}", role = "bias"}} : '
                f"tensor<{cout}x{binding.mlir_dtype(binding.accum_dtype)}>"
            ]
            if bias
            else []
        ),
        f'  %{weight}_res = merlin_iface.resident_pack %{weight} {{layout = "packed_conv_rhs"}} '
        f": (tensor<{Kdim}x{cout}x{midt}>) -> !merlin_iface.resident",
        f"  %{out} = merlin_iface.conv2d %{ifm}, %{weight}_res {{kernel = [{kh}, {kw}, {ci}, {cout}], "
        f"stride = [{stride[0]}, {stride[1]}], padding = [{padding[0]}, {padding[1]}, {padding[2]}, {padding[3]}], "
        f'dilation = [{dilation[0]}, {dilation[1]}], name = "{out}", epilogue = [{epi}], '
        f'output_dtype = "{odt}"'
        + (f", requant_shift = {requant_shift} : i64" if requant_shift is not None else "")
        + MSE.acc_scale_mlir_attrs(readout)
        + (f', bias = "{bias}"' if bias else "")
        + f', layout = "nhwc"{_pool_mlir_attrs(pool_attrs)}}} '
        f": (tensor<1x{H}x{W}x{ci}x{midt}>, !merlin_iface.resident) -> tensor<{out_rows}x{cout}x{modt}>",
        f"  merlin_iface.evict %{weight}_res : (!merlin_iface.resident) -> ()",
        "}",
    ]
    return cap, "\n".join(L) + "\n"


def build_host_island_seam(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """Two identical contractions with an optional, explicit host-only map between them.

    This is a standard linalg-on-tensors program, not a target command dialect.  The first contraction
    widens into the declared accumulator type, an identical saturating narrow is tagged as an
    accelerator epilogue in both members, and only the ``island`` member applies a scalar XOR before
    the second contraction.  Consequently the pair has identical external operands, contraction work,
    and requantization; its sole semantic difference is the host region whose placement it measures.

    The builder is integer-datapath specific but target-neutral.  Eligibility for actually running the
    mixed program is a separate backend execution-capability gate in the shared performance profile.
    """
    role = str(entry.get("comparison_role") or "")
    transform = str(entry.get("host_transform") or "")
    expected_transform = {"island": "xor_low_bit", "no_island": "none"}
    if role not in expected_transform or transform != expected_transform[role]:
        raise ValueError(
            f"{entry.get('name', 'host_island_seam')}: comparison_role/host_transform must be one of "
            f"{expected_transform}, got {role!r}/{transform!r}"
        )
    idt = binding.cap_dtype(binding.operand_dtype)
    midt = binding.mlir_dtype(binding.operand_dtype)
    adt = binding.cap_dtype(binding.accum_dtype)
    madt = binding.mlir_dtype(binding.accum_dtype)
    if midt != "i8" or madt != "i32":
        raise ValueError(
            f"host_island_seam currently defines exact signed i8->i32 arithmetic; binding declares "
            f"{binding.operand_dtype!r}->{binding.accum_dtype!r}. A different integer format needs "
            f"its own format-generic transform semantics, not a target-name exception"
        )

    M, K = int(entry.get("M", binding.tile_dim)), int(entry.get("K", 2 * binding.tile_dim))
    H, N = int(entry.get("H", binding.tile_dim)), int(entry.get("N", binding.tile_dim))
    if min(M, K, H, N) < 1:
        raise ValueError(f"host_island_seam dimensions must be positive, got M={M} K={K} H={H} N={N}")
    mask = int(entry.get("xor_mask", 1))
    if not (0 < mask < 128):
        raise ValueError(f"host_island_seam xor_mask must be in [1,127], got {mask}")
    a, w0, w1, out = (
        entry.get("lhs", "A0"),
        entry.get("weight0", "W0"),
        entry.get("weight1", "W1"),
        entry.get("out", "Y0"),
    )
    attrs = {
        "lhs": a,
        "weight0": w0,
        "weight1": w1,
        "out": out,
        "M": M,
        "K": K,
        "H": H,
        "N": N,
        "comparison_role": role,
        "host_transform": transform,
        "xor_mask": mask,
        "accelerator_contractions": 2,
        "shared_accelerator_epilogue": "saturating_i32_to_i8",
    }
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "dev"),
        "interface_mlir": "capsule.interface.mlir",
        "linalg_mlir": "capsule.interface.mlir",
        "inputs": [
            {"name": a, "role": "input", "shape": [M, K], "dtype": idt},
            {"name": w0, "role": "weight", "shape": [K, H], "dtype": idt},
            {"name": w1, "role": "weight", "shape": [H, N], "dtype": idt},
        ],
        "operation": {"op": "host_island_seam", "attributes": attrs},
        "numeric_policy": _numeric_policy(binding, binding.accum_dtype, entry.get("acc_scale")),
        "expected": {
            "instruction_classes": binding.classes_for(op="matmul", output_dtype=adt, epilogue=[], movement=False),
            "modes": {"matmul": True, "mixed_lane_whole_program": role == "island"},
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }

    # Standard MLIR only.  The provenance attributes describe placement obligations to any backend;
    # they do not encode a target command or target name. These node identities
    # name the generated direct-IR operations, not an observed framework capture.
    lines = [
        'builtin.module attributes {prov.level = "linalg-on-tensors"} {',
        f"  func.func @forward(%{a}: tensor<{M}x{K}x{midt}>, "
        f"%{w0}: tensor<{K}x{H}x{midt}>, %{w1}: tensor<{H}x{N}x{midt}>) "
        f"-> tensor<{M}x{N}x{madt}> {{",
        f"    %acc0_empty = tensor.empty() : tensor<{M}x{H}x{madt}>",
        f"    %zero_acc0 = arith.constant 0 : {madt}",
        f'    %acc0_init = linalg.fill {{prov.op = "fill", prov.family = "fill"}} '
        f"ins(%zero_acc0 : {madt}) outs(%acc0_empty : tensor<{M}x{H}x{madt}>) "
        f"-> tensor<{M}x{H}x{madt}>",
        f"    %acc0 = linalg.generic {{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, "
        f"affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], "
        f'iterator_types = ["parallel", "parallel", "reduction"]}} '
        f"ins(%{a}, %{w0} : tensor<{M}x{K}x{midt}>, tensor<{K}x{H}x{midt}>) "
        f"outs(%acc0_init : tensor<{M}x{H}x{madt}>) attrs = "
        f'{{prov.region_id = "contraction_0", prov.source_node_ids = ["direct_ir.contraction_0"], '
        f'prov.op = "matmul", prov.family = "contraction"}} {{',
        f"    ^bb_acc0(%lhs: {midt}, %rhs: {midt}, %acc: {madt}):",
        f"      %lhs_wide = arith.extsi %lhs : {midt} to {madt}",
        f"      %rhs_wide = arith.extsi %rhs : {midt} to {madt}",
        f"      %product = arith.muli %lhs_wide, %rhs_wide : {madt}",
        f"      %sum = arith.addi %acc, %product : {madt}",
        f"      linalg.yield %sum : {madt}",
        f"    }} -> tensor<{M}x{H}x{madt}>",
        f"    %narrow_empty = tensor.empty() : tensor<{M}x{H}x{midt}>",
        f"    %lo = arith.constant -128 : {madt}",
        f"    %hi = arith.constant 127 : {madt}",
        f"    %narrow = linalg.generic {{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, "
        f'affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}} '
        f"ins(%acc0 : tensor<{M}x{H}x{madt}>) outs(%narrow_empty : tensor<{M}x{H}x{midt}>) "
        f'attrs = {{prov.region_id = "requant_0", prov.source_node_ids = ["direct_ir.requant_0"], '
        f'prov.op = "requant", '
        f'prov.family = "elementwise_map", prov.placement = "accelerator_epilogue"}} {{',
        f"    ^bb0(%x: {madt}, %unused: {midt}):",
        f"      %clamp_lo = arith.maxsi %x, %lo : {madt}",
        f"      %clamp_hi = arith.minsi %clamp_lo, %hi : {madt}",
        f"      %narrowed = arith.trunci %clamp_hi : {madt} to {midt}",
        f"      linalg.yield %narrowed : {midt}",
        f"    }} -> tensor<{M}x{H}x{midt}>",
    ]
    middle = "%narrow"
    if role == "island":
        lines += [
            f"    %host_empty = tensor.empty() : tensor<{M}x{H}x{midt}>",
            f"    %xor_mask = arith.constant {mask} : {midt}",
            f"    %host = linalg.generic {{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, "
            f'affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}} '
            f"ins(%narrow : tensor<{M}x{H}x{midt}>) outs(%host_empty : tensor<{M}x{H}x{midt}>) "
            f'attrs = {{prov.region_id = "host_island_0", prov.source_node_ids = ["direct_ir.host_island_0"], '
            f'prov.op = "xor_low_bit", '
            f'prov.family = "host_scalar", prov.placement = "host_required"}} {{',
            f"    ^bb1(%x: {midt}, %unused: {midt}):",
            f"      %mapped = arith.xori %x, %xor_mask : {midt}",
            f"      linalg.yield %mapped : {midt}",
            f"    }} -> tensor<{M}x{H}x{midt}>",
        ]
        middle = "%host"
    lines += [
        f"    %acc1_empty = tensor.empty() : tensor<{M}x{N}x{madt}>",
        f"    %zero_acc1 = arith.constant 0 : {madt}",
        f'    %acc1_init = linalg.fill {{prov.op = "fill", prov.family = "fill"}} '
        f"ins(%zero_acc1 : {madt}) outs(%acc1_empty : tensor<{M}x{N}x{madt}>) "
        f"-> tensor<{M}x{N}x{madt}>",
        f"    %result = linalg.generic {{indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, "
        f"affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], "
        f'iterator_types = ["parallel", "parallel", "reduction"]}} '
        f"ins({middle}, %{w1} : tensor<{M}x{H}x{midt}>, tensor<{H}x{N}x{midt}>) "
        f"outs(%acc1_init : tensor<{M}x{N}x{madt}>) attrs = "
        f'{{prov.region_id = "contraction_1", prov.source_node_ids = ["direct_ir.contraction_1"], '
        f'prov.op = "matmul", prov.family = "contraction"}} {{',
        f"    ^bb_acc1(%lhs: {midt}, %rhs: {midt}, %acc: {madt}):",
        f"      %lhs_wide = arith.extsi %lhs : {midt} to {madt}",
        f"      %rhs_wide = arith.extsi %rhs : {midt} to {madt}",
        f"      %product = arith.muli %lhs_wide, %rhs_wide : {madt}",
        f"      %sum = arith.addi %acc, %product : {madt}",
        f"      linalg.yield %sum : {madt}",
        f"    }} -> tensor<{M}x{N}x{madt}>",
        f"    func.return %result : tensor<{M}x{N}x{madt}>",
        "  }",
        "}",
    ]
    return cap, "\n".join(lines) + "\n"


def scope_chain_region_ops(families: list[str]) -> list[str]:
    """Exact operations emitted by the current standalone scope-chain writer.

    This is an emitter inventory, not a semantic equivalence rule for captured
    source operations. Phase 0 must compare against it before selecting a
    source-derived performance cohort.
    """
    if not (
        isinstance(families, list)
        and len(families) >= 3
        and families[:2] == ["movement", "contraction"]
        and all(family == "elementwise_map" for family in families[2:])
    ):
        raise ValueError("scope_chain needs a movement/contraction/elementwise-map+ family list")
    return ["transpose", "matmul", *(["add"] * (len(families) - 2))]


def build_scope_chain(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """A priced contraction in a requirement-selected movement/contraction/map chain.

    The transpose and scalar maps are real tensor regions, not command-buffer
    annotations. Only the contraction contributes MACs. This member makes no claim
    about epilogue fusion or carried configuration; those have separate functional
    witnesses derived from the selected requirements.
    """
    idt = binding.cap_dtype(binding.operand_dtype)
    midt = binding.mlir_dtype(binding.operand_dtype)
    adt = binding.cap_dtype(binding.accum_dtype)
    madt = binding.mlir_dtype(binding.accum_dtype)
    if not (
        midt.startswith("i")
        and midt[1:].isdigit()
        and madt.startswith("i")
        and madt[1:].isdigit()
        and int(madt[1:]) > int(midt[1:])
    ):
        raise ValueError(
            f"scope_chain supports signed integer operands with a wider accumulator; "
            f"binding declares {binding.operand_dtype!r}->{binding.accum_dtype!r}"
        )
    families = entry.get("scope_families")
    region_ops = scope_chain_region_ops(families)
    map_count = len(families) - 2
    M, K, N = (int(entry.get(axis, binding.tile_dim)) for axis in ("M", "K", "N"))
    if min(M, K, N) < 1:
        raise ValueError("scope_chain extents must be positive")
    a, w, out = entry.get("lhs", "A0"), entry.get("weight", "W"), entry.get("out", "Y0")
    attrs = {
        "lhs": a,
        "weight": w,
        "out": out,
        "M": M,
        "K": K,
        "N": N,
        "scope_families": list(families),
        "scope_region_ops": region_ops,
        "scope_signature": " -> ".join(families),
        "map_count": map_count,
        "output_dtype": adt,
    }
    cap = {
        "name": entry["name"],
        "kind": entry["kind"],
        "source_role": entry["source_role"],
        "source_reference": entry["source_reference"],
        "label": entry.get("label", "dev"),
        "interface_mlir": "capsule.interface.mlir",
        "linalg_mlir": "capsule.interface.mlir",
        "inputs": [
            {"name": a, "role": "input", "shape": [M, K], "dtype": idt},
            {"name": w, "role": "weight", "shape": [N, K], "dtype": idt},
        ],
        "operation": {"op": "scope_chain", "attributes": attrs},
        "numeric_policy": _numeric_policy(binding, binding.accum_dtype, None),
        "expected": {
            "instruction_classes": binding.classes_for(op="matmul", output_dtype=adt, epilogue=[], movement=True),
            "modes": {"matmul": True},
        },
        "required_oracle_tiers": list(binding.tiers),
        "vcs": "optional",
        "firesim": "optional",
    }
    lines = [
        'builtin.module attributes {prov.level = "linalg-on-tensors"} {',
        f"  func.func @forward(%{a}: tensor<{M}x{K}x{midt}>, "
        f"%{w}: tensor<{N}x{K}x{midt}>) -> tensor<{M}x{N}x{madt}> {{",
        f"    %wt_empty = tensor.empty() : tensor<{K}x{N}x{midt}>",
        f"    %wt = linalg.transpose ins(%{w} : tensor<{N}x{K}x{midt}>) "
        f"outs(%wt_empty : tensor<{K}x{N}x{midt}>) permutation = [1, 0]",
        f"    %zero = arith.constant 0 : {madt}",
        f"    %acc_init = arith.constant dense<0> : tensor<{M}x{N}x{madt}>",
        "    %acc = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d2)>, "
        "affine_map<(d0, d1, d2) -> (d2, d1)>, affine_map<(d0, d1, d2) -> (d0, d1)>], "
        'iterator_types = ["parallel", "parallel", "reduction"]} '
        f"ins(%{a}, %wt : tensor<{M}x{K}x{midt}>, tensor<{K}x{N}x{midt}>) "
        f"outs(%acc_init : tensor<{M}x{N}x{madt}>) "
        'attrs = {prov.region_id = "contraction_0", prov.op = "matmul", prov.family = "contraction"} {',
        f"    ^bb0(%lhs: {midt}, %rhs: {midt}, %old: {madt}):",
        f"      %lhs_wide = arith.extsi %lhs : {midt} to {madt}",
        f"      %rhs_wide = arith.extsi %rhs : {midt} to {madt}",
        f"      %product = arith.muli %lhs_wide, %rhs_wide : {madt}",
        f"      %sum = arith.addi %old, %product : {madt}",
        f"      linalg.yield %sum : {madt}",
        f"    }} -> tensor<{M}x{N}x{madt}>",
    ]
    previous = "%acc"
    for index in range(map_count):
        result = f"%map{index}"
        lines += [
            f"    %map{index}_empty = tensor.empty() : tensor<{M}x{N}x{madt}>",
            f"    %step{index} = arith.constant 1 : {madt}",
            "    " + result + " = linalg.generic {indexing_maps = ["
            "affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], "
            'iterator_types = ["parallel", "parallel"]} '
            f"ins({previous} : tensor<{M}x{N}x{madt}>) "
            f"outs(%map{index}_empty : tensor<{M}x{N}x{madt}>) "
            f'attrs = {{prov.region_id = "map_{index}", prov.op = "add", prov.family = "elementwise"}} {{',
            f"    ^bb{index + 1}(%x: {madt}, %unused: {madt}):",
            f"      %mapped = arith.addi %x, %step{index} : {madt}",
            f"      linalg.yield %mapped : {madt}",
            f"    }} -> tensor<{M}x{N}x{madt}>",
        ]
        previous = result
    lines += [f"    func.return {previous} : tensor<{M}x{N}x{madt}>", "  }", "}"]
    return cap, "\n".join(lines) + "\n"


# op -> builder, for the driver to dispatch on the entry's declared op.
BUILDERS: dict[str, Callable[[dict, CorpusBinding], tuple[dict, str]]] = {
    "matmul": build_matmul,
    "linear": build_matmul,
    "fused_matmul_bias": build_matmul,
    "bias_add": build_bias_add,
    "residual_add": build_residual_add,
    # THE CAPTURE'S OWN SPELLING FOR THE SAME REGION, and the reason it needs one. `add` is what a
    # captured model's `prov.op` says for two quantized activations summed elementwise -- 16 such
    # regions on a captured ResNet-50, every one of them left on the host. It reached a capsule only
    # through the PyTorch writer, which the generator refuses outside the float regime, so on an
    # INTEGER target the op a deployable model actually contains could not be written at all: no
    # capsule could demand the work, so no backend could be failed for skipping it.
    #
    # It is the one family of the four the ABI contract's `host_refusal_evidence` adjudicates with a
    # FACET (`readout_facet.operand_sum`) rather than with an epilogue stage -- i.e. the one that has a
    # standalone witness on the device and therefore earns a standalone builder. The other three
    # (quantize, minmax, pool) are readout STAGES there, and a standalone builder for them would
    # declare a capability no target in this repo evidences.
    "add": build_residual_add,
    "residual_seam": build_residual_seam,
    "resident_reuse": build_resident_reuse,
    "movement": build_movement,
    "concat": build_concat,
    "insert_slice": build_insert_slice,
    "fill": build_fill,
    "attention_qk": build_attention_qk,
    "rmsnorm": build_rmsnorm,
    "conv2d": build_conv2d,
    "attention_mx": build_attention_mx,
    "rmsnorm_qkv": build_rmsnorm_qkv,
    "rope_qkv": build_rope_qkv,
    "gemv_batched": build_gemv_batched,
    "host_island_seam": build_host_island_seam,
    "scope_chain": build_scope_chain,
}


def build_component_program(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """Independent typed DAGs use the same builder/writer admission path."""
    from .component_program import build as build_program

    return build_program(entry, binding)


BUILDERS["component_program"] = build_component_program


def activation_matmul_program(entry: dict, binding: CorpusBinding) -> dict:
    """The typed DAG of an activation x activation contraction whose result feeds a reshape.

    Both operands are runtime ``input`` tensors in the operand dtype: no stored weight, so nothing can
    be packed or made resident ahead of the call, and no scale stream, because a host epilogue applies
    the scales. The product accumulates in the accumulator dtype and is published through a row-major
    reshape to ``[N, M]``, so the contraction's consumer is data movement rather than a readout stage.
    """
    D = binding.tile_dim
    M = entry.get("M", entry.get("M_tiles", 1) * D)
    K = entry.get("K", entry.get("K_tiles", 1) * D)
    N = entry.get("N", entry.get("N_tiles", 1) * D)
    if any(type(extent) is not int or extent < 1 for extent in (M, K, N)):
        raise ValueError(f"{entry.get('name')}: activation matmul needs resolved positive M, K and N")
    from .component_program import SCHEMA_V2

    lhs, rhs, out = entry.get("lhs", "A0"), entry.get("rhs", "B0"), entry.get("out", "Y0")
    return {
        "schema": SCHEMA_V2,
        "inputs": [
            {"name": lhs, "role": "input", "shape": [M, K], "dtype": "operand"},
            {"name": rhs, "role": "input", "shape": [K, N], "dtype": "operand"},
        ],
        "nodes": [
            {"name": "product", "op": "matmul", "inputs": [lhs, rhs]},
            {"name": "moved", "op": "reshape", "inputs": ["product"], "shape": [N, M]},
        ],
        "outputs": [{"name": out, "value": "moved"}],
    }


def build_activation_matmul(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """An activation x activation contraction followed by a reshape (op == activation_matmul).

    Written as the generic component program so the reference is the independent exact integer
    evaluator and the written program is screened operation by operation like any captured source.
    """
    return build_component_program({**entry, "program": activation_matmul_program(entry, binding)}, binding)


BUILDERS["activation_matmul"] = build_activation_matmul
BUILDERS["movement_chain"] = build_movement_chain  # select / split / select_scatter as short movement programs (movement_chain_capsule)
BUILDERS["conv_backward_spatial"] = build_conv_backward_spatial  # 3x3 padded conv grads incl. the fold (conv_backward_spatial_capsule)
BUILDERS["conv_backward"] = build_conv_backward  # pointwise conv grads: dX, dW, db (conv_backward_capsule)
BUILDERS["prefix_sum"] = build_prefix_sum  # inclusive scan down the outer axis (prefix_sum_capsule)
BUILDERS["tensor_sub"] = build_tensor_sub  # Y = X0 - X1 over two operands, weights (1, -1) (tensor_sub_capsule)
BUILDERS["scalar_affine"] = build_scalar_affine  # y = weight * x + bias with literal immediates (scalar_affine_capsule)
BUILDERS["column_sum"] = build_column_sum  # an integer standalone sum reduction (column_sum_capsule)
BUILDERS["window_sum"] = build_window_sum  # exact window sums with one readout: mean / avg pools (window_sum_capsule)

#: Builders whose capsule is a generic component program derived from the entry's own extents.
#: A component program is signed-integer only (``component_program._integer_dtype``), so these ops are
#: gradeable only in the integer regime.
COMPONENT_PROGRAM_SOURCES: dict[str, Callable[[dict, CorpusBinding], dict]] = {
    "activation_matmul": activation_matmul_program,
    "column_sum": column_sum_program,
    "scalar_affine": scalar_affine_program,
    "tensor_sub": tensor_sub_program,
    "prefix_sum": prefix_sum_program,
    "conv_backward": conv_backward_program,
}


def entry_component_program(entry: dict, binding: CorpusBinding) -> dict | None:
    """The typed component program an entry will be written as, or ``None`` when it is not one."""
    op = entry.get("op")
    if op == "component_program":
        return entry.get("program")
    source = COMPONENT_PROGRAM_SOURCES.get(str(op))
    return source(entry, binding) if source is not None else None


#: Capsule kind -> the generalization axis it probes. A fact about what the capsule tests, not an
#: opinion about it, so it is derived rather than re-typed on every entry.
_AXIS_BY_KIND: dict[str, str] = {"isa": "seen", "layer": "composition", "model_slice": "composition", "model": "model"}


def _fused_families(entry: dict, family: str | None, binding: CorpusBinding) -> tuple[set, set]:
    """``(families this capsule's epilogue exercises, stage names that did not resolve)``.

    Empty for a capsule with no epilogue: a plain contraction must not claim the epilogue cell, or every
    capsule in the corpus would cover a family none of them exercises.
    """
    from merlin.targetgen import semantic_families as _sf

    stages = [str(s) for s in (entry.get("epilogue") or []) if s]
    if not stages or not family:
        return set(), set()
    try:
        from merlin.targetgen.eligibility import capability_map_for_target

        cap_map = capability_map_for_target(getattr(binding, "target", "") or "")
    except Exception:  # noqa: BLE001 — unresolvable manifest
        return set(), set()
    fused, unresolved = set(), set()
    for stage in stages:
        sfam = _sf.from_op(stage)
        if sfam is None:
            unresolved.add(stage)
            continue
        # Any declared row fused behind this capsule's family counts: a family declared both fused and
        # standalone (for a narrower reduction kind) folds its `composed_with` away, yet the fused row is
        # still the capability this epilogue exercises.
        from merlin.targetgen.compute_units import fused_producers

        if family in fused_producers(cap_map.get(sfam)):
            fused.add(sfam)
    return fused, unresolved


from .composition_capsules import build_composition

BUILDERS["composition_program"] = build_composition


def build(entry: dict, binding: CorpusBinding) -> tuple[dict, str]:
    """Build an operation and enforce the shared palette, epilogue and stimulus contract."""
    from .corpus_builder import build_entry

    return build_entry(entry, binding, builders=BUILDERS, semantic_block=_semantic_block)
