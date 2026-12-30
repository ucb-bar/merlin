"""Check serialized decoder declarations against reductions, then count each storage plane."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from merlin.common.digest import canonical_sha256

from ..views import Record
from .blocks import PackedFormat, PackedLayout
from .declarations import BinaryFloat, Codebook

if TYPE_CHECKING:
    from ..model import Design


def _format(row: Record, operand: Record, rule: Record) -> PackedFormat:
    """Reconstruct the typed format. Derived widths and selector metadata must round-trip."""
    mesh = row["decoder_meshes"]
    if not isinstance(mesh, list) or not mesh:
        raise ValueError("expected a list of decoder meshes")
    direct = row["elements_per_byte"] == 1
    # With one value per byte either packing axis produces the same offsets.
    layout = (PackedLayout(activation="rows", weight="columns") if direct else
              PackedLayout(activation=rule["activation_pairs"], weight=rule["weight_pairs"]))
    native = Codebook.from_record(row["native_codebook"]) if "native_codebook" in row else None
    tile = Codebook.from_record(rule["tile_codebook"]) if "tile_codebook" in rule else None
    fmt = PackedFormat(row["name"], BinaryFloat.from_record(operand), row["config_code"], row["elements_per_byte"],
                       tuple(mesh), layout, native=native, tile=tile)
    if "alternate_operand" in row:
        other = row["alternate_operand"]
        if (not isinstance(other, dict) or set(other) != {"name", "bits", "bias", "availability"}
                or other["availability"] != "disabled" or not isinstance(other["name"], str)
                or not other["name"].strip() or type(other["bits"]) is not int or not 1 <= other["bits"] <= 64
                or type(other["bias"]) is not int):
            raise ValueError("expected a disabled alternate operand")
    active = {k: v for k, v in row.items() if k != "alternate_operand"}
    if canonical_sha256(fmt.record()) != canonical_sha256(active):
        raise ValueError("stored code widths or codebook disagree with the packed format")
    if not direct:
        stride = rule.get("codebook_bytes_per_pair")
        if (type(rule.get("execute_format")) is not int or type(stride) is not int or stride != fmt.codebook_bytes
                or (tile and tile.group_size != fmt.elements_per_byte)):
            raise ValueError("tile codebook must match the packed reduction")
    return fmt


def packed_reductions(numerics: Record) -> dict[str, PackedFormat]:
    """Resolve decoder selectors and operand types without relying on format or mapping names."""
    policy = numerics["policy"]
    reductions = numerics["reductions"]
    if "projection_formats" not in policy:
        if any("tile_codebook" in r["policy"] for r in reductions.values()
               if isinstance(r, dict) and isinstance(r.get("policy"), dict)):
            raise ValueError("tile codebook requires a decoder")
        return {}
    rows = policy["projection_formats"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty projection format catalog")
    formats: dict[str, PackedFormat] = {}
    names: set[str] = set()
    codes: set[int] = set()
    try:
        for row in rows:
            if not isinstance(row, dict) or not row:
                raise ValueError("expected a packed format descriptor")
            if row["name"] in names or row["config_code"] in codes:
                raise ValueError("duplicate packed format or selector")
            names.add(row["name"])
            codes.add(row["config_code"])
            found = False
            for key, reduction in reductions.items():
                rule = reduction.get("policy", {})
                if row["elements_per_byte"] == 1:
                    if "execute_format" in rule or "activation" not in rule or "weight" not in rule:
                        continue
                elif rule.get("execute_format") != row["config_code"]:
                    continue
                operand = numerics["formats"][reduction["operand"]]
                if row["operand"] != {"name": operand.get("name"), "bits": operand["bits"]}:
                    continue
                if key in formats:
                    raise ValueError(f"{key}: ambiguous packed reduction")
                formats[key] = _format(row, operand, rule)
                found = True
            if not found:
                raise ValueError("packed decoder has no matching reduction and operand")
        if policy.get("selected_projection") not in names:
            raise ValueError("unknown selected projection")
        if any(key not in formats and "execute_format" in r.get("policy", {}) for key, r in reductions.items()):
            raise ValueError("packed reduction has no matching decoder")
        scale = policy["operand_scale"]
        if (type(policy["scale_block"]) is not int or policy["scale_block"] < 1
                or type(scale["elements"]) is not int or scale["elements"] != policy["scale_block"]
                or type(scale["nonfinite_code"]) is not int or scale["nonfinite_code"] != 255):
            raise ValueError("expected one byte per declared scale block")
    except (AttributeError, TypeError, KeyError) as error:
        raise ValueError(f"invalid packed format or reduction ({error})") from error
    return formats


@dataclass(frozen=True)
class InputPlanes:
    """Two distinct representations of one input. Only codes occupy the operand store."""

    codes: int
    scales: int
    native_tables: int
    virtual_tables: int

    def record(self) -> Record:
        return {**asdict(self), "virtual_bytes": self.codes + self.scales + self.virtual_tables}


def input_planes(design: Design, mapping: str, shape: tuple[int, int, int]) -> tuple[InputPlanes, InputPlanes] | None:
    row = design.software["mappings"][mapping]
    fmt = packed_reductions(design.numerics).get(row["reduction"])
    if not fmt:
        return None
    m, n, k = shape
    group = design.numerics["policy"]["scale_block"]

    def plane(role: str, rows: int, columns: int, extent: int) -> InputPlanes:
        codes = fmt.packing.storage(role, rows, columns, fmt.elements_per_byte)
        scales = extent * ((k + group - 1) // group)
        return InputPlanes(codes, scales, fmt.native.storage(extent) if fmt.native else 0,
                           fmt.tile.storage(extent) if fmt.tile else 0)

    return plane("activation", m, k, m), plane("weight", k, n, n)


def launch_storage(design: Design, mapping: str, shape: tuple[int, int, int]) -> Record:
    """Check all planes for one aligned launch using the current mapping's storage bindings."""
    try:
        return _window(design, mapping, shape)
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError(f"{mapping}: incomplete product window ({error})") from error


def _window(design: Design, mapping: str, shape: tuple[int, int, int]) -> Record:
    """Check a full reduction window. A mathematical step may cover only part of it."""
    from ..hardware.windows import ResultPanels

    m, n, k = shape
    if any(type(d) is not int or d < 1 for d in shape):
        raise ValueError("expected positive launch dimensions")
    row = design.software["mappings"][mapping]
    operand, result = (design.memory(row[role]) for role in ("operand_storage", "result_storage"))
    config = design.software["configuration"]
    profile = config["native_projection"]
    storage = profile["loop_storage"]
    layout = ResultPanels(**storage["result_panels"])
    scale_bits = storage["scale_count_bits"]
    dim = config["mesh_dim"]
    group = design.numerics["policy"]["scale_block"]
    fmt = packed_reductions(design.numerics)[row["reduction"]]
    reduction = design.numerics["reductions"][row["reduction"]]
    result_bits = design.numerics["formats"][reduction["accumulator"]]["bits"]
    limits = (dim, scale_bits, profile["k_multiple"], storage["scratchpad_halves"], storage["accumulator_halves"],
              storage["scale_elements_per_half"], storage["codebook_tables_per_half"])
    if (any(type(v) is not int or v < 0 for v in limits) or not dim or not 1 <= scale_bits <= 64
            or profile["k_multiple"] != group or not storage["scale_elements_per_half"]
            or layout.columns * layout.rows_per_word * result_bits > 8 * result["row_bytes"]
            or storage["scratchpad_halves"] != 2 or storage["accumulator_halves"] != 2
            or row["operand_storage"] == row["result_storage"]):
        raise ValueError("incompatible product window geometry")
    inputs = input_planes(design, mapping, shape)
    assert inputs is not None
    data_rows = sum((p.codes + operand["row_bytes"] - 1) // operand["row_bytes"] for p in inputs)
    result_rows = layout.words(m, n)
    scale_rows = (k + group - 1) // group
    reasons = []
    if dim not in fmt.decoder_meshes or any(size % (dim * fmt.elements_per_byte) for size in (m, n)):
        reasons.append("decoder geometry")
    # Shared panels combine two narrow column tiles before folding. Only the final pair may be partial.
    column_tiles = (n + 2 * dim - 1) // (2 * dim)
    if layout.full_column_groups and column_tiles * (2 * dim) % layout.columns:
        reasons.append("incomplete result panel")
    if k % group:
        reasons.append("incomplete scale group")
    if scale_rows >= 1 << scale_bits:
        reasons.append("scale row counter")
    if data_rows > operand["rows"] // 2:
        reasons.append("operand half")
    if result_rows > result["rows"] // 2:
        reasons.append("accumulator half")
    if max(p.scales for p in inputs) > storage["scale_elements_per_half"]:
        reasons.append("scale half")
    if fmt.native:
        limit = storage["codebook_tables_per_half"]
        if any(p.native_tables > limit * fmt.native.table_bytes for p in inputs):
            reasons.append("native codebook half")
        if any(p.virtual_tables > limit * fmt.codebook_bytes for p in inputs):
            reasons.append("virtual codebook half")
    return {"mnk": list(shape), "operand_rows": data_rows, "result_rows": result_rows, "scale_rows": scale_rows,
            "result_reserved_bytes": result_rows * result["row_bytes"],
            "activation": inputs[0].record(), "weight": inputs[1].record(), "fits": not reasons, "reasons": reasons}
