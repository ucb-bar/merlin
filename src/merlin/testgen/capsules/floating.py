"""Capture applicable finite products for standalone experiments and OOT suites."""

from pathlib import Path

from merlin.common.digest import sha256_file
from merlin.testgen.quantization.floating import capsule_recipe, capture


def capture_finite_cases(
    design,
    mapping: str,
    destinations: dict[str, Path],
    *,
    seed=11,
    split=None,
    tail_mnk=None,
    pad_tail=False,
):
    """Capture requested, applicable cases and return the origin of each.

    A fixed-tile consumer may request padded tail inputs. Otherwise the exported
    function retains the logical padding and crop for the compiler to lower.
    """
    import numpy as np

    from merlin.testgen.quantization.rounding import rounding_inputs
    from merlin.testgen.quantization.row_pair import capture_rows
    from merlin.testgen.quantization.tail import capture_tail

    recipe = capsule_recipe(design, mapping)
    m, n, k = recipe["tile_mnk"]
    origins = {}
    for name, folder in destinations.items():
        origin = {"mapping": mapping, "kind": "torchao_float"}
        if name == "basic":
            capture(design, mapping, folder, seed=seed)
        elif name == "rounding":
            inputs = rounding_inputs(recipe)
            if inputs is None:
                continue
            capture(design, mapping, folder, logical_inputs=inputs)
            origin["boundary"] = "rounding"
        elif name == "tail":
            if not recipe["transpose_weights"] or min(m, n, k) < 2:
                continue
            # An asymmetric crop catches an interchange of the two output axes.
            rows, cols, depth = tail_mnk or (m - 1, n // 2, k - 1)
            if not (
                0 < rows <= m
                and 0 < cols <= n
                and 0 < depth <= k
                and (rows < m or cols < n)
            ):
                raise ValueError("expected a cropped tail within the selected tile")
            rng = np.random.default_rng(seed)
            a = rng.integers(-2, 3, (rows, depth)).astype(np.float32)
            b = rng.integers(-2, 3, (depth, cols)).astype(np.float32)
            if pad_tail:
                padded = (
                    np.pad(a, ((0, m - rows), (0, k - depth))),
                    np.pad(b, ((0, k - depth), (0, n - cols))),
                )
                capture(design, mapping, folder, logical_inputs=padded)
            else:
                capture_tail(design, mapping, folder, a, b)
                origin["kind"] = "torchao_float_tail"
            origin["logical_mnk"] = [rows, cols, depth]
        elif name in ("shared", "distinct"):
            if not recipe["transpose_weights"] or m < 2:
                continue
            shared = name == "shared"
            capture_rows(
                design, mapping, folder, shared_weights=shared, seed=seed, split=split
            )
            origin.update(kind="torchao_float_rows", shared_weights=shared)
        else:
            raise ValueError(f"unknown finite product case: {name}")
        origins[name] = origin
    return origins


def floating_programs(design, root, mapping, recipe):
    """Use one export for multiple tile samples, then add applicable larger products."""
    from merlin.testgen.quantization.rounding import write_rounding_boundary

    folders = {
        "basic": root / "floating" / mapping,
        "tail": root / "tails" / mapping,
        "shared": root / "rows" / mapping / "shared",
        "distinct": root / "rows" / mapping / "distinct",
    }
    origins = capture_finite_cases(design, mapping, folders)
    if boundary := write_rounding_boundary(folders["basic"], recipe):
        origins["basic"]["rounding_boundary"] = {
            "file": boundary.name,
            "sha256": sha256_file(boundary),
        }
    for name, origin in origins.items():
        yield folders[name], origin

    if recipe["transpose_weights"]:
        from merlin.testgen.quantization.row_tiles import capture_row_tiles

        m, n, k = recipe["tile_mnk"]
        shapes = {
            (case["m"], case["seed"])
            for case in design.application.get("matmuls", ())
            if case["mapping"] == mapping
            and case["n"] == n
            and case["k"] == k
            and case["m"] > m
        }
        # One extra row discriminates correct tail selection when no declared workload covers this rule.
        for rows, seed in sorted(shapes or {(m + 1, 0)}):
            folder = root / "row-tiles" / mapping / f"{rows}-{seed}"
            capture_row_tiles(design, mapping, folder, seed=seed, rows=rows)
            yield (
                folder,
                {
                    "kind": "torchao_float_row_tiles",
                    "mapping": mapping,
                    "logical_mnk": [rows, n, k],
                    "seed": seed,
                },
            )
    from merlin.testgen.matmul.floating import declared_recipe, write_declared

    for i, case in enumerate(design.application.get("matmuls", ())):
        if case["mapping"] == mapping and declared_recipe(design, case) is not None:
            folder = root / "applications" / mapping / str(i)
            write_declared(design, case, folder)
            yield (
                folder,
                {
                    "kind": "declared_float_matmul",
                    "mapping": mapping,
                    "application_case": case["name"],
                    "test_sha256": sha256_file(folder / "test.json"),
                },
            )
