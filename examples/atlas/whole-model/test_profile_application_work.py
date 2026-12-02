"""Source/machine accounting integrity for full-stage native applications."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from profile_application_work import audit, contraction_work, parameter_footprint


def node(name: str, shape: list[int], op: str = "input", inputs: list[str] | None = None) -> dict:
    return {
        "id": name,
        "op": op,
        "inputs": inputs or [],
        "type": {"shape": shape, "dtype": "i8"},
        "attrs": {"rhs_transposed": "true"},
    }


class ApplicationWorkTest(unittest.TestCase):
    def test_parameter_aliases_do_not_inflate_live_payload(self) -> None:
        parameters = {
            "payload_bytes": 24,
            "ports": [
                {"node_id": "a", "offset": 0, "nbytes": 8},
                {"node_id": "b", "offset": 0, "nbytes": 8},
                {"node_id": "unused", "offset": 8, "nbytes": 16},
            ],
        }
        result = parameter_footprint(parameters, {"a", "b"})
        self.assertEqual(result["reachable_logical_port_bytes"], 16)
        self.assertEqual(result["reachable_unique_payload_bytes"], 8)
        self.assertEqual(result["published_payload_bytes"], 24)
        parameters["ports"][-1]["nbytes"] = 17
        with self.assertRaisesRegex(ValueError, "span exceeds payload"):
            parameter_footprint(parameters, {"a"})

    def test_linear_batch_and_attention_rhs_orientation(self) -> None:
        lhs = node("a", [2, 15, 50, 64])
        rhs = node("b", [1, 15, 163, 64])
        output = node("op4r0", [2, 15, 50, 163], "atlas.qk_matmul", ["a", "ae", "b", "be"])
        nodes = {n["id"]: n for n in (lhs, rhs, output)}
        self.assertEqual(contraction_work(output, nodes)["dense_source_macs"], 2 * 15 * 50 * 163 * 64)
        rhs["type"]["shape"] = [1, 15, 64, 163]
        output["attrs"]["rhs_transposed"] = "false"
        self.assertEqual(contraction_work(output, nodes)["dense_source_macs"], 2 * 15 * 50 * 163 * 64)

    def test_shape_mismatch_is_not_silently_counted(self) -> None:
        lhs, rhs = node("a", [50, 720]), node("b", [2048, 719])
        output = node("op4r0", [50, 2048], "atlas.qlinear", ["a", "ae", "b", "be"])
        nodes = {n["id"]: n for n in (lhs, rhs, output)}
        with self.assertRaisesRegex(ValueError, "K dimensions"):
            contraction_work(output, nodes)
        rhs["type"]["shape"][-1] = 720
        output["type"]["shape"][-1] = 1024
        with self.assertRaisesRegex(ValueError, "output shape"):
            contraction_work(output, nodes)

    def _package(self, root: Path) -> None:
        a, b = node("a", [1, 50, 720]), node("b", [2048, 720])
        out = node("op4r0", [1, 50, 2048], "atlas.qlinear", ["a", "ae", "b", "be"])
        dead = {**out, "id": "op9r0"}
        request = {"nodes": [a, b, node("ae", []), node("be", []), out, dead], "outputs": [out["id"]]}
        plan = {
            "selected": [
                {"id": "region4", "nodes": [399], "outputs": [{"buffer": "op4r0"}], "placement": "accelerator"}
            ]
        }
        manifest = {
            "request_digest": "source-digest",
            "regions": [{"id": "region4", "outputs": ["op4r0"], "native_programs": ["segments/r4"]}],
        }
        for name, value in (
            ("source-request.json", request),
            ("selected-plan.json", plan),
        ):
            (root / name).write_text(json.dumps(value))
        manifest["stage_artifacts"] = {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("source-request.json", "selected-plan.json")
        }
        (root / "manifest.json").write_text(json.dumps(manifest))
        segment = root / "segments/r4"
        segment.mkdir(parents=True)
        (segment / "program.bin").write_bytes(b"pinned executable")
        (segment / "physical-program.json").write_text(
            json.dumps({"instructions": [{"operation": "atlas.mxu_matmul", "fields": {"unit": 1}}]})
        )
        (segment / "manifest.json").write_text(
            json.dumps(
                {
                    "binary_sha256": hashlib.sha256(b"pinned executable").hexdigest(),
                    "stage_artifacts": {
                        "physical-program.json": hashlib.sha256(
                            (segment / "physical-program.json").read_bytes()
                        ).hexdigest()
                    },
                }
            )
        )

    def test_dead_sources_are_excluded_and_machine_mapping_is_not_a_runtime_claim(self) -> None:
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as directory:
            root = Path(directory)
            self._package(root)
            result = audit(root, stage="flow_denoise", invocation=0)
            self.assertEqual(result["contraction_count"], 1)
            self.assertEqual(result["dense_source_macs"], 50 * 2048 * 720)
            self.assertEqual(result["dense_source_macs_by_machine_unit"], {"mxu1": 50 * 2048 * 720})
            self.assertFalse(result["execution_qualified"])
            self.assertIsNone(result["mac_utilization"])
            (root / "segments/r4/program.bin").write_bytes(b"different executable")
            with self.assertRaisesRegex(ValueError, "binary hash mismatch"):
                audit(root, stage="flow_denoise", invocation=0)

    def test_mixed_machine_units_do_not_get_an_invented_source_split(self) -> None:
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as directory:
            root = Path(directory)
            self._package(root)
            machine = root / "segments/r4/physical-program.json"
            machine.write_text(
                json.dumps(
                    {"instructions": [{"operation": "atlas.mxu_matmul", "fields": {"unit": unit}} for unit in (0, 1)]}
                )
            )
            native_path = machine.parent / "manifest.json"
            native = json.loads(native_path.read_text())
            native["stage_artifacts"]["physical-program.json"] = hashlib.sha256(machine.read_bytes()).hexdigest()
            native_path.write_text(json.dumps(native))
            result = audit(root, stage="flow_denoise", invocation=0)
            self.assertEqual(result["dense_source_macs_by_machine_unit"], {"unassigned": 50 * 2048 * 720})

    def test_source_plan_tampering_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as directory:
            root = Path(directory)
            self._package(root)
            path = root / "selected-plan.json"
            value = json.loads(path.read_text())
            value["selected"][0]["placement"] = "host"
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "application hash mismatch"):
                audit(root, stage="flow_denoise", invocation=0)


if __name__ == "__main__":
    unittest.main()
