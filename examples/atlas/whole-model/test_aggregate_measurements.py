"""Metric integrity tests for cross-system SmolVLA aggregation."""

from __future__ import annotations

import unittest

from aggregate_measurements import summarize
from derive_workload import derive

HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64
DDR3_PROOF = {
    "model": "FASED_DDR3",
    "fased_bridge_present": True,
    "traffic_reaches_bridge": True,
    "evidence_sha256": HASH_C,
}
WORKLOAD = {
    "schema": "atlas.smolvla.workload.v1",
    "model_revision": "pinned-smolvla",
    "quantization_id": "atlas-e4m3-e8m0",
    "workload_scope": "diagnostic",
    "stages": [{"id": "expert.0.mlp", "invocations": 2, "phases": ["gate", "down"]}],
}
BOARD_SCENARIO = "board:board_no_dram:sophia-lake-001:atlas-no-dram-vmem-only:atlas.dbg1_c00_delta32.v1"
FIRESIM_SCENARIO = "firesim:firesim_ddr3:u250-50mhz:tethered-serialtl-fased-ddr3:atlas.dbg1_c00_delta32.v1"


def receipt(phase: str, invocation: int = 0, **changes: object) -> dict[str, object]:
    result: dict[str, object] = {
        "schema": "atlas.smolvla.measurement.v1",
        "model_revision": "pinned-smolvla",
        "quantization_id": "atlas-e4m3-e8m0",
        "stage_id": "expert.0.mlp",
        "invocation": invocation,
        "phase_id": phase,
        "backend": "board",
        "memory_scenario": "board_no_dram",
        "configuration_id": "sophia-lake-001",
        "memory_path_id": "atlas-no-dram-vmem-only",
        "window_id": "atlas.dbg1_c00_delta32.v1",
        "program_sha256": HASH_A if phase == "gate" else HASH_B,
        "input_sha256": HASH_C,
        "output_sha256": HASH_C,
        "output_validated": True,
        "target_cycles": 100,
        "instret": 10,
        "vmem_high_water_bytes": 1024,
        "imem_bytes": 512,
        "dram_bytes": 0,
        "dma_bytes": 0,
        "measured_atlas_hz": 50_000_000,
        "inference_transfer_qualified": True,
        "work": {"mxu0": {"useful_macs": 50, "peak_macs_per_cycle": 2, "peak_basis": "structural_nominal"}},
        "transfers": {
            "activation_in": {"bytes": 0, "seconds": 0.0},
            "weights_in": {"bytes": 200, "seconds": 0.02},
            "imem_in": {"bytes": 0, "seconds": 0.0},
            "output_out": {"bytes": 0, "seconds": 0.0},
            "control": {"bytes": 0, "seconds": 0.0},
            "restore": {"bytes": 1024, "seconds": 0.1},
        },
    }
    result.update(changes)
    return result


class AggregateMeasurementsTest(unittest.TestCase):
    def _system_records(self) -> list[dict[str, object]]:
        records = []
        for index, (invocation, phase) in enumerate((i, p) for i in range(2) for p in ("gate", "down")):
            window = {
                "boundary": "inputs_and_weights_ready_in_dram_to_outputs_ready_in_dram",
                "clock_id": "target_core_cycle",
                "session_id": "one-inference",
                "clock_hz": 1000,
                "atlas_clock_hz": 1000,
                "clock_basis": "measured_silicon",
                "start_cycle": index * 200,
                "end_cycle": index * 200 + 100,
                "inference_qualified": True,
                "includes_required_transfers": True,
                "includes_required_host_execution": True,
                "includes_validation": False,
                "evidence_sha256": HASH_A,
            }
            records.append(
                receipt(
                    phase,
                    invocation,
                    measured_atlas_hz=1000,
                    system_window=window,
                    vpu_operation_classes={
                        "bf16_mul": {
                            "useful_operations": 16,
                            "counting_basis": "bf16_multiply_elements",
                            "peak_operations_per_cycle": 16,
                            "peak_basis": "structural_nominal",
                        }
                    },
                )
            )
        return records

    def test_system_timing_counts_launch_gaps_instead_of_only_kernel_sum(self) -> None:
        records = self._system_records()
        scenario = summarize(WORKLOAD, records)["scenarios"][BOARD_SCENARIO]
        system = scenario["system_timing"]
        self.assertEqual(scenario["observed_subset_target_cycles"], 400)
        self.assertEqual(system["observed_span_cycles"], 700)
        self.assertEqual(system["interphase_gap_cycles"], 300)
        self.assertEqual(system["complete_workload_seconds"], 0.7)
        self.assertAlmostEqual(system["mac_utilization"]["mxu0"], 200 / (2 * 700))
        self.assertAlmostEqual(system["vpu_operation_classes"]["bf16_mul"]["utilization"], 64 / (16 * 700))
        self.assertIsNone(system["full_chunk_seconds"])
        self.assertIsNone(system["mac_utilization"]["both"])

    def test_system_validation_and_unmeasured_transfer_costs_cannot_qualify(self) -> None:
        records = self._system_records()
        records[0]["system_window"].update(includes_validation=True)
        with self.assertRaisesRegex(ValueError, "include runtime costs and exclude validation"):
            summarize(WORKLOAD, records)
        records[0]["system_window"].update(inference_qualified=False)
        system = summarize(WORKLOAD, records)["scenarios"][BOARD_SCENARIO]["system_timing"]
        self.assertIsNone(system["complete_workload_seconds"])
        self.assertIsNone(system["mac_utilization"]["mxu0"])

    def test_system_windows_need_one_session_and_source_order(self) -> None:
        records = self._system_records()
        records[-1]["system_window"]["session_id"] = "different-inference"
        system = summarize(WORKLOAD, records)["scenarios"][BOARD_SCENARIO]["system_timing"]
        self.assertFalse(system["inference_qualified"])
        self.assertIsNone(system["complete_workload_seconds"])
        records[-1]["system_window"].update(session_id="one-inference", start_cycle=399)
        with self.assertRaisesRegex(ValueError, "overlap or disagree"):
            summarize(WORKLOAD, records)

    def test_short_system_window_cannot_hide_atlas_work(self) -> None:
        records = self._system_records()
        records[0]["system_window"]["end_cycle"] = 99
        with self.assertRaisesRegex(ValueError, "shorter than its Atlas interval"):
            summarize(WORKLOAD, records)

    def test_system_utilization_uses_explicit_atlas_clock_ratio(self) -> None:
        records = self._system_records()
        for record in records:
            record["measured_atlas_hz"] = 2000
            record["system_window"]["atlas_clock_hz"] = 2000
        system = summarize(WORKLOAD, records)["scenarios"][BOARD_SCENARIO]["system_timing"]
        self.assertEqual(system["complete_workload_seconds"], 0.7)
        self.assertAlmostEqual(system["mac_utilization"]["mxu0"], 200 / (2 * 2000 * 0.7))

    def test_vpu_classes_use_total_cycles_and_preserve_distinct_operations(self) -> None:
        multiply = {
            "useful_operations": 800,
            "issued_operations": 832,
            "counting_basis": "canonical_bf16_multiply_elements",
            "peak_operations_per_cycle": 16,
            "peak_basis": "structural_nominal",
        }
        tanh = {**multiply, "useful_operations": 160, "counting_basis": "canonical_bf16_tanh_elements"}
        records = [
            receipt("gate", vpu_operation_classes={"bf16_mul": multiply, "bf16_tanh": tanh}),
            receipt("down", target_cycles=300, vpu_operation_classes={"bf16_mul": multiply, "bf16_tanh": tanh}),
        ]
        classes = summarize(WORKLOAD, records)["scenarios"][BOARD_SCENARIO]["vpu_operation_classes"]
        self.assertEqual(classes["bf16_mul"]["utilization"], 1600 / (16 * 400))
        self.assertEqual(classes["bf16_tanh"]["utilization"], 320 / (16 * 400))
        self.assertEqual(classes["bf16_mul"]["issued_operations"], 1664)

    def test_vpu_missing_work_is_unknown_and_incompatible_counts_are_refused(self) -> None:
        work = {"useful_operations": 31, "counting_basis": "logical_row_sum_additions"}
        records = [receipt("gate", vpu_operation_classes={"row_sum": work}), receipt("down")]
        item = summarize(WORKLOAD, records)["scenarios"][BOARD_SCENARIO]["vpu_operation_classes"]["row_sum"]
        self.assertEqual(item["observed_useful_operations"], 31)
        self.assertEqual(item["missing_work_phase_invocations"], 1)
        self.assertIsNone(item["useful_operations"])
        self.assertIsNone(item["utilization"])
        records[1]["vpu_operation_classes"] = {"row_sum": {**work, "counting_basis": "broadcast_output_lanes"}}
        with self.assertRaisesRegex(ValueError, "incompatible VPU counting bases"):
            summarize(WORKLOAD, records)

    def test_vpu_peak_requires_evidence_and_rejects_impossible_work(self) -> None:
        work = {
            "useful_operations": 1601,
            "counting_basis": "bf16_mul_elements",
            "peak_operations_per_cycle": 16,
            "peak_basis": "structural_nominal",
        }
        with self.assertRaisesRegex(ValueError, "work exceeds declared peak"):
            summarize(WORKLOAD, [receipt("gate", vpu_operation_classes={"bf16_mul": work})])
        work.update(useful_operations=100, peak_basis="measured_calibrated")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            summarize(WORKLOAD, [receipt("gate", vpu_operation_classes={"bf16_mul": work})])

    def test_aggregate_mac_utilization_counts_installed_units(self) -> None:
        unit = {"useful_macs": 50, "peak_macs_per_cycle": 2, "peak_basis": "structural_nominal"}
        records = [receipt("gate", work={"mxu0": unit, "mxu1": {**unit, "useful_macs": 0}})]
        metric = summarize(WORKLOAD, records)["scenarios"][BOARD_SCENARIO]["mac_utilization"]
        self.assertEqual(metric["mxu0"], 0.25)
        self.assertEqual(metric["mxu1"], 0.0)
        self.assertEqual(metric["both"], 0.125)

    def test_source_session_derives_all_three_stages_and_ten_flow_steps(self) -> None:
        contract = {
            "version": 2,
            "kind": "action_chunk",
            "stages": ["prefix_encode", "flow_denoise", "action_decode"],
            "stage_schedule": [
                {"name": "prefix_encode", "steps": 1, "execution": "compiled", "timed": True},
                {"name": "flow_denoise", "steps": 10, "execution": "compiled_recurrent", "timed": True},
                {"name": "action_decode", "steps": 1, "execution": "compiled", "timed": True},
            ],
            "parameters": {
                "denoise_steps": 10,
                "prefix_policy": "compiled_in_continuous_session",
                "action_horizon": 50,
                "batch": 1,
            },
            "provenance": {
                "checkpoint": "lerobot/smolvla_base",
                "checkpoint_revision": HASH_A,
                "full_checkpoint": True,
            },
        }
        workload = derive(contract, contract_sha256=HASH_B, quantization_id="atlas-quantized")
        self.assertEqual([stage["invocations"] for stage in workload["stages"]], [1, 10, 1])
        self.assertEqual(workload["source_contract_sha256"], HASH_B)
        self.assertEqual(workload["workload_scope"], "action_chunk")
        self.assertFalse(workload["source_paper_ready"])
        empty_coverage = summarize(workload, [])
        self.assertEqual(empty_coverage["expected_phase_invocations"], 12)
        self.assertFalse(empty_coverage["source_paper_ready"])
        with self.assertRaisesRegex(ValueError, "compiled"):
            derive(
                {
                    **contract,
                    "stage_schedule": [
                        contract["stage_schedule"][0],
                        {**contract["stage_schedule"][1], "execution": "host"},
                        contract["stage_schedule"][2],
                    ],
                },
                contract_sha256=HASH_B,
                quantization_id="atlas-quantized",
            )

    def test_complete_diagnostic_excludes_restore_and_full_chunk_claim(self) -> None:
        receipts = [receipt(phase, invocation) for invocation in range(2) for phase in ("gate", "down")]
        scenario = summarize(WORKLOAD, receipts)["scenarios"][BOARD_SCENARIO]
        self.assertEqual(scenario["complete_workload_target_cycles"], 400)
        self.assertIsNone(scenario["full_chunk_target_cycles"])
        self.assertAlmostEqual(scenario["observed_subset_inference_seconds"], 0.080008)
        self.assertIsNone(scenario["full_chunk_inference_seconds"])
        self.assertEqual(scenario["transfers"]["restore"]["seconds"], 0.4)
        self.assertEqual(scenario["productive_utilization"]["mxu0"]["fraction"], 0.25)
        self.assertEqual(scenario["productive_utilization"]["mxu0"]["peak_basis"], "structural_nominal")
        self.assertIsNone(scenario["productive_utilization"]["mxu1"]["useful_macs"])

    def test_missing_work_count_is_unknown_not_zero(self) -> None:
        with_work = receipt("gate")
        without_work = receipt("down", work={})
        scenario = summarize(WORKLOAD, [with_work, without_work])["scenarios"][BOARD_SCENARIO]
        self.assertIsNone(scenario["productive_utilization"]["mxu0"]["useful_macs"])
        self.assertIsNone(scenario["productive_utilization"]["mxu0"]["fraction"])

    def test_complete_pinned_action_chunk_can_claim_full_chunk_cycles(self) -> None:
        workload = {
            **WORKLOAD,
            "workload_scope": "action_chunk",
            "source_contract_sha256": HASH_A,
            "stages": [
                {"id": "prefix_encode", "invocations": 1, "phases": ["complete"]},
                {"id": "flow_denoise", "invocations": 10, "phases": ["complete"]},
                {"id": "action_decode", "invocations": 1, "phases": ["complete"]},
            ],
        }
        receipts = [
            receipt("complete", invocation, stage_id=stage_id)
            for stage_id, count in (("prefix_encode", 1), ("flow_denoise", 10), ("action_decode", 1))
            for invocation in range(count)
        ]
        scenario = summarize(workload, receipts)["scenarios"][BOARD_SCENARIO]
        self.assertEqual(scenario["complete_workload_target_cycles"], 1200)
        self.assertEqual(scenario["full_chunk_target_cycles"], 1200)
        self.assertAlmostEqual(scenario["full_chunk_inference_seconds"], 0.240024)

        invalid = {**workload, "stages": WORKLOAD["stages"]}
        with self.assertRaisesRegex(ValueError, "pinned prefix"):
            summarize(invalid, [])

    def test_missing_phase_never_claims_full_chunk(self) -> None:
        scenario = summarize(WORKLOAD, [receipt("gate")])["scenarios"][BOARD_SCENARIO]
        self.assertEqual(len(scenario["missing"]), 3)
        self.assertIsNone(scenario["full_chunk_target_cycles"])
        self.assertIsNone(scenario["full_chunk_inference_seconds"])

    def test_distinct_cycle_windows_cannot_complete_one_scenario(self) -> None:
        receipts = [
            receipt("gate", window_id="atlas.dbg1_c00_delta32.v1"),
            receipt("down", window_id="npu_model.program_start_to_drained_ecall.v1"),
        ]
        summary = summarize(WORKLOAD, receipts)
        self.assertEqual(len(summary["scenarios"]), 2)
        for scenario in summary["scenarios"].values():
            self.assertEqual(scenario["measured_phase_invocations"], 1)
            self.assertIsNone(scenario["full_chunk_target_cycles"])

    def test_debug_state_fill_is_experimental_overhead(self) -> None:
        unqualified = receipt(
            "gate",
            inference_transfer_qualified=False,
            transfers={
                "initial_state": {"bytes": 1 << 20, "seconds": 1.0},
                "unclassified_input": {"bytes": 10, "seconds": 0.5},
            },
        )
        scenario = summarize(WORKLOAD, [unqualified])["scenarios"][BOARD_SCENARIO]
        self.assertIsNone(scenario["observed_subset_inference_seconds"])
        self.assertAlmostEqual(scenario["observed_subset_debug_transfer_seconds"], 1.5)
        self.assertAlmostEqual(scenario["observed_subset_accounted_debug_seconds"], 1.500002)
        with self.assertRaisesRegex(ValueError, "unclassified input"):
            summarize(
                WORKLOAD,
                [
                    receipt(
                        "gate",
                        transfers={
                            **receipt("gate")["transfers"],
                            "unclassified_input": {"bytes": 10, "seconds": 0.5},
                        },
                    )
                ],
            )
        with self.assertRaisesRegex(ValueError, "bytes need measured wall time"):
            summarize(
                WORKLOAD,
                [
                    receipt(
                        "gate",
                        transfers={
                            **receipt("gate")["transfers"],
                            "imem_in": {"bytes": 512, "seconds": 0.0},
                        },
                    )
                ],
            )

    def test_firesim_frequencies_are_separate_and_histogram_is_checked(self) -> None:
        base = receipt(
            "gate",
            backend="firesim",
            memory_scenario="firesim_ddr3",
            memory_path_id="tethered-serialtl-fased-ddr3",
            occupancy={"bins": [20, 20, 20, 20, 10, 5, 3, 2]},
            memory_path_proof=DDR3_PROOF,
        )
        one = dict(base, configuration_id="u250-50mhz")
        two = dict(base, configuration_id="u250-25mhz")
        summary = summarize(WORKLOAD, [one, two])
        self.assertEqual(len(summary["scenarios"]), 2)
        self.assertEqual(summary["comparisons"][0]["target_cycle_delta"], 0)
        self.assertTrue(summary["comparisons"][0]["same_binary_input_output"])
        self.assertEqual(summary["scenarios"][FIRESIM_SCENARIO]["engine_duty"]["mxu0"], 0.47)
        self.assertEqual(summary["scenarios"][FIRESIM_SCENARIO]["engine_duty"]["mxu0_mxu1_overlap"], 0.22)
        self.assertEqual(summary["scenarios"][FIRESIM_SCENARIO]["engine_duty"]["any_unit_busy"], 0.8)
        with self.assertRaisesRegex(ValueError, "sum to target_cycles"):
            summarize(WORKLOAD, [dict(one, occupancy={"bins": [0] * 8})])
        with self.assertRaisesRegex(ValueError, "exceeds declared peak"):
            summarize(
                WORKLOAD,
                [
                    dict(
                        one,
                        work={
                            "mxu0": {"useful_macs": 201, "peak_macs_per_cycle": 2, "peak_basis": "structural_nominal"}
                        },
                    )
                ],
            )
        with self.assertRaisesRegex(ValueError, "peak_basis"):
            summarize(WORKLOAD, [dict(one, work={"mxu0": {"useful_macs": 50, "peak_macs_per_cycle": 2}})])

    def test_rejects_board_dram_and_mismatched_artifact_comparison(self) -> None:
        with self.assertRaisesRegex(ValueError, "used DRAM or DMA"):
            summarize(WORKLOAD, [receipt("gate", dram_bytes=1)])
        one = receipt("gate")
        two = receipt(
            "gate",
            backend="npu_model",
            memory_scenario="npu_model_no_dram",
            configuration_id="model-v1",
            input_sha256=HASH_B,
        )
        comparison = summarize(WORKLOAD, [one, two])["comparisons"][0]
        self.assertFalse(comparison["same_binary_input_output"])
        self.assertFalse(comparison["same_input_output"])
        self.assertTrue(comparison["same_memory_scenario"])
        self.assertIsNone(comparison["target_cycle_delta"])

        ddr3 = receipt(
            "gate",
            backend="firesim",
            memory_scenario="firesim_ddr3",
            configuration_id="u250-ddr3",
            memory_path_id="tethered-serialtl-fased-ddr3",
            memory_path_proof=DDR3_PROOF,
        )
        comparison = summarize(WORKLOAD, [one, ddr3])["comparisons"][0]
        self.assertTrue(comparison["same_binary_input_output"])
        self.assertFalse(comparison["same_memory_scenario"])
        self.assertFalse(comparison["same_memory_path"])
        self.assertIsNone(comparison["target_cycle_delta"])

        optimized = receipt(
            "gate",
            configuration_id="sophia-lake-001-optimized",
            program_sha256=HASH_B,
            target_cycles=90,
        )
        comparison = summarize(WORKLOAD, [one, optimized])["comparisons"][0]
        self.assertFalse(comparison["same_program"])
        self.assertTrue(comparison["same_input_output"])
        self.assertFalse(comparison["same_binary_input_output"])
        self.assertEqual(abs(comparison["target_cycle_delta"]), 10)
        self.assertAlmostEqual(comparison["right_vs_left_speedup"], 100 / 90)

        different_window = receipt(
            "gate",
            backend="npu_model",
            memory_scenario="npu_model_no_dram",
            configuration_id="model-v2",
            window_id="atlas.exec_run.v1",
        )
        comparison = summarize(WORKLOAD, [one, different_window])["comparisons"][0]
        self.assertFalse(comparison["same_window"])
        self.assertIsNone(comparison["target_cycle_delta"])

        with self.assertRaisesRegex(ValueError, "memory_path_proof required"):
            summarize(WORKLOAD, [dict(ddr3, memory_path_proof=None)])

        curve = receipt(
            "gate",
            backend="npu_model",
            memory_scenario="npu_model_ddr3",
            configuration_id="vcs-direct-axi-curve",
            memory_path_id="ee290sim-direct-axi-ddr3",
        )
        comparison = summarize(WORKLOAD, [ddr3, curve])["comparisons"][0]
        self.assertTrue(comparison["same_memory_scenario"])
        self.assertFalse(comparison["same_memory_path"])
        self.assertIsNone(comparison["target_cycle_delta"])


if __name__ == "__main__":
    unittest.main()
