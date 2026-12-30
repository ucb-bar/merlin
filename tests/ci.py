"""Run the fast core by default. Select a wider suite with python -m tests.ci SUITE."""

import argparse
from pathlib import Path

import pytest


# Select contracts, not target names. Keep hardware and external captures in separate jobs.
CORE = (
    "contracts/test_authoring.py::test_shared_authoring_contract",
    "contracts/test_spec_consistency.py",
    "contracts/test_compute_spec.py::test_documented_reduction_checks_encoding_shape_and_storage",
    "contracts/test_design.py::test_shared_views_and_all_instruction_layouts",
    "agent/test_experiment_validation.py",
    "compiler/schedule/test_program_schedule.py::test_same_typed_results_keep_ssa_identity_through_host_uses_and_repeated_returns",
    "compiler/global_opt/test_layout_exact.py::test_a_permutation_beside_a_contraction_is_not_folded_into_it",
    "tools/cca/test_stage_boundary.py::test_mlir_has_ssa_edges_and_preserves_dynamic_issue_ids",
    "oot/test_artifacts.py::test_host_encoding_uses_physical_order_and_rejects_undeclared_effects",
)

PORTABLE = (
    "contracts/test_compute_spec.py",
    "contracts/test_decoder_probes.py",
    "contracts/test_design_language.py",
    "contracts/test_host_interface.py",
    "contracts/test_indexed.py",
    "contracts/test_indexed_execution.py",
    "contracts/test_mixed_equivalence.py",
    "contracts/test_numerical_identity.py",
    "contracts/test_command_probes.py",
    "contracts/test_serial_probes.py",
    "contracts/test_spec_portability.py",
    "compiler/test_indexed_eqsat.py",
    "compiler/test_indexed_chains.py",
    "compiler/test_indexed_graph.py",
    "compiler/test_indexed_extraction.py",
    "oot/test_dispatch_replay.py",
    "tools/cca/test_equations.py",
    "contracts/test_dma_effects.py",
    "contracts/test_immediate_rows.py",
    # The other tests in this file need Codex, which GitHub's runners do not have.
    "oot/test_scratch_mounts.py::test_scratch_mount_covers_only_its_descendants",
    "oot/test_scratch_mounts.py::test_broken_launcher_does_not_count_as_a_rejected_candidate",
    "contracts/test_numerical_declarations.py",
    "test_no_target_names.py",
    "contracts/test_authoring.py",
    "contracts/test_numerical_data.py",
    "contracts/test_declarative_rocc.py",
    "contracts/test_design.py",
    "contracts/test_derived.py::test_machine_floor",
    "contracts/test_forbidden.py",
    "testgen/test_corpus_selection.py",
    "agent/test_launch_presets.py",
    "agent/test_experiment_validation.py",
    "compiler/pipeline/test_pipeline.py::test_every_contraction_a_unit_admits_is_dispatched_and_the_program_is_bit_exact",
    "compiler/pipeline/test_pipeline.py::test_stored_operands_are_resident_and_activation_products_are_not",
    "compiler/pipeline/test_pipeline.py::test_transforms_run_in_plan_order_and_are_checked_each",
    "compiler/global_opt/test_layout_exact.py",
    "compiler/schedule/test_program_schedule.py",
    "compiler/target/test_weight_staging.py",
    "oot/test_artifacts.py",
    "tools/cca/test_effects.py",
    "tools/cca/test_stage_boundary.py",
    "verification/test_renamed_design.py",
)


# The workflow calls this suite "integration". Every entry is a file under tests/unit.
INTEGRATION = (
    "verification/test_rows.py",
    "compiler/pipeline/test_pipeline.py::test_a_transform_that_hides_a_contraction_is_declined",
    "compiler/target/test_movement_rows.py",
    "compiler/target/test_contraction_accumulate.py",
    "compiler/target/test_dense_readout_chain.py",
    "compiler/target/test_dense_integer_readout.py",
    "compiler/target/test_dense_source.py",
    "compiler/target/test_dense_epoch_emission.py",
    "compiler/target/test_dense_panel_pipeline.py::test_original_typed_readout_preserves_scalar_and_all_external_observers",
    "compiler/target/test_dense_panel_pipeline.py::test_complete_source_tail_cover_and_real_overlap_epochs",
    "compiler/target/test_schedule_dense_ir.py",
    "compiler/test_library_layout.py",
)

HARDWARE = (
    "unit/contracts/test_atlas_tables.py",
    "unit/compiler/target/test_shared_lhs_source.py",
    "unit/compiler/target/test_dense_panel_pipeline.py::test_pointer_operands_reach_llvm_and_c_at_identical_byte_addresses",
    "integration/compiler/test_machine_facts.py",
    "integration/compiler/test_physical_storage.py",
    "integration/oot/test_spec_device_execution.py",
)


class RequiredChecks:
    """Missing dependencies and expected failures are both incomplete validation."""

    def __init__(self):
        self.incomplete = set()

    def pytest_runtest_logreport(self, report):
        if report.skipped or hasattr(report, "wasxfail"):
            self.incomplete.add(report.nodeid)

    def pytest_collectreport(self, report):
        if report.skipped:
            self.incomplete.add(report.nodeid)

    def pytest_deselected(self, items):
        self.incomplete.update(item.nodeid for item in items)

    def pytest_sessionfinish(self, session):
        if self.incomplete and session.exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter):
        if self.incomplete:
            terminalreporter.write_sep("=", "Required checks incomplete")
            for name in sorted(self.incomplete):
                terminalreporter.write_line(name)


if __name__ == "__main__":
    suites = {"core": CORE, "portable": PORTABLE, "integration": INTEGRATION,
              "mutations": ("test_planted_mistakes.py",), "hardware": HARDWARE}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", choices=suites, default="core")
    suite = parser.parse_args().suite
    root = Path(__file__).parent
    if suite != "hardware":
        root /= "unit"
    paths = [str(root / check) for check in suites[suite]]
    raise SystemExit(pytest.main(["-q", "-ra", "--tb=short", *paths], plugins=[RequiredChecks()]))
