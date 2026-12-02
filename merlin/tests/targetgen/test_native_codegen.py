"""Measured choices never bypass variant correctness or compilation identity."""

import pytest

from merlin.semantic_compiler.codegen import (
    CodegenOptions,
    choose_reduction_unroll,
    codegen_options,
    current_codegen_options,
    options_from_args,
)


def profile():
    return {
        "schema": "merlin.native_tuning_profile.v1",
        "key": {"source": "a"},
        "objective": "device_cycles",
        "variants": [
            {
                "factor": f,
                "status": "passed",
                "correctness": "passed",
                "bytes": 100 * f,
                "device_cycles": [100 // f] * 5,
            }
            for f in (1, 2, 4, 8)
        ],
    }


def test_profile_selection_rejects_failed_variants_and_obeys_identity():
    value = profile()
    value["variants"][-1] = {"factor": 8, "status": "numerical_mismatch"}
    with codegen_options(CodegenOptions(tuning_profile=value)):
        assert choose_reduction_unroll({"source": "a"})[0] == 4
        assert choose_reduction_unroll({"source": "b"})[0] == 1
    assert choose_reduction_unroll({"source": "a"})[0] == 1
    with codegen_options(CodegenOptions("2", tuning_profile=value)):
        assert choose_reduction_unroll({"source": "a"})[0] == 2


def test_profile_ties_prefer_smaller_program_and_options_restore_on_error():
    value = profile()
    for row in value["variants"]:
        row["device_cycles"] = [50] * 5
    with codegen_options(CodegenOptions(tuning_profile=value)):
        assert choose_reduction_unroll(value["key"])[0] == 1
    with pytest.raises(ValueError):
        with codegen_options(CodegenOptions("4")):
            raise ValueError("test failure")
    assert choose_reduction_unroll({})[0] == 1


def test_matching_all_failed_profile_cannot_publish_an_unchecked_default():
    value = profile()
    for row in value["variants"]:
        row["status"] = "search_timeout"
    with codegen_options(CodegenOptions(tuning_profile=value)):
        with pytest.raises(ValueError, match="no checked variant"):
            choose_reduction_unroll(value["key"])
        assert choose_reduction_unroll({"source": "different"})[0] == 1


def test_identical_images_do_not_turn_host_timing_noise_into_unrolling():
    value = profile()
    for row in value["variants"]:
        row["program_sha256"] = "a" * 64
    with codegen_options(CodegenOptions(tuning_profile=value)):
        assert choose_reduction_unroll(value["key"])[0] == 1


def test_io_window_options_restore_and_parse_on_every_native_entrypoint():
    from merlin.targetgen.cli import build_parser

    parser = build_parser()
    for command, extra in (
        ("native-build", ["--support", "synthetic", "--cargo-target-dir", "cargo", "--source-revision", "test"]),
        (
            "native-compile",
            [
                "--support",
                "synthetic",
                "--snapshot",
                "snapshot",
                "--request",
                "request",
                "--target-source",
                "target",
                "--abi",
                "auto",
                "--mode",
                "diagnostic",
            ],
        ),
        (
            "native-verify",
            [
                "--support",
                "synthetic",
                "--snapshot",
                "snapshot",
                "--request",
                "request",
                "--artifact",
                "artifact",
                "--mode",
                "diagnostic",
            ],
        ),
    ):
        args = parser.parse_args(
            [command, "--engine", "merlin_native", "--out", "output", "--io-memory-bytes", "1048576", *extra]
        )
        assert options_from_args(args).io_memory_bytes == 1048576
    assert current_codegen_options().io_memory_bytes is None
    with pytest.raises(RuntimeError):
        with codegen_options(CodegenOptions(io_memory_bytes=1048576)):
            assert current_codegen_options().io_memory_bytes == 1048576
            with codegen_options(CodegenOptions(io_memory_bytes=524288)):
                assert current_codegen_options().io_memory_bytes == 524288
            raise RuntimeError("test failure")
    assert current_codegen_options().io_memory_bytes is None


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_io_sizes_are_not_silently_ignored(size):
    with pytest.raises(ValueError, match="I/O"):
        CodegenOptions(io_memory_bytes=size)


@pytest.mark.parametrize("changed", ("samples", "correctness", "factor", "missing"))
def test_malformed_profiles_cannot_select_a_variant(changed):
    value = profile()
    if changed == "samples":
        value["variants"][0]["device_cycles"] = [1]
    elif changed == "correctness":
        value["variants"][0]["correctness"] = "unknown"
    elif changed == "factor":
        value["variants"][0]["factor"] = True
    else:
        value["variants"].pop()
    with pytest.raises(ValueError):
        CodegenOptions(tuning_profile=value)


def test_kernel_cycle_profile_option_parses_on_compile_and_verify():
    from merlin.targetgen.cli import build_parser

    parser = build_parser()
    common = [
        "--engine",
        "merlin_native",
        "--out",
        "output",
        "--support",
        "synthetic",
        "--snapshot",
        "snapshot",
        "--request",
        "request",
        "--mode",
        "diagnostic",
    ]
    for command, extra in (
        ("native-compile", ["--target-source", "target", "--abi", "auto"]),
        ("native-verify", ["--artifact", "artifact"]),
    ):
        plain = parser.parse_args([command, *common, *extra])
        profiled = parser.parse_args([command, *common, *extra, "--profile-kernel-cycles"])
        assert options_from_args(plain).profile_kernel_cycles is False
        assert options_from_args(profiled).profile_kernel_cycles is True
    assert current_codegen_options().profile_kernel_cycles is False
    with pytest.raises(ValueError, match="Boolean"):
        CodegenOptions(profile_kernel_cycles="yes")


def test_c00_marker_form_parses_and_validates():
    from merlin.targetgen.cli import build_parser

    args = build_parser().parse_args(
        [
            "native-compile",
            "--engine",
            "merlin_native",
            "--out",
            "o",
            "--support",
            "s",
            "--snapshot",
            "n",
            "--request",
            "r",
            "--mode",
            "diagnostic",
            "--target-source",
            "t",
            "--abi",
            "auto",
            "--profile-kernel-cycles",
            "--kernel-cycle-markers",
            "c00-pair-v1",
        ]
    )
    options = options_from_args(args)
    assert options.profile_kernel_cycles and options.kernel_cycle_markers == "c00-pair-v1"
    with pytest.raises(ValueError, match="markers"):
        CodegenOptions(kernel_cycle_markers="dbg0")
