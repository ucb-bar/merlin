from merlin.compiler.semantic.codegen import (
    CodegenOptions,
    choose_reduction_unroll,
    codegen_options,
    materialization_cache,
)


def test_measured_variants_with_identical_instructions_share_one_choice():
    key = {"operation": "product", "reduction": 64}
    rows = [
        {
            "factor": factor,
            "status": "passed",
            "correctness": "passed",
            "device_cycles": [cycles] * 5,
            "bytes": 400,
            "program_sha256": program * 64,
        }
        for factor, cycles, program in (
            (1, 40, "a"),
            (2, 10, "a"),
            (4, 20, "b"),
            (8, 30, "c"),
        )
    ]
    profile = {
        "schema": "merlin.native_tuning_profile",
        "key": key,
        "objective": "device_cycles",
        "variants": rows,
    }
    assert materialization_cache() is None
    with codegen_options(CodegenOptions(tuning_profile=profile)):
        cache = materialization_cache()
        cache["published"] = "artifact"
        factor, record = choose_reduction_unroll(key)
        assert factor == 4 and record["selection"] == "measured_profile"
        assert choose_reduction_unroll({"reduction": 32})[0] == 1
        with codegen_options(CodegenOptions(reduction_unroll="8")):
            assert materialization_cache() == {}
            assert choose_reduction_unroll(key)[0] == 8
        assert materialization_cache()["published"] == "artifact"
    assert materialization_cache() is None
