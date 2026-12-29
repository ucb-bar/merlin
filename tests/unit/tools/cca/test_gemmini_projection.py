"""Independent checks for static device effects and the join to a measured call."""

import pytest

from merlin.contracts.isa.command_effects import LocalAccess
from merlin.contracts.isa.effect_expression import EffectError, Expr
from merlin.contracts.isa.effect_memory import LocalAddresses, LocalMemory
from merlin.tools.cca.mixed import _match_call


def test_stride_describes_selected_rows_and_refuses_a_wrapped_or_unknown_operand():
    local = LocalAddresses("_row", "_is_accumulator", "_garbage",
                           (LocalMemory("scratchpad", 16, 1, 16, 16, 8, "storage.mem"),))
    env = {"a_row": 1, "a_rows": 4, "a_columns": 16, "a_is_accumulator": 0, "a_garbage": 0, "stride": 3}
    access = LocalAccess.compile("a", local, set(env), row_stride=Expr("stride", set(env)))
    assert [r["rows"] for r in access.evaluate(env, local.memories)] == [[1, 2], [4, 5], [7, 8], [10, 11]]
    for stride in (0, None, 5):
        with pytest.raises(EffectError):
            access.evaluate(env | {"stride": stride}, local.memories)


def test_replay_requires_same_issued_word_and_pc_after_rebasing_only_pointers():
    form = {"name": "copy", "cases": [{"reads": [{"memory": "host", "at": ["this", "ptr"]}], "writes": []}],
            "registers": [{"register": "rs1", "fields": [{"name": "ptr", "offset": 0, "width": 64}]}]}
    spec = {"names": {"LOAD_CMD": "fetch"}, "semantics": {"forms": {"fetch": [form]}}}
    lifted = {"target": {"spec": spec}, "program": {"buffers": {"image": {"address": 4096, "bytes": 128}}},
              "sites": [{"pc": 10, "role": "load", "word": "0x0465b07b"}, {"pc": 14, "word": "0x0ff0000f"}],
              "events": [{"name": "LOAD_CMD", "seq": 0, "pc": 10, "form": "copy", "fields": {"ptr": 4104},
                          "operands": {"rs1": {"value": 4104}, "rs2": {"value": 4104}}},
                         {"name": "fence", "seq": 1, "pc": 14, "fields": {}, "operands": {}}]}
    contract = {"tensors": [{"name": "image"}]}
    load, fence = (10, 0x0465B07B, 8200, 4104), (14, None, 0, 0)
    from merlin.tools.cca.direct import _checked_stream
    from merlin.common.digest import canonical_sha256

    execution = _match_call(lifted, contract, [8192], [load, fence])
    stream = {"symbol": "entry", "arguments": [8192],
              "ordered_pc_word_operands_sha256": canonical_sha256([load, fence])}
    args = ({"symbol": "entry"}, lifted, contract)
    assert _checked_stream({"streams": [stream]}, *args)[-1] == execution
    for changed in ({"symbol": "wrong"}, {"arguments": [8200]},
                    {"ordered_pc_word_operands_sha256": canonical_sha256([fence, load])}):
        with pytest.raises(ValueError, match="CCA convolution requires"):
            _checked_stream({"streams": [stream | changed]}, *args)
    for index in range(4):
        wrong = list(load)
        wrong[index] += 1
        with pytest.raises(ValueError, match="executed command 0 differs"):
            _match_call(lifted, contract, [8192], [tuple(wrong), fence])
    with pytest.raises(ValueError, match="counts differ"):
        _match_call(lifted, contract, [8192], [load])
    form["registers"][0]["register"] = "rs2"
    _match_call(lifted, contract, [8192], [(*load[:2], 4104, 8200), fence])
    form["registers"].clear()
    with pytest.raises(ValueError, match="missing host pointer binding"):
        _match_call(lifted, contract, [8192], [load, fence])
    lifted["events"][0]["operands"]["rs2"]["value"] = None
    with pytest.raises(ValueError, match="unresolved operand"):
        _match_call(lifted, contract, [8192], [load, fence])


def test_window_binding_tracks_grouped_tail_readout_and_refuses_rolling():
    from types import SimpleNamespace

    from merlin.compiler.interface.structured import WindowReadout
    from merlin.contracts.numerics.readout import GroupedScale, scale_bits
    from merlin.tools.cca.mixed import window_contract
    from merlin.tools.cca.workloads import check_contract

    window = SimpleNamespace(input_shape=(1, 3, 3, 8), output_spatial=(1, 1), kernel=(3, 3),
                             stride=(1, 1), padding=(0, 0, 0, 0), dilation=(1, 1))
    conv = SimpleNamespace(window=window, filters=35, transpose_output=False, fits_index_width=lambda _: True)
    scale = GroupedScale(16, (1., .5, .25))
    dispatch = SimpleNamespace(schedule="direct_convolution", mapping="array", window=lambda: conv,
                               call=SimpleNamespace(operands=range(3)), window_readout=lambda: WindowReadout(scale, True))
    design = SimpleNamespace(software={"mappings": {"array": {"operation": "matmul", "tile": [16] * 3}}, "programming": {
        "hazard_policy": "hardware_reservation_station", "issue_order": "dependency_ready_per_queue"}})
    row = {"path": "direct_overlap", "shape_mkn": [1, 72, 35], "bias_argument": 2, "relu": True,
           "scale": {"columns": 16, "values": list(scale.values)}}
    workload = window_contract(dispatch, row, design)
    policy = workload["readout"]
    assert policy == {"group_columns": 16, "scale_bits": list(map(scale_bits, scale.values)), "relu": True}
    with pytest.raises(ValueError, match="grouped readout"):
        check_contract(workload | {"readout": policy | {"scale_bits": policy["scale_bits"][:-1]}})
    for change in ({"scale": 1.}, {"relu": False}, {"shape_mkn": [1, 72, 34]}, {"pointwise_dense_view": {}}):
        with pytest.raises(ValueError, match="metadata"):
            window_contract(dispatch, row | change, design)
    with pytest.raises(ValueError, match="unit scale"):
        window_contract(dispatch, row | {"path": "rolling", "rolling_window": {}}, design)


def test_direct_convolution_scale_is_independent_of_bias():
    from types import SimpleNamespace

    from merlin.tools.cca.mixed import window_contract
    from merlin.compiler.interface.structured import WindowReadout
    from merlin.contracts.numerics.readout import scale_bits

    window = SimpleNamespace(input_shape=(1, 3, 3, 8), output_spatial=(1, 1), kernel=(3, 3),
                             stride=(1, 1), padding=(0, 0, 0, 0), dilation=(1, 1))
    conv = SimpleNamespace(window=window, filters=16, transpose_output=False, fits_index_width=lambda _: True)
    design = SimpleNamespace(software={"mappings": {"array": {"operation": "matmul", "tile": [16] * 3}}})
    dispatch = SimpleNamespace(schedule="direct_convolution", mapping="array", window=lambda: conv,
                               call=SimpleNamespace(operands=range(2)), window_readout=lambda: WindowReadout(1., False))
    contract = window_contract(dispatch, None, design)
    assert contract["seed"] == "zero" and contract["tensors"][-1]["dtype"] == "i8"
    assert contract["readout"] == {"scale_bits": scale_bits(1.), "relu": False}
    with pytest.raises(ValueError, match="readout"):
        window_contract(dispatch, {"path": "rolling", "rolling_window": {}}, design)
