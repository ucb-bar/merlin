"""Observed attention probes preserve heads, phases, and repeated steps."""

import importlib.util

from merlin.common.paths import repo_root


def test_attention_probe_counts_include_heads_and_only_repeat_decode_work(monkeypatch):
    source = repo_root() / "examples/atlas/whole-model/sweep_attention_conv.py"
    monkeypatch.syspath_prepend(str(source.parent))
    spec = importlib.util.spec_from_file_location("atlas_attention_conv_sweep", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def score(phase=None, repetitions=None, query=1, key=160):
        row = {
            "family": "attention_score_matmul",
            "geometry": {"batch": 1, "expanded_heads": 8, "query_tokens": query, "key_tokens": key, "head_dim": 256},
            "module_role": "layers.*.self_attn",
        }
        if phase is not None:
            row.update(phase=phase, workload_repetitions=repetitions)
        return row

    prefill = {
        "schema": "merlin.atlas_observed_gemma_export.v1",
        "phase": "prefill",
        "nodes": [score(query=128, key=128)],
    }
    decode = {"schema": "merlin.atlas_observed_gemma_export.v1", "phase": "decode", "nodes": [score()]}
    convolution = {"family": "conv", "geometry": {"kernel": [14, 14]}}
    pi05 = {
        "schema": "merlin.atlas_observed_pi05_export.v1",
        "nodes": [score("pi05/denoise_step", 10, query=50, key=1018), convolution, convolution, convolution],
    }

    matrix, rows, geometry = module.cases(prefill, decode, pi05)
    by_shape = {(row["kind"], tuple(row["shape"])): row for row in matrix}
    softmax = {row["columns"]: row for row in rows}

    assert by_shape[("score", (128, 128, 256))]["calls"] == 8
    assert by_shape[("score", (1, 160, 256))]["calls"] == 8 * 32
    assert by_shape[("score", (50, 1018, 256))]["calls"] == 8 * 10
    assert softmax[128]["calls"] == 8 * 128
    assert softmax[160]["calls"] == 8 * 32
    assert softmax[1018]["calls"] == 8 * 10 * 50
    assert geometry == {"kernel": [14, 14]}
