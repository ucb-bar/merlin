"""Bind source-run first-flow attention values to the exact native export graph."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from smolvla_native_flow_loader import PLAN, get_model_and_inputs

SOURCE_RECEIPT = Path(
    "/scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111/.tmp/all-attention-operands-v1/receipt.json"
)
OUTPUT_BASE = Path("/scratch/agustin/merlin/tasks/smolvla-compiler-utilization-20261111/.tmp")


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class _Operands(torch.fx.Interpreter):
    def __init__(self, module):
        super().__init__(module)
        self.matmul_values = []

    def run_node(self, node):
        if node.op == "call_function" and node.target == torch.ops.aten.matmul.default:
            args, _ = self.fetch_args_kwargs_from_env(node)
            self.matmul_values.append((args[0].detach().clone(), args[1].detach().clone()))
        return super().run_node(node)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-bias", action="store_true")
    options = parser.parse_args()
    output_path = OUTPUT_BASE / (
        "native-attention-bias-split-policy-v1.json" if options.split_bias else "native-attention-policy-v1.json"
    )
    program, inputs = get_model_and_inputs(split_bias=options.split_bias)
    source = json.loads(SOURCE_RECEIPT.read_bytes())
    plan = json.loads(PLAN.read_bytes())
    if source["quantization_id"] != plan["quantization_id"] or len(source["records"]) != 16:
        raise ValueError("attention source receipt is not the pinned first-flow session")
    nodes = [
        node
        for node in program.graph.nodes
        if node.op == "call_function" and node.target == torch.ops.aten.matmul.default
    ]
    if len(nodes) != 32:
        raise ValueError("native flow source attention census differs")
    with torch.no_grad():
        replay = _Operands(program.module())
        output = replay.run(*inputs)
    outputs = output if isinstance(output, (tuple, list)) else (output,)
    print("runtime output hashes", [(list(value.shape), tensor_sha(value)) for value in outputs], flush=True)
    output_hashes = {tensor_sha(value) for value in outputs}
    if len(replay.matmul_values) != 32 or (
        not options.split_bias and source["source_first_flow_sha256"] not in output_hashes
    ):
        raise ValueError("native view first-flow result differs from independent source run")
    rows = []
    for layer, record in enumerate(source["records"]):
        if record["layer"] != layer:
            raise ValueError("attention source layer sequence differs")
        qproj = f"vlm_with_expert.lm_expert.layers.{layer}.self_attn.q_proj"
        if qproj not in plan["selected_scale_codes"]:
            raise ValueError("attention site has no selected source q projection")
        site = "model." + qproj.removesuffix(".q_proj")
        for offset, kind in enumerate(("qk", "pv")):
            node, (lhs, rhs) = nodes[2 * layer + offset], replay.matmul_values[2 * layer + offset]
            left, right = record[kind + "_lhs"], record[kind + "_rhs"]
            if (
                list(lhs.shape)[-3:] != left["shape"]
                or list(rhs.shape)[-3:] != right["shape"]
                or (
                    not options.split_bias and (tensor_sha(lhs) != left["sha256"] or tensor_sha(rhs) != right["sha256"])
                )
                or list(node.meta["val"].shape)[-3:]
                != (record["masked_scores"]["shape"] if kind == "qk" else record["pv_output"]["shape"])
            ):
                raise ValueError(f"attention source operand shape/bytes differ at layer {layer} {kind}")
            rows.append(
                {
                    "node_id": node.meta["_m2m_node_id"],
                    "site": site,
                    "kind": kind,
                    "lhs_code": left["static_e8m0_code"],
                    "rhs_code": right["static_e8m0_code"],
                    "lhs_shape": list(lhs.shape),
                    "rhs_shape": list(rhs.shape),
                    "output_shape": list(node.meta["val"].shape),
                    "lhs_source_sha256": left["sha256"],
                    "rhs_source_sha256": right["sha256"],
                    "lhs_target_prequant_sha256": tensor_sha(lhs),
                    "rhs_target_prequant_sha256": tensor_sha(rhs),
                    "lhs_target_clipped_elements": int(
                        (lhs.to(torch.bfloat16).float().abs() * (2.0 ** (127 - left["static_e8m0_code"])) > 448.0).sum()
                    ),
                    "rhs_target_clipped_elements": int(
                        (
                            rhs.to(torch.bfloat16).float().abs() * (2.0 ** (127 - right["static_e8m0_code"])) > 448.0
                        ).sum()
                    ),
                    "source_region_id": record["source_graph"][kind]["region_id"],
                }
            )
    policy = {
        "schema": "atlas.preapplied_source_attention_policy.v1",
        "source_export_sha256": program.session_provenance["source_export_sha256"],
        "source_attention_receipt_sha256": hashlib.sha256(SOURCE_RECEIPT.read_bytes()).hexdigest(),
        "quantization_id": plan["quantization_id"],
        "stage": "flow_denoise",
        "source_first_flow_sha256": source["source_first_flow_sha256"],
        "target_pre_attention_flow_sha256": tensor_sha(outputs[0]),
        "source_value_binding": (
            "target_after_separate_bias_add_calibrated_from_original_source"
            if options.split_bias
            else "byte_exact_original_torchao_source"
        ),
        "source_matmuls": rows,
    }
    if policy["source_export_sha256"] != program.session_provenance["source_export_sha256"]:
        raise ValueError("native source graph identity differs")
    output_path.write_text(json.dumps(policy, sort_keys=True, indent=2) + "\n")
    print(
        json.dumps(
            {
                "policy": str(output_path),
                "sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
                "matmuls": len(rows),
                "source_flow_output_sha256": source["source_first_flow_sha256"],
            }
        )
    )


if __name__ == "__main__":
    main()
