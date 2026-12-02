p = "adapter/atlas_m2m_adapter/preapplied_e8m0.py"
s = open(p).read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)


rep(
    """    attention_source_export_sha256: str | None = None,
) -> dict:""",
    """    attention_source_export_sha256: str | None = None,
    patch_sites: dict[str, dict] | None = None,
    patch_policy_sha256: str | None = None,
) -> dict:""",
)
rep(
    """    source view. Every captured site must match that immutable record.
    \"\"\"""",
    """    source view. Every captured site must match that immutable record.

    ``patch_sites`` names patch Conv2d sites lowered to one qlinear by the
    model2MLIR patch view. Their FP8 packing is a separately identified policy
    outside the TorchAO Linear plan: each needs ``codes`` (activation, weight)
    and ``weight_fp8_sha256``, and the policy file digest must be pinned.
    \"\"\"""",
)
rep(
    """    state = dict(program.state_dict)""",
    """    patch_sites = patch_sites or {}
    patches = {}
    if patch_sites:
        if (not _sha(patch_policy_sha256) or set(patch_sites) & set(selected)
                or set(patch_sites) & set(attention_sites)):
            raise ValueError("native patch convolution requires a disjoint source-bound policy")
        for site, rule in patch_sites.items():
            codes = rule.get("codes") if isinstance(rule, dict) else None
            if (not isinstance(site, str) or not site or set(rule) != {"codes", "weight_fp8_sha256"}
                    or not isinstance(codes, (tuple, list)) or len(codes) != 2
                    or any(type(code) is not int or not 95 <= code <= 159 for code in codes)
                    or not _sha(rule["weight_fp8_sha256"])):
                raise ValueError(f"invalid preapplied patch convolution site or scale policy: {site}")
            patches[site] = tuple(codes)
    elif patch_policy_sha256 is not None:
        raise ValueError("patch convolution policy digest has no selected site")

    state = dict(program.state_dict)""",
)
rep(
    """    policy["sites"].update({site: {"status": "quantized", "kind": "attention"}
                            for site in attention_sites})
    for site, (act_code, weight_code) in selected.items():
        weight = state.get(f"{site}.weight_codes")
        exponent = state.get(f"{site}.weight_scale_exp")
        if weight is None or exponent is None:
            continue  # Site is outside this captured stage; _calls must not reference it.
        if (weight.dtype != torch.uint8 or tensor_record(weight)["sha256"] != source_weight_sha256[site]""",
    """    policy["sites"].update({site: {"status": "quantized", "kind": "attention"}
                            for site in attention_sites})
    # A patch view is one qlinear over exact receptive fields: same call
    # binding as Linear, distinct policy identity in the manifest.
    policy["sites"].update({
        site: {"status": "quantized", "kind": "linear",
               "weight": {"codes": f"{site}.weight_codes", "scale_exp": f"{site}.weight_scale_exp"}}
        for site in patches
    })
    expected_weights = {**source_weight_sha256,
                        **{site: rule["weight_fp8_sha256"] for site, rule in patch_sites.items()}}
    for site, (act_code, weight_code) in {**selected, **patches}.items():
        weight = state.get(f"{site}.weight_codes")
        exponent = state.get(f"{site}.weight_scale_exp")
        if weight is None or exponent is None:
            if site in patches:
                raise ValueError(f"selected patch convolution is outside the captured stage: {site}")
            continue  # Site is outside this captured stage; _calls must not reference it.
        if (weight.dtype != torch.uint8 or tensor_record(weight)["sha256"] != expected_weights[site]""",
)
rep(
    """            else:
                if tag:
                    raise ValueError(f"preapplied E8M0 linear quantizer tag differs: {site}")
                act_code = selected[site][0]""",
    """            else:
                if tag:
                    raise ValueError(f"preapplied E8M0 linear quantizer tag differs: {site}")
                act_code = (patches.get(site) or selected[site])[0]""",
)
rep(
    """    if any(any(count != 1 for count in row.values()) for row in attention_counts.values()):
        raise ValueError("native attention call census differs from one QK/PV pair per site")""",
    """    if any(any(count != 1 for count in row.values()) for row in attention_counts.values()):
        raise ValueError("native attention call census differs from one QK/PV pair per site")
    patch_counts = Counter((row["site_id"], row["target"]) for row in calls if row["site_id"] in patches)
    if (any(patch_counts[(site, target)] != 1 for site in patches
            for target in ("atlas.quantize_act.default", "atlas.qlinear.default"))
            or len(patch_counts) != 2 * len(patches)):
        raise ValueError("native patch convolution census differs from one quantizer/qlinear pair per site")""",
)
rep(
    """            for site in [*selected, *attention_sites]
        ],""",
    """            for site in [*selected, *attention_sites]
        ] + [
            {"site_id": site, "status": "quantized", "kind": "patch_conv2d_as_linear",
             "execution_route": "atlas.native_fp8"}
            for site in patches
        ],""",
)
rep(
    """    json.dumps(manifest, sort_keys=True, allow_nan=False)
    return manifest""",
    """    if patches:
        manifest["patch_conv"] = {
            "policy_sha256": patch_policy_sha256,
            "static_scale_codes": {site: list(codes) for site, codes in patches.items()},
            "source_weight_fp8_sha256": {site: rule["weight_fp8_sha256"] for site, rule in patch_sites.items()},
        }
    json.dumps(manifest, sort_keys=True, allow_nan=False)
    return manifest""",
)
rep("import hashlib\nimport json\n", "import hashlib\nimport json\nfrom collections import Counter\n")
open(p, "w").write(s)
