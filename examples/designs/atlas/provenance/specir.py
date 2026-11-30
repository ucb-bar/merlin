"""Account for one documented field exposed by the historical Atlas emitter."""


def public_additions(public, native):
    row = next(row for row in public if row["id"] == "DMA_CONFIG_ANY")
    original = next(row for row in native if row["id"] == "DMA_CONFIG_ANY")
    channel = {"name": "channel", "offset": 12, "width": 3, "step": 1, "unit": "dma_channel"}
    if channel in row["operands"] and channel not in original["operands"]:
        if "ignored" not in original.get("effect", ""):
            raise ValueError("Atlas DMA_CONFIG_ANY no longer declares channel bits ignored")
        row["operands"].remove(channel)
        return ["DMA_CONFIG_ANY.channel exposes ignored bits 14:12 for legacy encoding"]
    return []
