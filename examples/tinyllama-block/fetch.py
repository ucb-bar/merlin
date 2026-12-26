"""Download layer 0 of TinyLlama-1.1B-Chat and the embeddings of a prompt, 90 MB instead of the whole 2.2 GB file: fetch.py OUT

The checkpoint is one safetensors file: eight bytes with the length of a JSON header, the header, then the tensors. The
server answers requests for byte ranges, so only the wanted tensors are read.
"""
import hashlib, json, struct, sys, urllib.request
from pathlib import Path

import numpy as np

REVISION = "fe8a4ea1ffedaf415f4da2f062534de366a451e6"
BASE = f"https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/{REVISION}/"
PROMPT = ("A systolic array multiplies matrices by passing numbers between neighbouring cells, so that each value read "
          "from memory is used many times before it leaves the array and the memory")
TOKENS = 32


def read(name, start=None, size=None):
    headers = {"User-Agent": "python-urllib"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{start + size - 1}"
    with urllib.request.urlopen(urllib.request.Request(BASE + name, headers=headers), timeout=120) as answer:
        data = answer.read()
    if size is not None and len(data) != size:
        raise ValueError(f"{name}: got {len(data)} bytes, wanted {size}")
    return data


def main(out):
    """Write tokenizer.json, layer0.npz and SOURCE.json into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.json").write_bytes(read("tokenizer.json"))
    from tokenizers import Tokenizer
    ids = Tokenizer.from_file(str(out / "tokenizer.json")).encode(PROMPT).ids
    print(len(ids), "tokens in the prompt")
    if len(ids) < TOKENS:
        raise ValueError("the prompt is too short")
    ids = ids[:TOKENS]
    length, = struct.unpack("<Q", read("model.safetensors", 0, 8))
    header = json.loads(read("model.safetensors", 8, length))
    tensors = {}

    def tensor(name, row=None):
        record = header[name]
        if record["dtype"] != "BF16":
            raise ValueError(f"{name} is {record['dtype']}")
        start, end = record["data_offsets"]
        shape = record["shape"]
        if row is not None:
            width = 2 * shape[1]
            start, end, shape = start + row * width, start + (row + 1) * width, shape[1:]
        words = np.frombuffer(read("model.safetensors", 8 + length + start, end - start), "<u2").reshape(shape)
        return (words.astype(np.uint32) << 16).view(np.float32)

    prefix = "model.layers.0."
    for name in header:
        if name.startswith(prefix):
            tensors[name.removeprefix(prefix)] = tensor(name)
            print(name, tensors[name.removeprefix(prefix)].shape, flush=True)
    tensors["input"] = np.stack([tensor("model.embed_tokens.weight", row) for row in ids])
    np.savez(out / "layer0.npz", token_ids=np.array(ids), **tensors)
    digest = hashlib.sha256((out / "layer0.npz").read_bytes()).hexdigest()
    (out / "SOURCE.json").write_text(json.dumps({"base": BASE, "prompt": PROMPT, "tokens": ids, "layer0_npz_sha256": digest}, indent=1))


main(Path(sys.argv[1]))
