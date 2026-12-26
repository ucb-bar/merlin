"""Write the files of a device image and the part of ``compile.json`` that describes them.

A generated compiler has this file as ``tools/_image.py``. It uses only the standard library, because Merlin's source is
not available where a compiler runs. Merlin checks the result again when it loads the image.
"""

import hashlib
import json


def publish(directory, source, digests, *, code, abi, metadata):
    """Write ``program.bin`` and ``abi.json`` and return their entry for ``compile.json``.

    ``source`` is the program as the compiler read it. ``digests`` is the target's entry in ``design_digests`` of the
    compile context. ``metadata`` names the ``mapping`` or the ``mappings`` of the program, the ``format`` of the code
    and, for ``raw-le32`` or ``raw-le64``, its ``word_count``. The number is the smallest power of two that holds every instruction of
    the design. The bits of a word above its instruction are 0.
    """
    if not isinstance(code, bytes) or not code or not isinstance(abi, dict):
        raise ValueError("a device image needs nonempty bytes and an ABI object")
    if metadata.keys() - {"mapping", "mappings", "format", "word_count"} or not metadata.get("format"):
        raise ValueError("the metadata of a device image has mapping or mappings, format and an optional word_count")
    mappings = [metadata["mapping"]] if "mapping" in metadata else list(dict.fromkeys(metadata["mappings"]))
    description = (json.dumps(abi, indent=2, sort_keys=True) + "\n").encode()
    (directory / "program.bin").write_bytes(code)
    (directory / "abi.json").write_bytes(description)
    image = {"path": "program.bin", "abi": "abi.json", "format": metadata["format"],
             "sha256": hashlib.sha256(code).hexdigest(), "abi_sha256": hashlib.sha256(description).hexdigest(),
             "isa_sha256": digests["isa_sha256"]}
    if "word_count" in metadata:
        image["word_count"] = metadata["word_count"]
    return {"input_sha256": hashlib.sha256(source).hexdigest(), "design_sha256": digests["design_sha256"],
            **({"mapping": mappings[0]} if len(mappings) == 1 else {"mappings": mappings}), "device_image": image}
