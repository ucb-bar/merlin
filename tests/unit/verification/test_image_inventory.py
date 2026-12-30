"""Application weights need both the right program and the right ordered ports."""

import json

import pytest

from merlin.verification.application_images import inventory
from merlin.common.digest import sha256_file


def archive(root, *, change_port=False, drop_launch=False):
    def write(path, content):
        path.write_text(json.dumps(content))
        return sha256_file(path)

    programs, directories = [], []
    for i in range(2):
        folder = root / "compiled" / str(i)
        folder.mkdir(parents=True)
        path = folder / "program.bin"
        path.write_bytes(b"abcd")
        digest = sha256_file(path)
        write(folder / "compile.json", {"device_image": {"sha256": digest}})
        abi = write(folder / "abi.json", {
            "inputs": [{"index": 0, "address": 8 if i and change_port else 0}], "outputs": [], "note": i,
        })
        programs.append({"program_sha256": digest, "abi_sha256": abi, "launches": 2,
                         "words": 1, "instructions_executed": 2})
        directories.append(f"/old/root/compiled/{i}")
    receipt = write(root / "application.json", {"calls": [{"programs": programs, "image_directories": directories}]})
    machine = {"image_sha256": [digest], "image_launches": 3 if drop_launch else 4, "physical_instructions": 4}
    return write(root / "index.json", {
        "models": {"application": {"receipt": "application.json", "receipt_sha256": receipt, "machine": machine}},
    })


def test_check_all_bindings_even_after_a_binary_was_seen(tmp_path):
    pin = archive(tmp_path)
    images, report = inventory(tmp_path, pin)
    assert len(images) == 1
    assert report["models"]["application"]["launches"] == dict.fromkeys(images, 4)
    (tmp_path / "compiled/1/abi.json").write_text("{}")
    with pytest.raises(ValueError, match="changed receipt"):
        inventory(tmp_path, pin)


@pytest.mark.parametrize(("case", "refusal"), [
    ("drop_launch", "inconsistent image inventory"),
    ("change_port", "different input or output contracts"),
])
def test_reject_unbound_aggregate(tmp_path, case, refusal):
    pin = archive(tmp_path, **{case: True})
    with pytest.raises(ValueError, match=refusal):
        inventory(tmp_path, pin)
