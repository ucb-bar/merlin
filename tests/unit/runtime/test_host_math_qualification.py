import json

import pytest

from merlin.runtime.host_math_supplier import POLICY_PATH, load_policy, sha256
from merlin.runtime.host_math_supplier.build import build
from merlin.runtime.host_math_supplier.qualification import _archive_probe, _qualify_archive, _receipt


@pytest.fixture(scope='module')
def native_archive(tmp_path_factory):
    out = tmp_path_factory.mktemp('host-math')
    build('x86', out, POLICY_PATH)
    return out / 'x86/libmerlin-host-math.a'


def test_native_host_math_qualification_checks_result_bits(native_archive, tmp_path):
    probe = tmp_path / 'qualify.c'
    cases = {'sqrtf': [(0x80000000, 0x80000000)], 'pow': [(0x4000000000000000, 0x4008000000000000,
                                                             0x4020000000000000)]}
    with (tmp_path / 'qualify.log').open('w') as log:
        probe.write_text(_archive_probe(cases))
        _qualify_archive('x86', native_archive, probe, log)
        cases['sqrtf'] = [(0x80000000, 0)]
        probe.write_text(_archive_probe(cases))
        with pytest.raises(ValueError, match='x86 host-math archive self-test failed'):
            _qualify_archive('x86', native_archive, probe, log)


def test_host_math_archive_must_match_this_build_receipt(native_archive, tmp_path):
    policy = load_policy()
    digest = sha256(POLICY_PATH)
    record = _receipt('x86', native_archive, policy, digest)
    assert record['archive_sha256'] == sha256(native_archive)

    archive = tmp_path / native_archive.name
    archive.write_bytes(native_archive.read_bytes() + b'changed')
    (tmp_path / 'build-receipt.json').write_text(json.dumps(record))
    (tmp_path / 'wrapper.c').write_bytes((native_archive.parent / 'wrapper.c').read_bytes())
    with pytest.raises(ValueError, match='differs from its build receipt'):
        _receipt('x86', archive, policy, digest)


def test_host_math_wrapper_must_match_the_qualified_source(native_archive, tmp_path):
    policy = load_policy()
    digest = sha256(POLICY_PATH)
    record = _receipt('x86', native_archive, policy, digest)
    archive = tmp_path / native_archive.name
    archive.write_bytes(native_archive.read_bytes())
    wrapper = tmp_path / 'wrapper.c'
    wrapper.write_bytes((native_archive.parent / wrapper.name).read_bytes() + b'\n/* changed */\n')
    record['wrapper_sha256'] = record['source_sha256'][wrapper.name] = sha256(wrapper)
    (tmp_path / 'build-receipt.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='wrapper differs from the qualified digest'):
        _receipt('x86', archive, policy, digest)
