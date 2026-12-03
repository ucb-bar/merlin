import json
import os
from pathlib import Path
import subprocess
import sys

from merlin.runtime.artifact import llvm_tool

from . import FUNCTIONS, FUNCTIONS64, HEADER_PATH, POLICY_PATH, ROOT, HostMath, load_policy, sha256
from .build import FLAGS, compiler, target_flags

VECTORS_PATH = ROOT / 'qualification-vectors.json'
_WRAPPER_SHA256 = '07b86e1efeabf5bf61db9b3aec3e3049cad41f21e4a0d25e4b08c8184f078218'
_SUPPORT_DIGESTS = {
    'host_math.h': 'ecb1fdfc21a0bf7c6e382a961060dca7a33bad269ab9e2a8caa55cc11d56820e',
    'round_support.c': 'd61314e5847ee60f882c95d6b76c0f9f5e95880e949090bfad74e9587d5e5049',
    'supplier_support.h': '30577c9f56c7dbe32a25ee60146fb61b616777334215c1cc7d1197ed542ad9a7',
}


def _run(command, stream, purpose, *, timeout=120):
    try:
        subprocess.run(['nice', '-n', '10', *map(str, command)], check=True, timeout=timeout,
                       stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as error:
        raise ValueError(f'{purpose} failed (status {error.returncode}); see {stream.name}') from error
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(f'{purpose} failed: {error}; see {stream.name}') from error


def _archive_probe(vectors):
    lines = ['#include "host_math.h"', '#include <stdint.h>']
    for width, scalar in ((32, 'float'), (64, 'double')):
        lines += [
            f'typedef union {{ uint{width}_t word; {scalar} value; }} bits{width};',
            f'static {scalar} input{width}(uint{width}_t word) {{ return (bits{width}){{.word = word}}.value; }}',
            f'static uint{width}_t output{width}({scalar} value) {{ return (bits{width}){{.value = value}}.word; }}',
        ]
    lines += ['int main(void) {', '    if (!merlin_host_check_fp_env()) return 1;']
    for name, cases in vectors.items():
        status = FUNCTIONS.index(name) + 2
        width = 64 if name in FUNCTIONS64 else 32
        for *words, expected in cases:
            args = ', '.join(f'input{width}(UINT{width}_C(0x{word:x}))' for word in words)
            lines.append(f'    if (output{width}(merlin_host_{name}({args})) != '
                         f'UINT{width}_C(0x{expected:x})) return {status};')
    return '\n'.join([*lines, '    return 0;', '}', ''])


def _qualify_archive(target, archive, probe, log):
    binary = archive.parent / 'qualify.elf'
    flags = []
    if target == 'rv64':
        flags = ['-static', '-nostartfiles', '-Wl,--no-relax,-Ttext-segment=0x80000000',
                 ROOT / 'qualification_rv64.S']
    _run([compiler(target), *FLAGS, *target_flags(target), '-I', ROOT, *flags, probe, archive, '-o', binary],
         log, f'{target} host-math probe link')
    command = [binary]
    if target == 'rv64':
        command = [os.environ.get('SPIKE', 'spike'), '--isa=rv64gc', '-m64', binary]
    _run(command, log, f'{target} host-math archive self-test')


def _receipt(target, archive, policy, policy_sha256):
    record = json.loads((archive.parent / 'build-receipt.json').read_text())
    if sha256(archive.parent / 'wrapper.c') != _WRAPPER_SHA256:
        raise ValueError(f'{target} host-math wrapper differs from the qualified digest')
    sources = {Path(entry['source']).name: entry['sha256'] for entry in policy['functions'].values()}
    sources['wrapper.c'] = _WRAPPER_SHA256
    sources['round_support.c'] = _SUPPORT_DIGESTS['round_support.c']
    expected = dict(schema='merlin.host_math.build.v1', target=target, policy_sha256=policy_sha256,
                    complete=True, header_sha256=sha256(HEADER_PATH), source_sha256=sources,
                    wrapper_sha256=sources['wrapper.c'], support_sources_sha256=policy['support_sources'],
                    support_header_sha256=_SUPPORT_DIGESTS['supplier_support.h'], archive_sha256=sha256(archive))
    if any(record.get(key) != value for key, value in expected.items()) or record.get('functions') != list(policy['functions']):
        raise ValueError(f'{target} host-math archive differs from its build receipt')
    return record


def qualify_supplier(objects, out, log, *, policy_sha256, vectors_sha256):
    functions = set()
    for obj in objects:
        undefined = subprocess.check_output([llvm_tool('llvm-nm'), '--undefined-only', obj], text=True)
        functions.update(line.split()[-1] for line in undefined.splitlines() if line.strip())
    if not functions:
        return [], {}

    if sha256(POLICY_PATH) != policy_sha256:
        raise ValueError('host-math policy differs from the qualified digest')
    if sha256(VECTORS_PATH) != vectors_sha256:
        raise ValueError('host-math vectors differ from the qualified digest')
    for name, expected in _SUPPORT_DIGESTS.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f'host-math source differs from the qualified digest: {name}')
    policy = load_policy(required=functions)
    symbols = {policy['functions'][name]['symbol'] for name in functions} | {'merlin_host_check_fp_env'}
    vectors = {name: [tuple(int(word, 16) for word in case) for case in cases]
               for name, cases in json.loads(VECTORS_PATH.read_text()).items() if name in functions}
    if vectors.keys() != functions or not all(vectors.values()):
        raise ValueError('host-math vectors do not cover every required function')

    archives = {}
    with log.open('w') as stream:
        _run([sys.executable, ROOT / 'build.py', '--out', out], stream, 'host-math supplier build')
        probe = out / 'qualify.c'
        probe.write_text(_archive_probe(vectors))
        for target in ('rv64', 'x86'):
            archive = out / target / 'libmerlin-host-math.a'
            record = _receipt(target, archive, policy, policy_sha256)
            table = subprocess.check_output([llvm_tool('llvm-nm'), '--defined-only', '--extern-only', archive], text=True)
            exports = {fields[-1] for line in table.splitlines()
                       if len(fields := line.split()) == 3 and fields[-2] == 'T'}
            if not symbols <= exports:
                raise ValueError(f'{target} host-math archive is missing required definitions')
            _qualify_archive(target, archive, probe, stream)
            if sha256(archive) != record['archive_sha256']:
                raise ValueError(f'{target} host-math archive changed during the self-test')
            archives[target] = dict(path=archive, sha256=record['archive_sha256'])
        evaluator = HostMath(out / 'x86', required=functions)
        for name, cases in vectors.items():
            for *words, expected in cases:
                actual = evaluator.call_bits(name, *words)
                if actual != expected:
                    raise ValueError(f'x86 host-math evaluator self-test failed for {name}{tuple(map(hex, words))}: '
                                     f'expected {expected:#x}, got {actual:#x}')
        stream.write(f'host-math self-tests passed for {", ".join(sorted(functions))}\n')
    return sorted(functions), archives
