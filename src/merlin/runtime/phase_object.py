import re


_CALL_RELOCATION = r"R_RISCV_CALL(?:_PLT)?\b"


def phase_library_calls(code, *, admitted):
    return set().union(*(_section_library_calls(section, admitted)
                         for section in re.split(r"^Disassembly of section .*:$", code, flags=re.M)))


def _section_library_calls(code, admitted):
    instructions = {int(address, 16): op.strip() for address, op in re.findall(
        r"^[ \t]*([0-9a-f]+):[ \t]+((?!R_RISCV_)\S[^\n]*)", code, flags=re.M)}
    indirect = {address for address, op in instructions.items()
                if re.match(r"(?:c\.)?(?:call|tail|jal|jalr|jr)\b", op)}
    direct = {}
    for address, target in re.findall(
            r"^[ \t]*([0-9a-f]+):[ \t]+" + _CALL_RELOCATION + r"([^\n]*)", code, flags=re.M):
        pc = int(address, 16)
        target = target.strip()
        if (target not in admitted or pc + 4 in direct
                or not re.fullmatch(r"auipc\s+ra,\s*0x0", instructions.get(pc, ""))
                or not re.fullmatch(r"jalr\s+ra(?:\s+<[^>]+>)?", instructions.get(pc + 4, ""))):
            raise ValueError("static merlin.c phase has an unverified call relocation")
        direct[pc + 4] = target
    if set(direct) != indirect:
        raise ValueError("static merlin.c phase contains an unverified call instruction")
    return set(direct.values())


def phase_stack_usage(object_path, entry, *, admitted):
    from merlin.infra.processes import run
    from merlin.runtime.artifact import llvm_tool

    symbols = run([llvm_tool("llvm-nm"), "--defined-only", "--extern-only", object_path]).output.splitlines()
    unresolved = {line.split()[-1] for line in
                  run([llvm_tool("llvm-nm"), "--undefined-only", object_path]).output.splitlines() if line.strip()}
    code = run([llvm_tool("llvm-objdump"), "--disassemble", "--reloc", "--no-show-raw-insn", object_path]).output
    stack = run([llvm_tool("llvm-readobj"), "--stack-sizes", "--relocations", object_path]).output
    relocated = re.findall(r"^\s*0x[0-9a-fA-F]+\s+" + _CALL_RELOCATION, stack, flags=re.M)
    decoded = re.findall(r"^[ \t]*[0-9a-f]+:[ \t]+" + _CALL_RELOCATION, code, flags=re.M)
    if len(relocated) != len(decoded):
        raise ValueError("static merlin.c phase contains an unverified call relocation")
    frames = re.findall(r"Functions: \[([^]]+)\]\s+Size: (0x[0-9a-fA-F]+)", stack)
    libraries = phase_library_calls(code, admitted=admitted)
    if (len(symbols) != 1 or symbols[0].split()[1:] != ["T", entry] or unresolved != libraries
            or len(frames) != 1 or frames[0][0] != entry):
        raise ValueError(f"static merlin.c phase needs one measured RV64 entry: {entry}")
    return int(frames[0][1], 16), libraries
