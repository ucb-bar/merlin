"""The destination lies between the source indices in the instruction word."""

from merlin.contracts.isa.fields import bits
from merlin.contracts.isa.rv32 import Commands, InstructionForm, RegisterBankEncoding

from .config import CONFIG


class RelayEncoding:
    bank = RegisterBankEncoding("cells", count=CONFIG.registers, hardwired_zero=False)
    code = bits("choice", 14, 12)
    tag = bits("tag", 31, 25)
    word = InstructionForm(
        0x5B,
        (bank.read(11, 7, name="north"), bank.write(19, 15, name="south"), bank.read(24, 20, name="east")),
        (code, tag), (("tag", 13),),
    )
    arithmetic = Commands.by(word, "choice", LOW=2, SCALE=3, DISTANCE=4, COMBINE=5, HIGH=6)
