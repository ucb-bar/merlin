"""The nv_small build of NVDLA, the smallest configuration its C model and RTL both support."""

from dataclasses import dataclass
from typing import ClassVar

REVISION = "1a65f1f5b48268accaa47c95f95c2601918be095"
PROFILE = "nv_small"
XLEN = 32


@dataclass(frozen=True)
class NvdlaConfig:
    """``atomic_c`` input channels and ``atomic_k`` kernels are multiplied per cycle. Memory holds ``atom_bytes`` channels of a pixel
    together. The line buffer of PDP holds ``pool_columns`` output columns, shared by the lines that one window of input reaches.
    The host writes registers of XLEN bits over the configuration space bus (CSB)."""
    atomic_c: int = 8
    atomic_k: int = 8
    atom_bytes: int = 8
    cbuf_banks: int = 32
    cbuf_bank_entries: int = 512
    cbuf_entry_bytes: int = 8
    pool_columns: int = 1024
    address_bits: int = 32

    csb_address_bits: ClassVar[int] = 16
    register_groups: ClassVar[int] = 2

    @property
    def cbuf_bytes(self):
        return self.cbuf_banks * self.cbuf_bank_entries * self.cbuf_entry_bytes

    @property
    def macs(self):
        return self.atomic_c * self.atomic_k


def configuration(cfg):
    return {
        "schema": "merlin.design.config",
        "target": "nvdla",
        "parameters": {
            "profile": PROFILE, "atomic_c": cfg.atomic_c, "atomic_k": cfg.atomic_k, "atom_bytes": cfg.atom_bytes,
            "cbuf_banks": cfg.cbuf_banks, "cbuf_bank_entries": cfg.cbuf_bank_entries,
            "cbuf_entry_bytes": cfg.cbuf_entry_bytes, "pool_columns": cfg.pool_columns, "address_bits": cfg.address_bits,
        },
        "constants": {
            "REVISION": REVISION, "PROFILE": PROFILE, "XLEN": XLEN, "MACS": cfg.macs,
            "CBUF_BYTES": cfg.cbuf_bytes, "CBUF_BANKS": cfg.cbuf_banks, "CBUF_BANK_ENTRIES": cfg.cbuf_bank_entries,
            "POOL_COLUMNS": cfg.pool_columns,
            "CSB_ADDRESS_BITS": cfg.csb_address_bits, "REGISTER_GROUPS": cfg.register_groups,
        },
        "domains": {
            "profile": {"role": "fixed", "values": [PROFILE]},
            "atomic_c": {"role": "architectural", "values": [8]},
            "atomic_k": {"role": "architectural", "values": [8]},
            "cbuf_banks": {"role": "architectural", "values": [32]},
        },
        "unresolved": ["Only nv_small is described. Another NVDLA configuration changes atom sizes, CBUF geometry and "
                       "the available blocks, and needs its own generated register file and simulators."],
    }
