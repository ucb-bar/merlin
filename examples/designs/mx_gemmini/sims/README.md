# MX-Gemmini simulators

No fidelity level is declared yet, because this host has no simulator for MX-Gemmini:

| level | what it would need | on this host |
|---|---|---|
| functional | a Spike extension that models the MX commands (FP8/FP6/FP4 operands, E8M0 scale blocks) | none: chipyard's `libgemmini.so` models integer Gemmini only |
| cycle-approx | a timing profile and provider for Annotated Spike bound to such an extension | none |
| cycle-accurate | a Verilator or gsim build of `MxGemminiRocketConfig` | only the elaborated FIRRTL, in the task's `.tmp/gemmini-mx-elab`; no simulator has been compiled from it |
| fpga-sim | a FireSim bitstream with the MX unit | none |

To add a level, write `<level>.json` (`merlin.oot.sims.v1`) next to this file. Give each option its generic driver: `spike`, `verilator`, `gsim`, `annotated-spike` or `firesim`. Give it the binaries by role, with their sha256, and the sources they were built from. Use `"driver": null` for an option that is declared but cannot run yet. See `../../gemmini/sims/` for complete examples. `merlin oot sims --target mx_gemmini` lists this design as declaring nothing.
