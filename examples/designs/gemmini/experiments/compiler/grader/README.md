# Gemmini compiler grading

[run.json](../run.json) declares tier commands and thresholds. [run-fpga.json](../run-fpga.json) also declares a final FPGA confirmation. Both require the compiler to accept `merlin_iface`. The grader applies the candidate's shared plan before target compilation.

| Evidence | How it is checked |
| --- | --- |
| Compiler structure | Check the manifest, generated dialects and target passes. Probe unseen products and connected programs through the declared chain. |
| Numerical correctness | Execute sampled programs and the public int8 phase against independent expected outputs. |
| Device execution | Skip accelerator commands on Spike and check whether results still agree. Check command traces for the final fence and output coverage. |
| Performance | Compare development programs and captured operands on Annotated Spike, report untimed cases separately, and confirm selected changes on cycle-accurate RTL. |
| Model compilation | Compile and link the development phases whole. Measure captured contraction sites, independent sections and stitched sections where the stage requests them. |
| Held-out behavior | Draw fresh cases and evaluate distinct captured inputs after the run stops. |

The grader reads `MERLIN_BUNDLE_RESNET50` for the development capture, `MERLIN_QUALIFY_BUNDLE` for held-out evaluation, and `MERLIN_RTL_FACTS` for command checks. The [study preflight](../../../../../tutorials/02c-coverage-and-study-handoff.ipynb) checks the inputs before launch. For the FPGA variant, the grading host also needs the configured FireSim manager and image access.

Use `merlin oot sims --target gemmini --check` to inspect available engines. Simulator fidelity, toolchain and engine build are part of each performance record. See [simulator configuration](../../../sims/README.md) and [OOT grading](../../../../../../docs/oot-repository-format.md).
