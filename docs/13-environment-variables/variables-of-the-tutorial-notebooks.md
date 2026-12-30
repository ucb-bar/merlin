# Variables of the tutorial notebooks

The [two CPU exercises](../../examples/tutorials/README.md#run-in-google-colab) need no **path overrides**. Several local tutorials require a previous run, an external checkout or a toolchain. Use the [notebook guide](../../examples/tutorials/README.md) to check those prerequisites and the table below to point Merlin to your files.

## Set a variable for a notebook

Export the variable in the shell that starts Jupyter:

```sh
export MERLIN_TUTORIAL_STUDY_REPEAT=out/experiments/gemmini/compiler/runs/<run>/EL2/rep-0
jupyter lab examples/tutorials/03-agentic-loop-experiment.ipynb
```

The path is relative to the repository. The notebook then displays that repeat; unset, it takes the latest completed one it finds. Merlin's commands do not read these variables.

## Variables by notebook

| Notebook | Variables |
| --- | --- |
| [01](../../examples/tutorials/01-pytorch-to-placed-mlir.ipynb) PyTorch to placed MLIR | `MERLIN_TUTORIAL_M2M_PYTHON`: a Python interpreter that has the frontend installed |
| [01a](../../examples/tutorials/01a-nums-to-torchao.ipynb) numerics | `MERLIN_PENGUIN_PERFMODEL` |
| [02](../../examples/tutorials/02-experiment-prep.ipynb) experiment preparation | `MERLIN_PREP_RUN`, `MERLIN_PREP_CAPTURES`, `MERLIN_PREP_FORWARD_EXPORT` |
| [02b](../../examples/tutorials/02b-dispatch-and-native-validation.ipynb) dispatch validation | `MERLIN_ATLAS_MEASURE_SPEC`, set by the notebook for a program it starts |
| [02c](../../examples/tutorials/02c-coverage-and-study-handoff.ipynb) coverage and handoff | `MERLIN_PREP_CCA_RUN`, `MERLIN_PREP_TORCHAO_RUN`, `MERLIN_OOT_OPTIMIZATION_RUN`, and `MERLIN_PREP_RESNET_<NAME>` with `CALIBRATION`, `FP32_EXPORT`, `HELD_OUT_INPUTS`, `ROSTER`, `TORCH_HOME` |
| [02d](../../examples/tutorials/02d-operand-shapes.ipynb) operand shapes | `MERLIN_OPERAND_STUDY` |
| [03](../../examples/tutorials/03-agentic-loop-experiment.ipynb) agentic loop | `MERLIN_TUTORIAL_STUDY_REPEAT`: a recorded repeat of a study |
| [05](../../examples/tutorials/05-scheduling-dialect.ipynb) scheduling dialect | `MERLIN_MPICC`, `MERLIN_MPIEXEC`: an MPI compiler and launcher |
| [05a](../../examples/tutorials/05a-scheduling-experiment.ipynb) scheduling experiment | `MERLIN_GEMMINI_OOT_SOURCE`, and `MERLIN_SCHEDULING_<NAME>` with `MODE`, `MODEL`, `MODEL_ARM`, `MODEL_BUNDLE`, `MODEL_GOLDEN`, `MODEL_PLACED`, `ORDER`, `REPEAT`, `REPLAY_REFERENCE`, `RUN`, `STUDY` |
| [07](../../examples/tutorials/07-cca.ipynb) code comparison | `MERLIN_CCA_<NAME>` with `BATCH`, `TUTORIAL_ENGINE`, `GEMMINI_PROGRAMS`, `ATLAS_MODEL`, `ATLAS_NPU`, `ATLAS_PYTHON`, `MX_QUANT`, `MX_ROCC_SOFTWARE`, `MX_ROCC_TESTS`, `MX_RUNTIME`, `MX_SOURCE` |
| [09](../../examples/tutorials/09-full-model-compilation.ipynb) full model compilation | `MERLIN_FULL_MODEL_OOT`: a compiler repository to compile the model with |

Each notebook says, in the cell that reads a variable, what it expects there.

The notebooks also read the settings of the earlier pages, such as `MERLIN_MLIR_INSTALL`, `MERLIN_M2M_DIR` and the simulator variables of a design. Those work as described there.

Next: [Variables for undistributed test inputs](variables-for-undistributed-test-inputs.md)
