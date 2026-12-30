# Build the Verilator simulation

The RTL comes from two public repositories. [atlas-npu](https://github.com/ucb-bar/atlas-npu) holds the Atlas tile, a generator used inside Chipyard. [bringup-chipyard](https://github.com/ucb-ee194-tapeout/bringup-chipyard) holds the SoC configurations in `generators/chipyard/src/main/scala/config/AtlasConfigs.scala`. `EE290SimConfig` is the configuration the bare-metal tests of atlas-npu run on.

Build with the conda environment of Chipyard 1.14.0 (Verilator 5.022, firtool 1.75.0). `CHIPYARD` is that Chipyard checkout. Nothing in it changes.

```sh
git clone https://github.com/ucb-ee194-tapeout/bringup-chipyard.git atlas-chipyard && cd atlas-chipyard
git checkout 245f2a9d203be685176cc01e26e28029c5593202
git submodule update --init generators/{testchipip,rocket-chip,boom,rocket-chip-blocks,rocket-chip-inclusive-cache,icenet,constellation,bar-fetchers,shuttle,rerocc,hardfloat,diplomacy,tacit,atlas-npu} \
    tools/{cde,firrtl2,dsptools,rocket-dsp-utils,fixedpoint,DRAMSim2} sims/firesim
git submodule update --init --recursive generators/saturn
git -C generators/atlas-npu checkout eee27e2113e832ea9678500b1f33fb89fc29d569
git -C generators/atlas-npu submodule update --init dependencies/fpex dependencies/sp26-fp-units npu-model
PATH=$CHIPYARD/.conda-env/bin:$CHIPYARD/.conda-env/riscv-tools/bin:$PATH RISCV=$CHIPYARD/.conda-env/riscv-tools \
    make -C sims/verilator CONFIG=EE290SimConfig -j12
```

The fifth command moves atlas-npu to the commit the declaration pins. bringup-chipyard records an older commit of atlas-npu with the same `src/` and `chipyard/` directories. `dependencies/fpex` is [fpEX](https://github.com/Sh-Anand/fpEX), a public repository in its author's account that atlas-npu uses as a submodule.

Then check the build:

```sh
export MERLIN_EXT_ATLAS_CHIPYARD=$PWD
merlin oot sims --target atlas --check
merlin oot sims --repin verilator-atlas --design examples/designs/atlas
```

`--check` compares source commits and binary digests with the declaration. Your binary has another digest than the pinned one, so run `--repin` once and keep the changed file.
