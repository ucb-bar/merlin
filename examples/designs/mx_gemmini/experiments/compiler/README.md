# MX-Gemmini compiler experiment pilot

The pilot generates an xDSL OOT compiler from the MX ISA and authored mappings.
The candidate's lowering is compiled and linked into a fresh RV64 ELF for each
case. Timed Spike uses a pinned YAML selected by the case. The grader requires
exact PyTorch outputs and checks that the simulator observed accelerator work.
It compares against a checked implementation on the identical panel and engine
build. Final qualification uses separate captures.

| File | Purpose |
| --- | --- |
| [study-pilot.json](study-pilot.json) | Engine pins, captures and one EL2 pilot |
| [run-pilot.json](run-pilot.json) | Authoring, functional gate, parallel optimization arms and final gate |
| [task.md](task.md) | Compiler task visible to the author |

Build `software/libgemmini` as pinned by the selected
[Gemmini master revision](https://github.com/ucb-bar/gemmini/tree/27e74cd9b676e24a904fd876fd841a81a9c9f429/software).
The MX backend command `python -m mx_gemmini_support.master_profiles inventory`
reads the released YAML presets and Chipyard wrappers, calls the matching
`gemmini-rocc-tests` generator, and emits named simulator options when Spike and
libgemmini are provided. Each option pins the Spike binary, extension and YAML.
The historical simulator declarations continue to describe their original
builds.

The author can inspect the untuned dispatch catalog and the CIRCT facts for the
existing DIM16 elaboration. The pilot uses those facts as compiler context.
Qualification of the master YAMLs requires matching elaborated RTL for each
profile, including the two-device wrapper.

Use `merlin oot prepare-rv64-panel` to pair checked interfaces and PyTorch
captures with generated engine names. Set the named paths with
`merlin agent prepare study-pilot.json --input NAME=PATH --out DIR`. Review the
preflight and use `merlin agent study study-pilot.json --prepared-inputs DIR/prep.json --plan`
before starting it.

The pilot covers two DIM16 presets. For the full study, bind each Scala wrapper
to an elaborated RTL configuration and corresponding simulator parameters.
Generate PyTorch witnesses for each legal format, PE mode, requantization path
and memory boundary. Qualify the disabled-feature and dual-device paths, then
benchmark connected layers and model phases. The generated inventory records
the coverage obligations and upstream test names separately.
