# Connected TorchAO-chain MLP sparse prefix

This package is a **two-phase diagnostic prefix** of the committed 66-phase
expert layer-0 MLP tile. It does not produce the final down-projection output
or establish full-layer coverage. `manifest.json` binds the exact source
fixture, compiled ABI, program SHA256s, physical VMEM write regions, model
DBG1/INSTRET values, and expected output files. All files are little-endian
raw bytes. Both programs are Merlin/Atlas-MLIR generated with the no-DRAM
flag; neither issues DMA.

Start from **zero-initialized 1 MiB VMEM**. Before phase 0, write every one of
its eight declared regions, including the explicit `0xA5` sentinels. The
existing one-program FireSim host's unconditional `0xCD` output prefill would
change this package's prelaunch state and must be replaced by the manifest's
sentinel bytes. Phase 0 runs the on-device BF16→FP8 activation prepack:
expected 23,552-byte FP8 cache SHA256
`b0411fd28816bac81dd078e27ac59faddc229f0a1b856a026a397c9affd294b1`,
model DBG1 5,576 cycles, INSTRET 511. Preserve VMEM, then load phase 1's
program without additional VMEM writes. Phase 1 computes gate/up/SiLU×up
hidden tile 0: expected 2,048-byte product SHA256
`d4ffffb12746530cda17d9fd8b404634f6e57d0347cb38afc7fd22a42b075095`,
model DBG1 3,694 cycles, INSTRET 417. The complete prefix is 9,270 DBG1
cycles excluding host uploads.

The included `sparse_zero_model_receipt.json` records independent ordered-FMA
comparison and two randomized seeds, each with exact full-VMEM checks after
both phases and throughout the remaining 64-phase tile. The two seeds have
identical outputs and cycle counts; the final full-tile BF16 SHA256 remains
`9f1054517ff6874203ee6d34bb42fcf6984b9d32e77aa755457bb2653ce53fc1`.
The prefix's full-VMEM pre/post hashes are offline provenance. A FireSim host
may claim them only if it reads and hashes all 1 MiB. Otherwise it should
claim only the declared output-region checks. FireSim with DDR3 enabled still
uses this VMEM-only path; DDR3 is not accessed by these programs.
