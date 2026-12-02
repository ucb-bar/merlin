import sys
from pathlib import Path

from atlas_mlir_native.binding import AtlasNativeBinding

from merlin.semantic_compiler.snapshot import build_native_snapshot, packaged_egg_bridge_path

dest = Path(sys.argv[1])
rev = sys.argv[2]
snap = build_native_snapshot(
    AtlasNativeBinding.profile(),
    destination=dest,
    crate=packaged_egg_bridge_path(),
    cargo_target_dir=dest.parent / "cargo-native-fold",
    source_revision=rev,
    build_timeout_s=1800,
)
print("built", snap.root)
