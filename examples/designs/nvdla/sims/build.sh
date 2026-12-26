#!/usr/bin/env bash
# Build NVDLA's C model for nv_small from a hardware checkout, and with "rtl" its RTL simulator too.
#
#   build.sh HW_CHECKOUT PREFIX [rtl]
#
# HW_CHECKOUT is a clean clone of https://github.com/nvdla/hw at the commit in functional.json.
# Generated files go to HW_CHECKOUT/outdir and HW_CHECKOUT/tree.make, which the clone ignores.
# PREFIX receives the dependencies and bin/nvdla-cmod. With "rtl" it also gets bin/nvdla-rtl, which plays the same trace.bin.
# Needs g++, cmake, java, perl with XML::Simple and XML::Parser, and python3. The RTL needs Verilator 5 ($VERILATOR).
#
# Four things differ from NVIDIA's own flow:
# - XML::Parser reads the merged register file. The default parser drops a field of it.
# - The C model does not write a log (quiet_log.h), which makes it about 100 times as fast.
# - The RTL uses the RAMs of rams/fpga/model. Those of the file list depend on the order of events without delay, which Verilator
#   does not keep, and with them NVIDIA's own traces with several kernels fail. The list also lacks the generated FIFOs.
# - NVIDIA's trace player waits for a register value until it comes, and not for ten reads, and does not print every access.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
hw=$(cd "$1" && pwd)
mkdir -p "$2"
prefix=$(cd "$2" && pwd)
project=nv_small
jobs=${JOBS:-16}
systemc_commit=5fc1469339775b54b1fcc2020ac744a58be5b50e
mkdir -p "$prefix"/{bin,logs,perl5,src}

log() { echo "== $1"; exec 3>"$prefix/logs/$2.log"; }

log "Perl modules" perl
fetch_perl() {
    local archive=$prefix/src/${1##*/}
    [ -f "$archive" ] || curl -sfL "https://cpan.metacpan.org/authors/id/$1" -o "$archive"
    echo "$2  $archive" | sha256sum -c - >&3
    mkdir -p "$archive.d"
    tar xzf "$archive" -C "$archive.d" --strip-components=1
    cp -r "$archive.d/lib/." "$prefix/perl5/"
}
fetch_perl I/IN/INGY/YAML-1.31.tar.gz a0ce30381657dce8e694df9a09e95d818d13beb03698fd2cf79d0c8d564a9b8e
fetch_perl D/DA/DAGOLDEN/Capture-Tiny-0.50.tar.gz ca6e8d7ce7471c2be54e1009f64c367d7ee233a2894cacf52ebe6f53b04e81e5
fetch_perl N/NE/NEILB/IO-Tee-0.66.tar.gz 2d9ce7206516f9c30863a367aa1c2b9b35702e369b0abaa15f99fb2cc08552e0
export PERL5LIB=$prefix/perl5
export XML_SIMPLE_PREFERRED_PARSER=XML::Parser

log "SystemC 2.3.4" systemc
if [ ! -f "$prefix/systemc/lib-linux64/libsystemc.so" ]; then
    [ -d "$prefix/src/systemc" ] || git clone -q --depth 1 -b 2.3.4 https://github.com/accellera-official/systemc.git "$prefix/src/systemc" 2>&3
    [ "$(git -C "$prefix/src/systemc" rev-parse HEAD)" = $systemc_commit ]
    cmake -S "$prefix/src/systemc" -B "$prefix/src/systemc-build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=14 \
        -DCMAKE_INSTALL_PREFIX="$prefix/systemc" -DCMAKE_INSTALL_LIBDIR=lib-linux64 >&3 2>&1
    make -C "$prefix/src/systemc-build" -j"$jobs" install >&3 2>&1
fi

log "$project registers and Verilog" vmod
cat > "$hw/tree.make" <<MAKE
PROJECTS := $project
USE_DESIGNWARE := 0
CPP := $(command -v cpp)
GCC := $(command -v gcc)
CXX := $(command -v g++)
PERL := $(command -v perl)
JAVA := $(command -v java)
PYTHON := $(command -v python3)
SYSTEMC := $prefix/systemc
MAKE
(cd "$hw" && perl tools/bin/tmake -build vmod) >&3 2>&1
out=$hw/outdir/$project

log "C model" cmod
release=$prefix/cmod/release
model=(make -C "$hw/cmod" PROJECT=$project CXXFLAGS="-O2 -std=c++14 -include $here/quiet_log.h" SYSTEMC_LIBRARIES=libsystemc.so
       BUILD_DIR="$prefix/cmod" PREFIX="$release")
"${model[@]}" -j"$jobs" "$prefix/cmod/libnvdla_cmod.so" >&3 2>&1
"${model[@]}" install >&3 2>&1
g++ -std=c++14 -O2 -DSC_INCLUDE_DYNAMIC_PROCESSES -I"$release/include" -I"$prefix/systemc/include" \
    "$here/cmod_player.cpp" -o "$prefix/bin/nvdla-cmod" -L"$release/lib" -lnvdla_cmod \
    -L"$prefix/systemc/lib-linux64" -lsystemc -Wl,-rpath,"$release/lib" -Wl,-rpath,"$prefix/systemc/lib-linux64" >&3 2>&1

echo "built $prefix/bin/nvdla-cmod"
[ "${3:-}" = rtl ] || exit 0

log "RTL simulator" rtl
verilator=$(command -v "${VERILATOR:-verilator}")
{
    sed -e '/rams\/model\//d' -e 's#rams/synth$#rams/fpga/model#' "$hw/verif/verilator/verilator_$project.f"
    printf -- '-v %s\n' "$out"/vmod/fifos/*.v
} > "$prefix/src/verilator.f"
rm -rf "$out/verilator"
mkdir -p "$out/verilator"
sed -e 's/op.tries = 10;/op.tries = 1 << 30;/' -e 's/quiet = 0;/quiet = 1;/' "$hw/verif/verilator/nvdla.cpp" > "$out/verilator/nvdla.cpp"
(cd "$hw/verif/verilator" && "$verilator" --cc --exe --no-timing -Wno-fatal -Wno-lint -Wno-style -O3 --output-split 20000 \
    -f "$prefix/src/verilator.f" --Mdir "$out/verilator" nvdla.cpp) >&3 2>&1
make -C "$out/verilator" -f VNV_nvdla.mk VNV_nvdla OPT_FAST=-O2 OPT_SLOW=-O0 -j"$jobs" >&3 2>&1
cp "$out/verilator/VNV_nvdla" "$prefix/bin/nvdla-rtl"
echo "built $prefix/bin/nvdla-rtl"
