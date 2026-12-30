#!/usr/bin/env bash
# Invoke in the build directory, passing a pinned public source location.
set -euo pipefail
root="$(realpath "$1")"
bench="$(dirname "$(realpath "$0")")"
rtl="$root/hw/rtl"
s="$root/sim/simx"
cp "$bench"/{tb.sv,check.cpp,glue.h} .
# SimX integer memory and local synchronous arrival instructions.
{
    sed -n '1,12p;20,50p;63,127p' "$s/instr.h"
    sed -n '102,106p;110,121p;129,145p;404,410p;427,437p;991,1013p' "$s/types.h"
    sed -n '21,79p' "$s/stack_interleave.h"
    sed -n '132,142p' "$s/lsu_unit.h"
} >imports.inc
sed -n '1,12p;549,663p' "$s/lsu_unit.cpp" >lsu.inc
sed -n '1,12p;812,834p' "$s/lsu_unit.cpp" >load.inc
sed -n '1,12p;603,614p' "$s/decode.cpp" >decode.inc
sed -n '1,12p;820,857p' "$s/decode.cpp" >int_mem.inc
sed -n '1,12p;30,45p;81,96p;153,211p' "$s/barrier_unit.cpp" >barrier.inc
# RTL decoder, AGU, stack permutation, address classes, store/load, BAR drain and update.
cat "$bench"/defines.vh > VX_define.vh
sed -n '1,12p;372,381p' "$rtl/VX_define.vh" >>VX_define.vh
sed -n '1,12p;23,31p;106,107p;181,188p;243,249p;543,544p;785,817p;1404,1415p' "$rtl/VX_gpu_pkg.sv" >pkg.svh
sed -n '1,12p;60,70p;234p;353,393p' "$rtl/core/VX_decode.sv" >decode.svh
sed -n '1,12p;713,749p' "$rtl/core/VX_decode.sv" >forms.svh
sed -n '1,12p;62,72p;458,462p;491p;497,503p' "$rtl/core/VX_lsu_block.sv" >lsu.svh
sed -n '1,12p;832,858p;869,883p;893,894p;1252,1282p' "$rtl/core/VX_lsu_block.sv" >payload.svh
sed -n '1,12p;152,183p' "$rtl/core/VX_wctl_unit.sv" >control.svh
sed -n '1,12p;234,253p' "$rtl/core/VX_wctl_unit.sv" >drain.svh
sed -n '1,12p;45,63p;78,80p;87,94p;103,168p' "$rtl/core/VX_bar_unit.sv" >bar.svh
sed -n '1,12p;441,453p' "$rtl/core/VX_bar_unit.sv" >assertions.svh
verilator -I. -I"$rtl" -Wno-fatal --top-module tb --assert -DSIMULATION --cc --exe \
    tb.sv "$rtl/libs/VX_csa_32.sv" "$rtl/core/VX_lsu_agu.sv" check.cpp
make -j2 VM_PARALLEL_BUILDS=0 PYTHON3=python3 PYTHON=python3 -C obj_dir -f Vtb.mk \
    CXX=g++ LINK=g++ AR=ar CXXFLAGS='-std=c++20 -fcoroutines -O0' OPT_FAST=-O0 OPT_SLOW=-O0
