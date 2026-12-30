#!/bin/bash
set -eu
cd "$1"
rtl="$2/hw/rtl"
{
 echo '`include "VX_platform.vh"'
 echo '`define VX_CFG_NUM_THREADS 4'
 echo '`define VX_CFG_NUM_WARPS 4'
 echo '`define VX_CFG_XLEN 32'
 sed -n '361,370p' "$rtl/VX_define.vh"
} >VX_define.vh
{
 echo '`include "VX_define.vh"'
 echo 'package VX_gpu_pkg; localparam NT_BITS=2;'
 sed -n '169,170p;214,220p;1392,1402p' "$rtl/VX_gpu_pkg.sv"
 echo 'endpackage'
} >pkg.sv
{ head -n12 "$rtl/core/VX_wctl_unit.sv"; sed -n '65,98p;117,118p;121,148p' "$rtl/core/VX_wctl_unit.sv"; } >slice.svh
verilator -I. -I"$rtl" --output-split 0 --assert -DSIMULATION --top-module tb --timing --cc --main --exe -Wno-fatal pkg.sv "$rtl"/libs/{VX_pipe_register,VX_dp_ram,VX_popcount,VX_find_first}.sv "$rtl"/core/{VX_split_join,VX_ipdom_stack}.sv tb.sv
make -j3 VM_PARALLEL_BUILDS=0 PYTHON3=python3 PYTHON=python3 -C obj_dir -f Vtb.mk CXX=g++ LINK=g++ AR=ar CXXFLAGS='-std=c++20 -fcoroutines -O0' OPT_FAST=-O0 OPT_SLOW=-O0
obj_dir/Vtb >trace.txt
