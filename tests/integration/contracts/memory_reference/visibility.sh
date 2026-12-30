#!/usr/bin/env bash
# Run from the disposable test directory. The input tree contains only pinned files.
set -euo pipefail
ulimit -c 0
python src/ci/gen_config.py -c src/VX_config.toml -f verilog --xlen 32 \
    --cflags='-DVX_CFG_XLEN_32 -DVX_CFG_NUM_CORES=2 -DVX_CFG_SOCKET_SIZE=1' -r -o VX_config.vh
python src/ci/gen_config.py -c src/VX_types.toml -f verilog -r \
    --cflags='-DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32' -o VX_types.vh
rtl=src/hw/rtl
# Some Verilator releases cannot take a typedef from an interface instance.
# Preserve both shape assertions by taking $bits of their respective members.
sed '24,27d;s/in_req_data_t/bus_in_if.req_data/g;s/out_req_data_t/bus_out_if.req_data/g;
     s/in_rsp_data_t/bus_in_if.rsp_data/g;s/out_rsp_data_t/bus_out_if.rsp_data/g' \
    "$rtl/mem/VX_lsu_mem_connect.sv" > VX_lsu_mem_connect.sv
verilator -MAKEFLAGS CFG_CXXFLAGS_PCH_I=-include -DVX_CFG_XLEN=32 -DVX_CFG_XLEN_32 \
    -I. -I"$rtl" -I"$rtl"/{core,libs,mem,interfaces,cache} -Wno-fatal --top-module dual \
    "$rtl/VX_gpu_pkg.sv" visibility.sv --cc --build --exe --assert -j 3 visibility.cpp
obj_dir/Vdual "$@" > results.txt
