#!/bin/bash
# usage: vrec.sh <job> <variant> <packet-dir> <out-subdir>
set -e
cd /scratch/agustin/chipyard/tasks/atlas-firesim-u250
J=$1; v=$2; pk=$3; sub=$4; U=/scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111/.tmp
C=$(.tmp/cap.sh $J); H=.tmp/vision-qproj-hosts/$v
python3 chipyard/scripts/atlas-firesim-u250-vision-qproj-receipt.py --queue-job-id $J --capture $C --packet-manifest $U/$pk/manifest.json --host-elf $H/vision-qproj-$v-host.riscv --host-elf-receipt $H/host-elf.json --host-source-receipt $H/host-source.json --package-manifest .tmp/u250-queue-ee290sim/package-manifest.json --out chipyard/docs/atlas-firesim-u250-evidence/$sub/$v-receipt.json | python3 -c "import json,sys;d=json.load(sys.stdin);print({k:d.get(k) for k in ('variant','kernel_roi_cycles','warm_system_window_cycles','useful_mxu1_mac_utilization_kernel_roi','observed_dma_bytes_per_roi_cycle','npu_model_cycles','physical_over_model_cycles','dma_match','cmd_match')})"
