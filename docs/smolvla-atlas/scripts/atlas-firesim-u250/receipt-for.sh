#!/bin/bash
# usage: receipt-for.sh <job> <variant> <packet-dir-name>
set -e
cd /scratch/agustin/chipyard/tasks/atlas-firesim-u250
J=$1; v=$2; pk=$3; U=/scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111/.tmp
R=$(/bin/ls -d /scratch2/agustin/firesim_queue/jobs/$J/deploy_overlay/results-workload/*/*0)
mkdir -p .tmp/physical-u250/$J && cp -p $R/* .tmp/physical-u250/$J/ && cp /scratch2/agustin/firesim_queue/jobs/$J/runworkload-full.json .tmp/physical-u250/$J/queue-job.json
H=.tmp/vision-qproj-hosts/$v
python3 chipyard/scripts/atlas-firesim-u250-vision-qproj-receipt.py --queue-job-id $J --capture .tmp/physical-u250/$J --packet-manifest $U/$pk/manifest.json --host-elf $H/vision-qproj-$v-host.riscv --host-elf-receipt $H/host-elf.json --host-source-receipt $H/host-source.json --package-manifest .tmp/u250-queue-dma25/package-manifest.json --out chipyard/docs/atlas-firesim-u250-evidence/u250-physical-vision-qproj-dma25/$v-receipt.json | python3 -c "import json,sys;d=json.load(sys.stdin);print({k:d[k] for k in ('variant','kernel_roi_cycles','warm_system_window_cycles','useful_mxu1_mac_utilization_kernel_roi','observed_dma_bytes_per_roi_cycle','npu_model_cycles','dma_match','cmd_match')})"
