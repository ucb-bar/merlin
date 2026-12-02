#!/bin/bash
# usage: run-next.sh <prev_job> <variant>  : wait for prev, process its receipt elsewhere, submit next
set -e
cd /scratch/agustin/chipyard/tasks/atlas-firesim-u250
while firesim-queue status 2>/dev/null | grep -q " $1 "; do sleep 10; done
v=$2
python3 chipyard/scripts/atlas-firesim-submit-vision-qproj-dma25-u250.py --package-manifest .tmp/u250-queue-dma25/package-manifest.json --elf .tmp/vision-qproj-hosts/$v/vision-qproj-$v-host.riscv --elf-receipt .tmp/vision-qproj-hosts/$v/host-elf.json --priority 5 --submit 2>&1 | grep -o 'job [0-9]*\|id=[0-9]*' | head -2
firesim-queue status | grep "$v" | awk '{print $1}'
