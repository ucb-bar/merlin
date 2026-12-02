#!/bin/bash
# usage: q.sh <prev_job|-> <elf> <elf-receipt> [extra submitter args]; waits for prev, submits on EE290Sim image
set -e
cd /scratch/agustin/chipyard/tasks/atlas-firesim-u250
[ "$1" != "-" ] && while firesim-queue status 2>/dev/null | grep -q " $1 "; do sleep 10; done
elf=$2; rec=$3; shift 3
python3 chipyard/scripts/atlas-firesim-submit-vision-qproj-dma25-u250.py --package-manifest .tmp/u250-queue-ee290sim/package-manifest.json --elf $elf --elf-receipt $rec --priority 5 --submit "$@" >/dev/null 2>&1
firesim-queue status | grep agustin | tail -1 | awk '{print $1}'
