#!/bin/bash
# usage: queue-chain.sh LOG  "pkg|elf|receipt|suffix|timeout" ...   (submits one at a time, waits for each)
cd /scratch/agustin/chipyard/tasks/atlas-firesim-u250 || exit 1
export TMPDIR=$PWD/.tmp
LOG=$1; shift
for spec in "$@"; do
  IFS='|' read -r pkg elf rec suf to <<<"$spec"
  while [ ! -s "$elf" ] || [ ! -s "$rec" ]; do sleep 30; done
  while firesim-queue status 2>&1 | grep -qE "^ *[0-9]+ +agustin .*(RUNNING|QUEUED|PENDING)"; do sleep 60; done
  out=$(python3 chipyard/scripts/atlas-firesim-submit-vision-qproj-dma25-u250.py --package-manifest $pkg --elf $elf --elf-receipt $rec \
        --timeout $to --max-cycles 0 --workload-suffix=$suf --autocounter-read-rate 100000 --priority 5 --submit 2>&1 | tail -1 | cut -c1-200)
  sleep 20
  job=$(firesim-queue status 2>&1 | awk '$2=="agustin"{print $1}' | tail -1)
  echo "$(date +%H:%M) submitted $suf job=$job :: $out" >> $LOG
  sleep 30
done
while firesim-queue status 2>&1 | grep -qE "^ *[0-9]+ +agustin .*(RUNNING|QUEUED|PENDING)"; do sleep 60; done
echo "$(date +%H:%M) chain done" >> $LOG
