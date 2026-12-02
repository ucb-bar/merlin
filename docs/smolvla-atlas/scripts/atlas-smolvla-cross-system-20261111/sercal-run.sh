#!/bin/bash
# Serial-link (tapeout config) DMA fit for npu_model: fixed backend LATENCY,CYCLES_PER_BEAT.
# Targets: FireSim tapeout config p8 (16-row+inline) 6,938,672 and p11 (+streaming) 6,824,976 kernel cycles.
source /scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111/.tmp/env.sh
export TMPDIR=/scratch/agustin/merlin/tasks/atlas-smolvla-cross-system-20261111/.tmp
U=/scratch/agustin/merlin/tasks/atlas-unit-utilization-20261111/.tmp; D=$U/dbuf; B=$U/blk; O=$TMPDIR/sercal
cd $D
for CAL in "$@"; do
  VIS="--a-npy $B/vision-a.npy --w-npy $B/vision-w.npy --ea -5 --ew -10 --expect-sha e64b0662f3badcb36372e75f76b13e64a9e9a1d824e77cf54806e79aa35a10a2 --seed 317 --dma-fixed $CAL --max-cycles 200000000"
  t=${CAL/,/_}
  $PY $U/run_qloop_overlap.py cal/p8.bin vis16-legacy-layout.json 1024 768 768 $VIS --receipt $O/p8-$t.json > $O/p8-$t.log 2>&1 &
  $PY $U/run_qloop_overlap.py vis16-stream-m.bin vis16-stream-layout.json 1024 768 768 $VIS --receipt $O/p11-$t.json > $O/p11-$t.log 2>&1 &
done
wait; echo ALLDONE
