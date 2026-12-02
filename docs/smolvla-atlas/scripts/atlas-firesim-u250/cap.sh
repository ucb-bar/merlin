#!/bin/bash
# usage: cap.sh <job> : copy results into .tmp/physical-u250/<job>
cd /scratch/agustin/chipyard/tasks/atlas-firesim-u250
J=$1; R=$(/bin/ls -d /scratch2/agustin/firesim_queue/jobs/$J/deploy_overlay/results-workload/*/*0)
mkdir -p .tmp/physical-u250/$J && cp -p $R/* .tmp/physical-u250/$J/ && cp /scratch2/agustin/firesim_queue/jobs/$J/runworkload-full.json .tmp/physical-u250/$J/queue-job.json && echo .tmp/physical-u250/$J
