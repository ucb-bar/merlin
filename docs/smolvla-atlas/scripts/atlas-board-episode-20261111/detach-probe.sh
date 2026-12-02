#!/bin/sh
set -eu
nohup setsid sh -c 'sleep 1; printf DETACH_OK > /home/coppa/atlas-jtag/head0-connected-20261111-a4/detach-probe.done' \
  > /home/coppa/atlas-jtag/head0-connected-20261111-a4/detach-probe.log 2>&1 < /dev/null &
printf 'DETACHED_PID=%s\n' "$!"
