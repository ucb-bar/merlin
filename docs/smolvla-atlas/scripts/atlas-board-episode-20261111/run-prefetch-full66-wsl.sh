#!/bin/sh
set -eu
package=/home/coppa/atlas-jtag/connected-mlp-prefetch-20261112-a2
log="$package/full66.physical.openocd.log"
done_file="$package/full66.done"
test ! -e "$log"
test ! -e "$done_file"
test "$(cat /sys/bus/usb/devices/1-1/idVendor)" = 0403
test "$(cat /sys/bus/usb/devices/1-1/idProduct)" = 6010
test -c /dev/bus/usb/001/002
if pgrep -x openocd >/dev/null; then echo OPENOCD_ALREADY_RUNNING; exit 1; fi
nohup setsid sh -c "timeout -k 5s 3600s /usr/bin/openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -f '$package/run-full-66.openocd.tcl' > '$log' 2>&1; printf 'OPENOCD_EXIT=%s\n' \$? > '$done_file'" > /dev/null 2>&1 < /dev/null &
printf 'LAUNCHED_PID=%s\n' "$!"
