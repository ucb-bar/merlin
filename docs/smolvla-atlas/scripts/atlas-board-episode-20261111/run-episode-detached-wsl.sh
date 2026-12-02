#!/bin/sh
# Usage: ssh laptop sh -s -- <package-dir-name> <tcl-file> <log-tag> <timeout-seconds> < this-script
set -eu
package="/home/coppa/atlas-jtag/$1"
tcl="$package/$2"
log="$package/$3.physical.openocd.log"
done_file="$package/$3.done"
limit="$4"
test -f "$tcl"
test ! -e "$log"
test ! -e "$done_file"
test "$(cat /sys/bus/usb/devices/1-1/idVendor)" = 0403
test "$(cat /sys/bus/usb/devices/1-1/idProduct)" = 6010
node=/dev/bus/usb/001/$(printf %03d "$(cat /sys/bus/usb/devices/1-1/devnum)")
test -r "$node" && test -w "$node" || { echo "USB_NODE_NOT_ACCESSIBLE $node $(ls -l "$node")"; exit 3; }
if pgrep -x openocd >/dev/null; then echo OPENOCD_ALREADY_RUNNING; exit 1; fi
nohup setsid sh -c "timeout -k 5s ${limit}s /usr/bin/openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -f '$tcl' > '$log' 2>&1; printf 'OPENOCD_EXIT=%s\n' \$? > '$done_file'" > /dev/null 2>&1 < /dev/null &
printf 'LAUNCHED_PID=%s LOG=%s\n' "$!" "$log"
