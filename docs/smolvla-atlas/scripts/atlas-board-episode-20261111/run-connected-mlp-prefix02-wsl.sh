#!/bin/sh
set -eu
package=/home/coppa/atlas-jtag/connected-mlp-m0n0-20261111-a2
log="$package/prefix02.physical.openocd.log"
test ! -e "$log"
test "$(cat /sys/bus/usb/devices/1-1/idVendor)" = 0403
test "$(cat /sys/bus/usb/devices/1-1/idProduct)" = 6010
test -c /dev/bus/usb/001/002
if pgrep -x openocd >/dev/null; then echo OPENOCD_ALREADY_RUNNING; exit 1; fi
set +e
timeout -k 5s 300s /usr/bin/openocd -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg -f "$package/run-prefix-02.openocd.tcl" > "$log" 2>&1
rc=$?
set -e
printf 'OPENOCD_EXIT=%s\n' "$rc"
tail -n 26 "$log"
exit "$rc"
