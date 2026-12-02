#!/bin/sh
set -eu
package=/home/coppa/atlas-jtag/head0-connected-20261111-a4
log="$package/head0-prefix-02-physical.log"
test ! -e "$log"
if pgrep -x openocd >/dev/null; then
  echo "another OpenOCD process is active" >&2
  exit 1
fi
exec /usr/bin/openocd \
  -f /home/coppa/atlas-jtag/sophialake-soc-jtag.cfg \
  -f "$package/run-02.openocd.tcl" > "$log" 2>&1
