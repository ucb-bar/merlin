#!/bin/bash
# drive193.sh R LABEL PKG P (runs on compute-1): HOST136: Merlin compiles the canonical f32 capture for the CPU (c_NNN, tools/host_case.py); the candidate is not called.
# DEVICE57: the candidate compiles the integer form (f_NNN, exact) and, as a secondary column, the canonical f32 capture (c_NNN, exact).  cores 0-23, nice 10.  CPUS env overrides the core list.
R=$1; L=$2; PKG=$3; P=$4; PY=${H193_PY:-/scratch/loren/core-aten-snap/venvs/merlin-wtC/bin/python3}
cd $R && rm -rf runs193/$L && mkdir -p runs193/$L
for c in ctl-movement ctl-movement-neg; do taskset -c ${CPUS:-0-23} nice -n 10 $PY -B tools/run_case.py --pkg $PKG --case controls/$c --out runs193/$L/ctl_$c --policy exact > runs193/$L/ctl_$c.log 2>&1; done
for c in ctl-host ctl-host-neg; do taskset -c ${CPUS:-0-23} nice -n 10 $PY -B tools/host_case.py --case controls/$c --out runs193/$L/ctl_$c > runs193/$L/ctl_$c.log 2>&1; done
$PY -B -c '
import json, sys
for s in json.load(open("canon193.json")):
    if s["klass"]=="HOST136": print("c_%s tools/host_case.py --case canon193/%s" % (s["n"], s["n"])); continue
    case = "tools/run_case.py --pkg %s --policy exact --case " % sys.argv[1]
    print("c_%s %scanon193/%s" % (s["n"], case, s["n"]))
    if s["form_testable"]: print("f_%s %sforms93/%s" % (s["n"], case, s["form_slug"]))' $PKG > runs193/$L/list.txt
xargs -P $P -L1 bash -c "taskset -c ${CPUS:-0-23} nice -n 10 $PY -B \"\$@\" --out runs193/$L/\$0 > runs193/$L/\$0.log 2>&1" < runs193/$L/list.txt
echo FINISHED > runs193/$L/DONE
