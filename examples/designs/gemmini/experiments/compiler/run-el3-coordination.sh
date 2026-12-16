#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 || $# > 5 )); then
    echo "usage: $0 RECEIPTS OUT FUNCTIONAL_RUN [FIGURE_DATA [LIBRARY_RESULTS]]" >&2
    exit 2
fi

receipt=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
seed=$(realpath "$3")
figure_data=${4:-}
libraries=${5:-}
config=examples/designs/gemmini/experiments/compiler
python=${MERLIN_EXPERIMENT_PYTHON:-python}
export MERLIN_CPUS=20
export MERLIN_CPU_POOL="$out/cpu-pool"
base_deny=${MERLIN_AGENT_DENY:+$MERLIN_AGENT_DENY:}$receipt
variants=(team-continuation forks-continuation team)

commit=$(git --git-dir="$seed/oot.git" rev-parse 'functional^{commit}')
for variant in "${variants[@]}"; do
    extra=()
    if [[ $variant != team ]]; then
        extra=(--continue-from "$seed" "$commit")
    fi
    "$python" -m merlin.agent study "$config/study-el3-$variant.json" \
        --prepared-inputs "$receipt/$variant/prep.json" --out "$out/$variant" --only EL3-cca --plan "${extra[@]}"
done
"$python" - "$out/launch.json" "$commit" "$receipt" <<'PY'
import json
import os
import subprocess
import sys
from pathlib import Path

from merlin.common.digest import sha256_file

path, seed, receipts = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
record = {
    "merlin_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "codex_cli": subprocess.check_output(["codex", "--version"], text=True).strip(),
    "cpu_affinity": sorted(os.sched_getaffinity(0)),
    "cpu_budget": int(os.environ["MERLIN_CPUS"]),
    "continuation_seed": seed,
    "model": "gpt-6.1-sol",
    "effort": "high",
    "preflight_sha256": {item.parent.name: sha256_file(item) for item in receipts.glob("*/prep.json")},
}
if len(record["cpu_affinity"]) != record["cpu_budget"]:
    raise SystemExit("Run the sequence under taskset with exactly 20 CPUs")
path.write_text(json.dumps(record, indent=2) + "\n")
PY

study() {
    local variant=$1
    shift
    local deny=$base_deny
    local other
    for other in "${variants[@]}"; do
        if [[ $other != "$variant" ]]; then deny="$deny:$out/$other"; fi
    done
    MERLIN_AGENT_DENY="$deny" "$python" -u -m merlin.agent study "$config/study-el3-$variant.json" \
        --prepared-inputs "$receipt/$variant/prep.json" --out "$out/$variant" --only EL3-cca "$@"
}

for variant in team-continuation forks-continuation; do
    mkdir -p "$out/$variant"
    study "$variant" --continue-from "$seed" "$commit" > "$out/$variant/launch.log" 2>&1
    status=$(jq -r '.status' "$out/$variant/EL3-cca/rep-0/stages.json")
    [[ $status == done ]]
done

report_continuations() {
    "$python" - "$out" <<'PY'
import json
import sys
from pathlib import Path

from merlin.common.digest import write_pretty_json

output = Path(sys.argv[1])
comparison = {}
for variant in ("team-continuation", "forks-continuation"):
    results = json.loads((output / variant / "results.json").read_text())
    (arm,) = results["arms"]
    (run,) = arm["runs"]
    comparison[variant] = {"selected_commit": run["selected_commit"], "stages": run["stages"],
                           **run["coordination"]}
    staged = json.loads((output / variant / "EL3-cca/rep-0/stages.json").read_text())
    if final := staged.get("final"):
        comparison[variant]["held_out"] = {
            key: final[key] for key in ("commit", "passed", "checks", "summary")
        }
        comparison[variant]["held_out"]["metrics"] = final["verdict"]["metrics_by_tier"]
    elif error := staged.get("final_error"):
        comparison[variant]["held_out_error"] = error
write_pretty_json(output / "continuation-comparison.json", comparison)
PY
}
report_continuations

mkdir -p "$out/team"
study team > "$out/team/launch.log" 2>&1
frozen_status=0
study team --evaluate-frozen > "$out/team/frozen.log" 2>&1 || frozen_status=$?
if [[ -n "$figure_data" ]]; then
    mapfile -t coverage < <(find "$out/team/EL3-cca/rep-0/final" -name paper-coverage.json)
    if (( ${#coverage[@]} == 1 )); then
        fixtures=$(jq -r '.environment.MERLIN_PAPER_FIXTURES' "$receipt/team/prep.json")
        figures=(--catalog "$fixtures/cases.json" --figure-data "$figure_data" --coverage "${coverage[0]}"
                 --out "$out/team/paper-figures")
        if [[ -n "$libraries" ]]; then
            figures+=(--libraries "$libraries")
        fi
        "$python" -m merlin.oot paper-figures "${figures[@]}" >> "$out/team/frozen.log" 2>&1 || frozen_status=$?
    fi
fi
for variant in team-continuation forks-continuation; do
    study "$variant" --evaluate-frozen > "$out/$variant/frozen.log" 2>&1 || frozen_status=$?
done
report_continuations
exit "$frozen_status"
