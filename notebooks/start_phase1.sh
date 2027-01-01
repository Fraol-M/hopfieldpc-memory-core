#!/usr/bin/env bash
# Run from the existing server checkout with its CUDA environment active.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"
mkdir -p reports
pidfile=reports/phase1.pid
log=reports/phase1.log
if [[ -s "$pidfile" ]]; then
    pid=$(cat "$pidfile")
    if [[ $pid =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
        echo "A process with the recorded PID $pid is still running. Check $log."
        exit 1
    fi
fi
if [[ -f reports/phase1/complete.json ]]; then
    echo 'Phase 1 is already complete. See reports/phase1/complete.json.'
    exit 0
fi

# Check all six bundles and exercise the CUDA paths before the long job.
args=(notebooks/run_multilayer.py --device cuda --fetch-missing)
python -u "${args[@]}" --check-only
echo 'Checking the KMNIST download and cache...'
python -u - <<'PY'
from benchmarks.datasets import load_dataset
x, y, test, test_y = load_dataset('kmnist', 'data', download=True)
if x.shape != (60000, 1, 28, 28) or test.shape != (10000, 1, 28, 28):
    raise ValueError('Unexpected KMNIST image dimensions')
for labels, count in ((y, 6000), (test_y, 1000)):
    if labels.bincount().tolist() != [count] * 10:
        raise ValueError('Unexpected KMNIST class counts')
print('KMNIST ready.')
PY
printf '\nStarting Phase 1 at %s\n' "$(date -u)" >> "$log"
nohup python -u "${args[@]}" >> "$log" 2>&1 </dev/null &
echo "$!" > "$pidfile"
echo "Started Phase 1 with PID $!. Follow with: tail -f $log"
