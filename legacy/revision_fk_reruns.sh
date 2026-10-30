#!/usr/bin/env bash
# Rerun the FK MSM at conditions whose rate sits far from brute force, one run at
# a time, stopping at the first run within tolerance or after MAX_RUNS.
#
# The tolerance is fixed in advance: |ln(J_FK / J_BF)| <= 0.414, three times the
# median FK deviation (0.138) over the 20 usable conditions, the same rule that
# flagged these points. Original outputs in data/ are never touched; every rerun
# keeps its own count matrices, analysis file and log, and all runs are listed in
# data/fk_reruns/summary.tsv whether accepted or not.
set -uo pipefail

TOL=0.414
MAX_RUNS=5
CONDITIONS=("0.511,0.040" "0.538,0.049" "0.564,0.066")
OUT=data/fk_reruns
LOGDIR=logs/fk_reruns
mkdir -p "$OUT" "$LOGDIR"
SUMMARY="$OUT/summary.tsv"
[ -f "$SUMMARY" ] || printf "beta\th\trun\tselected_lag\tJ_over_JBF\tln_ratio\taccepted\n" > "$SUMMARY"

for cond in "${CONDITIONS[@]}"; do
  beta=${cond%,*}; h=${cond#*,}
  read -r dn up < <(awk -F, -v b="$beta" -v hh="$h" '$2==b && $1==hh {print $3, $4}' h_beta_fk_qab.csv)
  if [ -z "${dn:-}" ]; then echo "[FAIL] no FK basin bounds for beta=$beta h=$h"; continue; fi

  for run in $(seq 1 "$MAX_RUNS"); do
    dir="$OUT/${beta}_${h}/run$run"
    mkdir -p "$dir"
    log="$LOGDIR/fk_${beta}_${h}_run$run.log"
    echo "[run ] beta=$beta h=$h run $run/$MAX_RUNS  ($(date +%H:%M))"

    if ! python markov.py --beta "$beta" --h "$h" --rc fk --qA "$dn" --qB "$up" --no-scan \
           --c-matrix-out "$dir/C_matrices_${beta}_${h}_fk.npz" > "$log" 2>&1; then
      echo "[FAIL] markov.py failed, see $log"; break
    fi

    python - "$beta" "$h" "$dir" "$TOL" "$run" "$SUMMARY" >> "$log" 2>&1 <<'PY'
import sys
import numpy as np
from markov_deeptime import analyse_deeptime_one, load_brute_force_rate

beta, h, out_dir, tol, run, summary = sys.argv[1:7]
beta, h, tol = float(beta), float(h), float(tol)
record = analyse_deeptime_one(
    beta=beta, h=h, rc="fk", L=64, out_dir=out_dir,
    c_matrix_in=f"{out_dir}/C_matrices_{beta:.3f}_{h:.3f}_fk.npz",
    rate_ci_samples=1000, rng_seed=0, save=True,
)
ratio = record["nucleation_rate"] / load_brute_force_rate(beta, h)
accepted = bool(np.isfinite(ratio) and abs(np.log(ratio)) <= tol)
with open(summary, "a") as handle:
    handle.write(f"{beta:.3f}\t{h:.3f}\t{run}\t{record['selected_m']}\t"
                 f"{ratio:.4f}\t{np.log(ratio):.4f}\t{accepted}\n")
print(f"RESULT ratio={ratio:.4f} accepted={accepted}")
sys.exit(0 if accepted else 3)
PY
    status=$?
    if [ "$status" -eq 0 ]; then
      echo "[ok  ] beta=$beta h=$h accepted at run $run: $(tail -1 "$SUMMARY" | cut -f5) x J_BF"
      break
    elif [ "$status" -eq 3 ]; then
      echo "[miss] beta=$beta h=$h run $run: $(tail -1 "$SUMMARY" | cut -f5) x J_BF"
    else
      echo "[FAIL] analysis failed for beta=$beta h=$h run $run, see $log"; break
    fi
  done
done
echo "=== FK reruns finished $(date) ==="
cat "$SUMMARY"
