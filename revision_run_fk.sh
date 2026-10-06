#!/usr/bin/env bash
# Build FK count matrices for every condition, then run the deeptime analysis
# for the FK coordinate only. Existing cnn/lcs outputs are left untouched.
#
# markov_deeptime.py is a converted notebook whose __main__ blocks re-run the
# whole cnn/lcs grid, so the analysis step imports it instead of executing it.
set -uo pipefail

CSV="${1:-h_beta_fk_qab.csv}"
LOGDIR="${2:-logs/fk}"
mkdir -p "$LOGDIR"

failed=()
while IFS=, read -r h beta dn up up_lcs n_direct slope; do
  [ "$h" = "h" ] && continue
  [ -z "${h:-}" ] && continue

  out="data/C_matrices_${beta}_${h}_fk.npz"
  if [ -f "$out" ]; then
    echo "[skip] $out already exists"
    continue
  fi

  echo "[run ] beta=$beta h=$h  qA=$dn qB=$up"
  if python markov.py --beta "$beta" --h "$h" --rc fk --qA "$dn" --qB "$up" --no-scan \
       > "$LOGDIR/fk_${beta}_${h}.log" 2>&1; then
    echo "[ok  ] beta=$beta h=$h"
  else
    echo "[FAIL] beta=$beta h=$h  (see $LOGDIR/fk_${beta}_${h}.log)"
    failed+=("$beta,$h")
  fi
done < "$CSV"

if [ ${#failed[@]} -gt 0 ]; then
  echo "Failed conditions: ${failed[*]}"
fi

echo "=== deeptime analysis for FK ==="
python - <<'PY'
import numpy as np
from markov_deeptime import run_deeptime_grid, parameter_grid

available = []
for h, beta in parameter_grid:
    try:
        np.load(f"data/C_matrices_{beta:.3f}_{h:.3f}_fk.npz")
        available.append((h, beta))
    except FileNotFoundError:
        print(f"no FK count matrix for beta={beta:.3f}, h={h:.3f}; skipping")

run_deeptime_grid(available, rc_values=("fk",), L=64, out_dir="data",
                  rate_ci_samples=1000, rng_seed=0, save=True)
print(f"analysed {len(available)} conditions")
PY
