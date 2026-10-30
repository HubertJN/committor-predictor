# legacy

The original scripts of committor-predictor, kept for reference. They are not
maintained and are superseded by the `committor` package and `scripts/`.
They import `utils` and read `data/` relative to the working directory, so run
them from a checkout where those exist.

| original                                | replacement                                   |
|-----------------------------------------|-----------------------------------------------|
| `markov.py`, `markov_deeptime.py`       | `committor.msm`, `committor.analysis`, `scripts/run_msm.py` |
| `brute_nucleation.py`                   | `committor.brute_force`                       |
| `utils/clusters.py`                     | `committor.clusters`                          |
| `utils/architecture.py`                 | `committor.model`, `committor.training` (CNN only; GNN and MLP dropped) |
| `utils/dataset.py`                      | `committor.training_data`, `committor.training` |
| `main.py`, `config.yaml`                | `scripts/train.py`                            |
| `parameter_search.py`                   | `scripts/parameter_search.py`                 |
| `h_beta_dn_up.csv`, `h_beta_fk_qab.csv` | `config/conditions.csv`                       |
| `plot_nucleation_rates.py`              | `scripts/figures/nucleation.py`               |
| `plot_supplemental_rate_differences.py` | `scripts/figures/rate_differences.py`         |
| `plot_its_diagnostics.py`               | `scripts/figures/its_diagnostic.py`           |
| `plot_diff_metric.py`                   | `scripts/figures/diff_fraction.py`, `committor_scatter.py` |
| `generate_plots.py`                     | `scripts/figures/saliency.py`                 |
| `cluster_check.py`                      | `scripts/figures/cluster_check.py`            |
| `parameter_plot.py`                     | `scripts/figures/parameter_search.py`         |

The `revision_*.py` scripts are ported to `scripts/figures/`, `scripts/tables/` and
`scripts/fk_basin_bounds.py`.
