"""The (beta, h) conditions studied and their per-condition settings.

Conventions
-----------
- A condition is identified by its tag, f"{beta:.3f}_{h:.3f}", which is also
  how every file belonging to it is named.
- The stable-basin bounds q_B for the cluster-size CVs live in
  config/conditions.csv. The parent-basin bound q_A is not tabulated: it is
  measured from the basin reference run (see committor.msm.parent_basin_bound).
"""

import csv
from dataclasses import dataclass
from pathlib import Path

CONDITIONS_CSV = Path(__file__).resolve().parents[2] / "config" / "conditions.csv"


@dataclass(frozen=True)
class Condition:
    beta: float
    h: float
    lgcs_qB: float
    fk_qB: float

    @property
    def tag(self):
        return tag(self.beta, self.h)


def tag(beta, h):
    """Return the file tag of a condition, e.g. '0.550_0.070'."""
    return f"{beta:.3f}_{h:.3f}"


def load_conditions(path=CONDITIONS_CSV):
    """Return every condition in the table, ordered by beta then h.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    list of Condition
    """
    with open(path) as f:
        rows = [
            Condition(float(r["beta"]), float(r["h"]), float(r["lgcs_qB"]), float(r["fk_qB"]))
            for r in csv.DictReader(f)
        ]
    return sorted(rows, key=lambda c: (c.beta, c.h))


def get_condition(beta, h, path=CONDITIONS_CSV):
    """Return the condition matching (beta, h) to three decimal places."""
    for c in load_conditions(path):
        if c.tag == tag(beta, h):
            return c
    raise KeyError(f"No condition {tag(beta, h)} in {path}")
