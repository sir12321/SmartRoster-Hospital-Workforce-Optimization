"""Where every solver lives.

The tests and the benchmark scripts all import their solver lists from here, so
moving a solver between final/ and failed_attempts/ is a one-line change.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FINAL_FEASIBILITY = ROOT / "final" / "constraint_propagation_luby.py"
FINAL_OPTIMISATION = ROOT / "final" / "annealing_objective.py"


def _scripts(folder):
    # files starting with "_" are shared helpers, not solvers
    return sorted(p for p in folder.glob("*.py") if not p.name.startswith("_"))


FEASIBILITY_SOLVERS = [FINAL_FEASIBILITY] + _scripts(ROOT / "failed_attempts" / "feasibility")
OPTIMISATION_SOLVERS = [FINAL_OPTIMISATION] + _scripts(ROOT / "failed_attempts" / "optimisation")
