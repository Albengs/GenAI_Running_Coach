"""Reproduit le tableau de résultats : python eval.py

Lance eval/run_eval.py avec les mêmes options (--levels, --types, --ids, --trials, --fresh, --summary, --model).
Les résultats bruts déjà présents dans eval/results/ sont réutilisés ; --fresh refait toutes les exécutions.
"""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "eval" / "run_eval.py"), run_name="__main__")
