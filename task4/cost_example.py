"""Task 4 usage example: turn one Task-3-compiled model into a results.csv cost row.

Run from the repo root with the venv active:

    source .venv/bin/activate
    PYTHONPATH=. python task4/cost_example.py

PYTHONPATH=. puts the repo root on the import path so `task3` is found
(a plain `python task4/cost_example.py` only adds task4/ to the path).
"""
import json

from task3.src.cost import model_cost_row

row = model_cost_row(
    "task1/models/model_b16_d8_drop-ttl-sport.json",
    run_id="r_d8_full",
    accuracy=0.9840,
    macro_f1=0.9840,
)
print(json.dumps(row, indent=2))
