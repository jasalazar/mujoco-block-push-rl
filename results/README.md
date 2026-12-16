# Results

Raw output of the evaluation scripts, one file per experiment. Each file names the code version it came from.

| File | Experiment | Reward | Script |
| --- | --- | --- | --- |
| `01_fixed_start.txt` | Same start every episode | Distance, off-table −10 | `evaluate.py` |
| `02_random_start.txt` | Random block and target | Distance, off-table −10 | `evaluate.py` |
| `03_friction_pen10.txt` | Fixed vs random friction, 3 seeds | Distance, off-table −10 | `evaluate_friction.py`, `diagnose.py` |
| `04_friction_pen500.txt` | Same, bigger penalty | Distance, off-table −500 | `evaluate_friction.py`, `diagnose.py` |
| `05_friction_pen150.txt` | Same, medium penalty | Distance, off-table −150 | `evaluate_friction.py`, `diagnose.py` |
| `06_friction_progress.txt` | Same, progress reward | Progress, off-table −10 | `evaluate_friction.py`, `diagnose.py` |

Experiments 01–06 were run before results were committed with their code. Their code versions were not saved separately; the reward settings are listed in each file. From experiment 07 on, each results file is committed together with the code that produced it.
