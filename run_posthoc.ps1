$ErrorActionPreference = "Stop"
python .\src\validate_released_results.py
python .\src\hri_safety_audit.py --seed 42 --bootstrap 10000
python .\src\identifiability_counterexample.py --seed 42 --repetitions 100
