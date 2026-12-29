# ML Challenge

Python machine-learning challenge pipeline: candidate-pair generation, feature engineering, caching and inference/submission validation.

## Structure
- `build_candidate_pairs.py`, `step4_duckdb_pairs.py` — candidate pair generation (DuckDB)
- `ml_challenge_step*.py` — step-by-step pipeline: preprocessing, features, model passes
- `ml_challenge_cache.py` — caching layer
- `resource/student_resource/` — challenge documentation and submission validator

## Run
```bash
python "ml challenge.py"
```
