Read HANDOVER.md first (and docs/MASTER_SPEC.md if it exists). I'm a beginner,
so follow its working rules: one step at a time, explain what you're doing and
why in plain terms, and wait for my confirmation before moving on.

Rules for this session:
- This is a read-only orientation step. Do not edit any files yet.
- Do not run src/models/run_baselines.py.
- Do not touch data/raw or data/clean.
- Before any future edit, tell me which files you will change, why, and what
  behaviour will change. After the edit, show me the diff.

Task: read src/features/build_features.py, src/datasets/split.py and
src/models/run_baselines.py. Then tell me:
1. How target_ret_4 and the sigma are currently computed (quote the lines).
2. Whether split.py purges by timestamp or by row count, and what split dates
   it uses.
3. Where each rolling feature (rv_16, rv_32, rv_96, atr_rel, etc.) uses
   row-based windows.
4. Your proposed exact edits for approved changes A to D in HANDOVER.md, but
   do NOT apply them yet.

Stop after that and wait for me.
