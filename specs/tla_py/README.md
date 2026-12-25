# tla-py models

Python models checked with `tla-py` (https://theexperiencecompany.github.io/tla-py/).

```bash
PYTHONPATH=. .venv/bin/tla-py specs/tla_py/fsm_model.py --max-states 20000
PYTHONPATH=. .venv/bin/tla-py specs/tla_py/rl_mask_model.py --max-states 3000
PYTHONPATH=. .venv/bin/tla-py specs/tla_py/fixed_time_model.py --max-states 5000 --engine python
PYTHONPATH=. .venv/bin/tla-py specs/tla_py/fixed_time_native_model.py --max-states 5000 --engine python
```

- `fsm_model.py` — `tinytsc.fsm.SignalFSM` min-green, clearance, pending, bounds and
  switch-headway rules (TLC cannot translate the class object; runs on the Python engine).
- `rl_mask_model.py` — `train_awr.choose_rl_ids` deployment masks (all / subset / single).
- `fixed_time_model.py` — fixed-time background neighbour under the Fast protocol;
  **violates** the 30s-green contract (switches after 10s of green).
- `fixed_time_native_model.py` — same model under the Native 30s protocol (passes).
