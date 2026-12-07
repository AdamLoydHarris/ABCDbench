# ABCDbench

Do open-weights LLMs learn the ABCD loop schema in context, the way mice do across tasks? And does
their behaviour follow what they say the rule is?

A model plays 20 sessions of the mouse ABCD task in one context: a 3x3 maze, 4 reward locations
visited in a repeating loop, new locations every session. It is told nothing about the structure,
except in the higher hint levels. Two measures lead:

- **Report latency**: the first session whose rule report, given in a forked probe the model never
  sees again, states the loop of four.
- **Say vs do**: whether behaviour follows the latest stated belief, right or wrong; and whether
  first-trial D->A, the mouse work's zero-shot test in its geometry-matched form, beats both control sets.

The plan with every design decision is `docs/PLAN_2026-10-26.md`; the dated record is
`docs/LOG.md`.

## Layout

```
configs/      abcdbench.yaml (protocol, one config for everything), models.yaml
src/abcdbench maze, loops, task (session env), formats, prompts, agents (synthetic), score
tests/        unit tests and the scorer's synthetic-agent acceptance tests
docs/         plan, log
sbatch/       cpu_backfill launchers (courtesy rules in the config)
```

## Tests

The conda env lives on /ceph: `/ceph/behrens/adam_harris/envs/abcdbench`. The CPU-only modules
also run in `maze_ephys` with pytest from a local folder:

```bash
pip install --target .test_deps pytest
PYTHONPATH=src:.test_deps python -m pytest tests/
```
