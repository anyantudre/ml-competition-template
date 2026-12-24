# CLAUDE.md

Guidance for AI agents working in this repository. Part A is for a competition project created from this
template. Part B is for changes to the template itself (`src/mlt/`, tests, `configs/examples`, README) meant
for every competition; any other task in a competition project is part A. The README is the user manual:
this file only adds what it does not state. A competition project may edit this file and delete part B.

## Trial status

This file lives on the trial branch `flexible-core`. `main` is the old stable version: it has neither this
file nor `modality: custom` or `mlt import`. Until the maintainer merges `flexible-core` into `main` (after
2 or 3 real competitions):
- a new competition project starts from `flexible-core`: on GitHub, "Use this template" with "Include all
  branches" ticked, then make `flexible-core` the default branch of the new repository; or
  `git clone -b flexible-core <template url> <project>`, then `git remote set-url origin <your repo url>`;
- changes to the template are made by pull request against `flexible-core`, never `main`.
When the branch is merged, delete this section.

## Commands

Run from the repository root: configs, `module:name` entries and data paths resolve from the current folder.

```bash
uv venv
uv pip install -e ".[tune,serve,dev]"           # CI core extras; ".[all,dev]" adds torch
ruff check src tests                            # lint, as CI runs it
pytest -q -m "not torch and not network"        # fast offline suite
pytest -q tests/test_custom.py                  # one file while iterating
mlt example shorthand                           # offline text-to-text data, no torch
mlt run configs/examples/custom_shorthand.yaml  # folds, CV score, checked submission
```

Shell state may not persist between an agent's commands, so do not rely on an activated `.venv`: prefix each
tool with `uv run --no-sync` (`uv run --no-sync pytest -q ...`), or call `.venv/Scripts/python -m pytest`
on Windows and `.venv/bin/python -m pytest` elsewhere.

## How to work (both parts)

Adapted from the principles of [andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills).

- Before a change, say what you assume and which check will prove it. Ask when the request has several
  readings.
- Make the smallest change that passes the check. Do not touch code or style the task did not need, and
  remove only what your own change made unused.
- A model change is judged by the CV score before and after on the same folds file; a bug fix by a test that
  failed before it.
- Never invent data, scores or results. When something fails or is unknown, say it.
- No AI attribution anywhere: no co-author trailer or footer naming a tool or a model, no mention of an
  assistant, a chat or a session in commits, pull requests, code or comments. Write for a reader who never
  saw the conversation.

## Part A: in a competition project

### Start

1. Install as in Commands (`".[all,dev]"` if the model needs torch).
2. Read the rules, then pick a route (README "Use it, change it, or skip it") and write it in the notes with
   the reason:
   - one class, number, label set or mask per row:
     `mlt init --train data/<c>/train.csv --test data/<c>/test.csv --sample data/<c>/sample_submission.csv`
   - speech, OCR, translation, detection, any text answer: the same command with `--modality custom`, then
     replace `Model` and `metric` in `solution.py` (README "Anything else: your own model and metric").
     Your class gets every csv column, so it reads the audio or image from a path column. Several answers
     per id (boxes, segments): first build a train file with one row per id and a JSON list as target.
   - your own training script (HF Trainer, NeMo, a notebook): `mlt folds configs/<c>.yaml`, train on that
     folds file, then `mlt import configs/<c>.yaml oof.csv test_pred.csv --name <run>` (README "Trained
     elsewhere").
   - nothing to predict out of fold (zero-shot generation, signal processing, audio to audio, an agent):
     skip `mlt` and write your own pipeline. Keep the layout and the habits listed in the README under
     "Use it, change it, or skip it", and stop at this step: steps 3 and 4 do not apply.
3. `mlt check configs/<c>.yaml`, then `mlt run configs/<c>.yaml`. With `task: custom`, write `combine()` or
   the test predictions come from the first trained fold only.
4. `mlt validate outputs/<run>/submission.csv --sample data/<c>/sample_submission.csv` on every file before
   upload. Do not upload unless the person you work for asks.

Do not force a task into a built-in modality.

### Rules

- One folds file for every run, and the competition metric with its direction.
- Split the folds the way the hidden test was split (new speakers, writers, sites, later dates), with
  `cv.scheme` and `cv.group_col` or `cv.time_col` (README "Validation that tracks the leaderboard").
  No test rows and no target-derived columns in the features.
- Write the metric as the organisers compute it (normalisation, casing, averaging). If the rules leave it
  unclear, say so in the notes instead of guessing.
- Competition code lives in the project (`solution.py`, your own modules), not in `src/mlt/`.
- Check external data and pretrained models against the competition rules before using them.
- Never commit data, weights, outputs, submissions, `.env`, `kaggle.json` or any token.

### Template feedback

Keep one file, `TEMPLATE_FEEDBACK.md` at the project root, in English. One line per point:
`- <date> | <task type> | worked / slowed / blocked | what happened, file:line | proposed change`
An edit you made to `src/mlt/` is a point too. A project that skipped `mlt` still writes this file: the
reason in a few lines, and what would have made the template usable. At the end of the competition, add one line:
`verdict: flexible enough for <task type>: yes / no, because ...`. A fix useful beyond this competition
may go to the template as a pull request against `flexible-core` (part B), only once the maintainer agrees;
otherwise the feedback file is enough.

## Part B: changing the template

### How the repository evolves

- A new option in core needs a competition that needed it; name that need in the pull request. Prefer the
  existing extension points: `modality: custom`, `metric: "module:function"`, `mlt import`, `extends:`, `--set`.
- When this file is wrong or missing a rule you needed, fix it in the same pull request.

### Code

- Each module in `src/mlt` opens with a docstring saying what it holds, then `from __future__ import
  annotations`, except `serve.py` (FastAPI must see the real types) and the package `__init__` files.
  Function docstrings are one or two plain sentences, without Args or Returns sections. Comments say why.
- `print` is for results the user asked for (reports, tables, check verdicts) and the short next-step hints
  of `init` and `example`. Progress and diagnostics go through `LOG` from `mlt.utils`, with `%s` arguments.
  Never log a secret.
- An error a user can hit raises `ValueError`, `ConfigError`, `KeyError`, `FileNotFoundError` or
  `ImportError` with a message that says what to do; `cli.main` turns it into a short message and exit 1.
- torch stays optional: import it at module top only in `engine.py` and `models/`, elsewhere inside the
  function that needs it. CLI imports stay lazy per command.
- A new config key goes in `DEFAULTS` in `src/mlt/config.py`, or loading fails with "Unknown config key".
- Plain ASCII in comments, docstrings and Markdown: no em dash, no Unicode arrows, no emoji, and no banner
  rows in new code (the existing ones stay). Accented letters inside data strings are fine.

### Tests and docs

- Use the fixtures in `tests/conftest.py` (`workdir`, `make_cfg`) and tiny synthetic data. A test that needs
  torch gets the `torch` marker, one that downloads gets `network`; the fast suite stays offline.
- A bug fix comes with a test that failed before it. A new modality or pipeline gets a small synthetic test
  and, when it runs in under a minute on CPU, a demo step in `.github/workflows/ci.yml`.
- A new `*.yaml` under `configs/` must load: `pytest -q tests/test_examples.py -k configs_load`.
- Do not weaken an assertion to make a test pass. If the behaviour changed on purpose, say why in the PR.
- A change to a command, option, config key or output file updates the README section that describes it,
  in the same pull request.

### Pull requests

- Branch from `flexible-core` and target it (see Trial status). One pull request per feature, not one per
  small step.
- The description says the problem, the change and the evidence: the commands you ran and their results
  (test counts, CV score before and after). Claim only checks you ran.
- CI runs on every pull request and must be green before review. The maintainer reviews and merges.
- Commit subjects are short imperative English sentences with no prefix, as in the recent `git log`.
- Run `git status` before each commit: nothing from `.gitignore` and no stray `uv.lock`.
- `scripts/` and `templates/docs/` are copies maintained in another source. Do not edit them here, not even
  to fix their ruff findings (CI does not lint `scripts/`); describe the needed change in the pull request.

## Traps

- Do not run `ruff format` or `make format`: the code is not ruff-formatted and most files would change.
- The make targets that run `mlt`, `pytest` or `ruff` use plain `uv run`: it writes an untracked `uv.lock` and
  does not install the `dev` extra. Prefer the commands above; delete a stray `uv.lock` before a commit.
- `mlt init` run again rewrites `configs/<name>.yaml` without a warning. It keeps an existing `solution.py`.

<!-- Maintainer note: this file works if diffs stay small and on topic, CI is green on every pull request,
the README matches the code, and each trial competition leaves a usable TEMPLATE_FEEDBACK.md. -->
