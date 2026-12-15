"""`mlt import`: register predictions made elsewhere (your own script, a notebook, a GPU server).

Train with the folds file written by `mlt folds`, save the out-of-fold predictions as a csv with the
id column and one prediction column (`pred`, or `pred_<class>` for several), then import them. They
get the same score, checks, submission and line in runs.csv as any other run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import as_matrix, read_predictions, read_table
from .folds import fold_ids
from .metrics import score
from .train import RunResult, prepare, score_oof, write_run
from .utils import LOG


def _read_matched(path, ids: pd.Series, enc) -> tuple[pd.DataFrame, np.ndarray]:
    """The file's rows in the order of `ids` (absent ids give empty rows) and their predictions."""
    id_col = ids.name
    custom = enc.task == "custom"
    df = read_predictions(path, id_col) if custom else read_table(path, id_col=id_col)
    if id_col not in df.columns:
        raise ValueError(f"{path} has no id column '{id_col}'")
    if df[id_col].duplicated().any():
        raise ValueError(f"{path} has {int(df[id_col].duplicated().sum())} duplicated ids")
    cols, rest = enc.pred_columns(), [c for c in df.columns if c not in (id_col, "fold")]
    if not set(cols) <= set(df.columns):
        if len(cols) > 1 or len(rest) != 1:  # a single column may have any name
            raise ValueError(f"{path}: task {enc.task} needs the prediction column(s) {cols[:9]}, found {rest[:9]}")
        cols = rest
    unknown = ~df[id_col].astype(str).isin(set(ids.astype(str)))
    if unknown.any():
        LOG.warning("%s: %d ids are not in the competition file, ignored", path, int(unknown.sum()))
    rows = df.set_index(df[id_col].astype(str)).reindex(ids.astype(str)).reset_index(drop=True)
    try:
        return rows, rows[cols].to_numpy(object if custom else float)
    except ValueError as exc:
        raise ValueError(f"{path}: task {enc.task} needs numbers in {cols} ({exc})") from exc


def import_run(cfg: dict, oof_path: str, test_path: str | None = None) -> RunResult:
    run_dir = Path(cfg["output_dir"]) / cfg["name"]
    if (run_dir / "models").exists():
        raise ValueError(f"{run_dir} holds a run trained by mlt; choose another --name")
    ctx = prepare(cfg)
    task, metric, enc, folds = ctx["task"], ctx["metric"], ctx["enc"], ctx["folds"]
    id_col = cfg["data"]["id_col"]
    if task == "segmentation" or not id_col:
        raise ValueError("mlt import needs data.id_col, and a task other than segmentation")

    rows, oof = _read_matched(oof_path, ctx["train"][id_col], enc)
    there = ~pd.isna(oof).any(axis=1)
    if task == "custom":  # a fold with only empty texts was not predicted
        for f in fold_ids(folds):
            there[folds == f] &= any(v != "" for v in oof[folds == f].ravel())
    if "fold" in rows.columns:
        other = there & (pd.to_numeric(rows["fold"], errors="coerce").to_numpy() != folds)
        if other.any():
            raise ValueError(f"{int(other.sum())} rows of {oof_path} have another fold than {ctx['folds_path']}; "
                             "train on that folds file, otherwise runs cannot be compared")
    else:
        LOG.warning("%s has no fold column, so the folds are not checked: every row must come from a model that "
                    "did not train on it, following %s", oof_path, ctx["folds_path"])
    done = [f for f in fold_ids(folds) if there[folds == f].any()]
    partial = {f: int((~there[folds == f]).sum()) for f in done if not there[folds == f].all()}
    if not done or partial:
        raise ValueError(f"{oof_path}: " + (f"missing predictions in folds (fold: rows) {partial}" if partial
                                            else "no prediction for any validation row"))
    scored = np.isin(folds, done)

    test_pred = None
    if test_path:
        if ctx["test"] is None:
            raise ValueError("data.test is empty in the config, so test predictions cannot be matched")
        _, test_pred = _read_matched(test_path, ctx["test"][id_col], enc)
        absent = int(pd.isna(test_pred).any(axis=1).sum())
        if absent:
            raise ValueError(f"{test_path}: {absent} test rows have no prediction")
        test_pred = as_matrix(test_pred, len(test_pred), enc.n_outputs, objects=task == "custom")

    thr = cfg["submission"]["threshold"]
    fold_scores = [score(metric, ctx["y"][folds == f], oof[folds == f], task, threshold=thr) for f in done]
    cv, cuts, extra = score_oof(ctx["y"], oof, scored, task, metric, thr)
    LOG.info("CV %s %.5f on folds %s", metric, cv, done)
    run_cfg = {**cfg, "train": {**cfg["train"], "folds": done},
               "model": {**cfg["model"], "name": "import", "entry": None, "backbone": None, "params": {}}}
    result = RunResult(cfg["name"], cv, fold_scores, run_dir, oof, test_pred, extra)
    if test_pred is None:  # left by an earlier import with the same name
        for name in ("test_pred.csv", cfg["submission"]["file"]):
            (run_dir / name).unlink(missing_ok=True)
    write_run(run_cfg, ctx, result, cuts=cuts)
    return result
