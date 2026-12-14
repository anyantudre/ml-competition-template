"""Reload a finished run and predict new rows with every fold model (averaged)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import TargetEncoder, read_sample, read_table, row_ids
from .pipelines import get_pipeline
from .submission import build_submission, write_submission
from .utils import LOG, read_json


class Predictor:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        if not (self.run_dir / "models").exists():
            raise FileNotFoundError(f"{self.run_dir}/models not found (imported run, or train.save_models false?)")
        self.cfg = load_config(self.run_dir / "config.yaml")
        self.state = read_json(self.run_dir / "state.json")
        self.task = self.state["task"]
        self.metric = self.state["metric"]
        self.enc = TargetEncoder.from_state(self.state["target"])
        columns = self.state["columns"]
        self.pipe = get_pipeline(self.cfg, self.task, self.enc, self.metric,
                                 tuple(columns) if columns else None)
        # the folds that made the test predictions of the run
        folds = self.state["folds"][:1] if self.pipe.first_fold_only else self.state["folds"]
        self.folders = [self.run_dir / "models" / f"fold{f}" for f in folds]
        self.artifacts = [self.pipe.load(f) for f in self.folders]
        LOG.info("loaded %d fold models from %s", len(self.artifacts), self.run_dir)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        df = df.reset_index(drop=True)
        if self.state["columns"]:  # tabular: absent feature columns count as missing values
            for c in self.state["columns"][0]:
                if c not in df.columns:
                    df[c] = np.nan
        pred = self.pipe.combine_folds([self.pipe.predictions(a, df) for a in self.artifacts])
        if self.cfg["target_transform"] == "log1p":
            pred = np.expm1(pred)
        return pred

    def submission(self, df: pd.DataFrame, sample: pd.DataFrame | None = None) -> pd.DataFrame:
        pred = self.predict(df)
        return build_submission(self.cfg, row_ids(self.cfg, df), pred, self.task, self.enc,
                                self.metric, sample, self.state.get("cuts"))

    def labels(self, pred: np.ndarray):
        """Human-readable output for an API: class labels, probabilities or values."""
        if self.task in {"binary", "multiclass"}:
            idx = (pred[:, 0] >= self.cfg["submission"]["threshold"]).astype(int) if self.task == "binary" else pred.argmax(1)
            return self.enc.decode(idx).tolist()
        if self.task == "multilabel":
            return (pred >= self.cfg["submission"]["threshold"]).astype(int).tolist()
        if self.task == "custom" and pred.shape[1] > 1:
            return pred.tolist()
        return pred[:, 0].tolist()


def predict_file(run_dir: str, input_path: str, out: str | None = None,
                 sample_path: str | None = None) -> Path:
    if Path(run_dir, "state.json").exists() and read_json(Path(run_dir) / "state.json")["task"] == "segmentation":
        from .pipelines.segmentation import predict_segmentation

        return predict_segmentation(run_dir, input_path, out)
    p = Predictor(run_dir)
    df = read_table(input_path, id_col=p.cfg["data"]["id_col"])
    sample = read_sample(p.cfg, sample_path)
    sub = p.submission(df, sample)
    out_path = Path(out or Path(run_dir) / "submission_predict.csv")
    for msg in write_submission(p.cfg, sub, sample, out_path, p.task):
        LOG.warning("submission problem: %s", msg)
    LOG.info("wrote %s (%d rows)", out_path, len(sub))
    return out_path
