"""Interface shared by the modality pipelines, and the base class of your own model (`modality: custom`)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..data import as_matrix
from ..metrics import get_metric, score


class Pipeline:
    def __init__(self, cfg: dict, task: str, target_enc, metric: str, columns):
        self.cfg = cfg
        self.task = task
        self.target_enc = target_enc
        self.metric = metric
        self.columns = columns  # (features, cats, nums, dates) for tabular, else None
        self.n_out = target_enc.n_outputs

    # subclasses implement these two
    def fit_fold(self, train: pd.DataFrame, y_train: np.ndarray, valid: pd.DataFrame,
                 y_valid: np.ndarray, test: pd.DataFrame | None, fold: int):
        raise NotImplementedError

    def predict(self, artifact, df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    # optional
    def combine(self, preds: list):
        """One test prediction from the list of fold predictions. Numbers are averaged. With
        `task: custom` the first fold is used: override this to vote, rescore or pick."""
        return preds[0] if self.task == "custom" else np.mean(preds, axis=0)

    def importance(self, artifact) -> pd.Series | None:
        return None

    def save(self, artifact, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, folder / "artifact.joblib", compress=3)

    def load(self, folder: Path):
        return joblib.load(folder / "artifact.joblib")

    # helpers
    @property
    def first_fold_only(self) -> bool:
        return self.task == "custom" and type(self).combine is Pipeline.combine

    def predictions(self, artifact, df: pd.DataFrame) -> np.ndarray:
        return as_matrix(self.predict(artifact, df), len(df), self.n_out, objects=self.task == "custom")

    def combine_folds(self, preds: list[np.ndarray]) -> np.ndarray:
        if self.task != "custom":
            return as_matrix(self.combine(preds), len(preds[0]), self.n_out)
        if len(preds) == 1:
            return preds[0]
        flat = [p[:, 0] if self.n_out == 1 else p for p in preds]
        return as_matrix(self.combine(flat), len(flat[0]), self.n_out, objects=True)

    def score_fn(self, y_valid: np.ndarray):
        thr = self.cfg["submission"]["threshold"]
        return lambda pred: score(self.metric, y_valid, pred, self.task, threshold=thr)

    @property
    def greater_is_better(self) -> bool:
        return get_metric(self.metric).greater_is_better
