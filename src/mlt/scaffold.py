"""`mlt init`: read a competition's files and write a starter config.

It guesses the id column, the target(s), the modality and the task from train, test and
sample_submission. Read the result: every guess is printed and easy to change.
With `--modality custom` it also writes solution.py, a model class and a metric to fill.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from .data import DEFAULT_METRIC, infer_task, read_table
from .metrics import is_custom

IMAGE_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".dcm")


SOLUTION = '''"""The model and the metric of this competition. Replace both, then: mlt run {config}"""

from collections import Counter

from mlt.pipelines.base import Pipeline


class Model(Pipeline):
    """Baseline to replace: always answer with the most frequent training target."""

    def fit_fold(self, train, y_train, valid, y_valid, test, fold):
        # train, valid and test are DataFrames with every column of the files.
        # Targets are strings, exactly as in train.csv. Settings: self.cfg["model"]["params"].
        # Return anything predict() needs: a model, or the path of a checkpoint.
        return Counter(y_train).most_common(1)[0][0]

    def predict(self, artifact, df):
        # One prediction per row of df, in the same order.
        return [artifact] * len(df)

    # Optional. The test predictions come from the first fold unless you merge the folds here:
    # def combine(self, preds):
    #     return [Counter(votes).most_common(1)[0][0] for votes in zip(*preds)]

    # Optional. The artifact is saved with joblib; override save(artifact, folder) and load(folder)
    # for a model that has its own format.


def metric(y_true, y_pred):
    """The competition metric on the whole set. Baseline to replace: share of wrong answers.

    Change metric_direction in the config if a higher value is better.
    """
    return sum(t != p for t, p in zip(y_true, y_pred)) / len(y_true)
'''


def _guess_id(cols_train, cols_test, sample):
    if sample is not None and sample.columns[0] in cols_test:
        return sample.columns[0]
    for c in cols_test:
        if c.lower() in {"id", "row_id", "sample_id", "image_id", "uid"} or c.lower().endswith("_id"):
            return c
    return None


def scaffold(train_path, test_path=None, sample_path=None, out=None, metric=None, name=None,
             modality=None) -> Path:
    if modality == "custom" and metric and not is_custom(metric):
        raise ValueError("with --modality custom, --metric is your own function (module:function); for a built-in "
                         f"metric, leave it out and set task and metric: {metric} in the written config")
    train = read_table(train_path, nrows=20000)
    test = read_table(test_path, nrows=2000) if test_path else None
    sample = read_table(sample_path, nrows=2000) if sample_path else None
    test_cols = list(test.columns) if test is not None else []
    id_col = _guess_id(list(train.columns), test_cols, sample)

    if sample is not None:
        sample_cols = [c for c in sample.columns if c != id_col]
        targets = [c for c in sample_cols if c in train.columns]
        if not targets:  # one probability column per class
            targets = [c for c in train.columns if c not in test_cols and c != id_col][:1]
    else:
        targets = [c for c in train.columns if c not in test_cols and c != id_col] if test is not None else []
    if not targets:
        raise ValueError("could not find the target column; pass --test or --sample, or edit the config")
    target = targets[0] if len(targets) == 1 else targets

    if modality == "custom":
        absent = [c for c in sample.columns if c != id_col and c not in train.columns] if sample is not None else []
        if absent:
            print(f"note: {absent} of the sample is not in train, so the target is a guess: check data.target")
        if id_col in train.columns and train[id_col].duplicated().any():
            print(f"note: several train rows share one {id_col}. Make a train file with one row per id first "
                  "(for boxes, a JSON list as the target)")
        return _scaffold_custom(train_path, test_path, sample_path, out, metric, name, id_col, target)

    features = [c for c in train.columns if c not in targets and c != id_col]
    modality, extra = "tabular", {}
    for c in features:
        s = train[c].dropna().astype(str)
        if s.empty:
            continue
        if s.str.lower().str.endswith(IMAGE_EXT).mean() > 0.9:
            modality, extra = "image", {"image_col": c, "image_dir": str(Path(train_path).parent)}
            break
        if s.str.len().mean() > 80 and train[c].dtype == object:
            modality, extra = "text", {"text_col": c}
    task = infer_task(train[targets])
    if sample is not None and len(targets) == 1 and len([c for c in sample.columns if c != id_col]) > 1:
        task = "multiclass"
    metric = metric or DEFAULT_METRIC[task]
    model = {"tabular": {"name": "lgbm"}, "text": {"name": "tfidf"},
             "image": {"backbone": "resnet18"}}[modality]
    name = name or Path(train_path).parent.name or "competition"

    cfg = {"modality": modality, "task": task, "metric": metric,
           "data": {**_files(train_path, test_path, sample_path), "id_col": id_col, "target": target, **extra},
           "model": model}
    out_path = Path(out or f"configs/{name}.yaml")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Starter config written by `mlt init` for {name}.\n"
              "# Check the guesses below, then: mlt check <this file>  and  mlt run <this file>\n")
    out_path.write_text(header + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"id column: {id_col}\ntarget: {target}\nmodality: {modality}\ntask: {task}\nmetric: {metric}")
    print(f"wrote {out_path}\nnext: mlt check {out_path.as_posix()}  then  mlt run {out_path.as_posix()}")
    return out_path


def _files(train, test, sample) -> dict:
    paths = {"train": train, "test": test, "sample_submission": sample}
    return {k: str(p).replace("\\", "/") if p else None for k, p in paths.items()}


def _scaffold_custom(train, test, sample, out, metric, name, id_col, target) -> Path:
    name = name or Path(train).parent.name or "competition"
    cfg = {"modality": "custom", "task": "custom", "metric": metric or "solution:metric",
           "metric_direction": "minimize",
           "data": {**_files(train, test, sample), "id_col": id_col, "target": target},
           "cv": {"n_splits": 5, "group_col": None},
           "model": {"entry": "solution:Model", "params": {}}}
    out_path = Path(out or f"configs/{name}.yaml")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Starter config written by `mlt init --modality custom` for {name}.\n"
              "# 1. Check metric_direction, id_col and target. 2. Fill the class and the metric in solution.py.\n"
              "# cv: set group_col (speaker, document, patient...) when the test groups are new, and add\n"
              "#     scheme: holdout to train a heavy model only once.\n")
    out_path.write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"id column: {id_col}\ntarget: {target}\nwrote {out_path}")
    solution = Path("solution.py")
    if solution.exists():
        print("solution.py already exists, left as it is")
    else:
        solution.write_text(SOLUTION.replace("{config}", out_path.as_posix()), encoding="utf-8")
        print("wrote solution.py (a baseline that runs; replace its class and its metric)")
    print(f"next: mlt run {out_path.as_posix()}")
    return out_path
