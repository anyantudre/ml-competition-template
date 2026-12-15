"""Your own model and metric (`modality: custom`), and runs imported from your own training code."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import has
from mlt.cli import main
from mlt.compare import compare_runs
from mlt.config import ConfigError, load_config
from mlt.data import as_matrix, read_table
from mlt.ensemble import ensemble_runs
from mlt.importer import import_run
from mlt.predict import Predictor
from mlt.scaffold import scaffold
from mlt.submission import score_submission
from mlt.train import prepare, run_cv
from mlt.utils import load_object

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = "configs/examples/custom_shorthand"
TEXTS = ["NA", "", "007", "null", 'a, "quoted" word', "nǔ ɖu", "plain", "7"]

SOLUTION = '''
import numpy as np
from mlt.pipelines.base import Pipeline


class Echo(Pipeline):
    """Copies the input; `wrong_every` spoils some rows."""

    def fit_fold(self, train, y_train, valid, y_valid, test, fold):
        assert all(isinstance(v, str) for v in y_train)
        return fold

    def predict(self, fold, df):
        step = self.cfg["model"]["params"].get("wrong_every", 0)
        return [f"fold{fold}" if step and i % step == 0 else f"t{v}" for i, v in enumerate(df["x"])]


class Voter(Echo):
    def combine(self, preds):
        assert len(preds) > 1 and preds[0].ndim == 1
        return [f"{len(preds)} votes"] * len(preds[0])


class Linear(Pipeline):
    """A plain numeric model: predictions as a 1-D array."""

    def fit_fold(self, train, y_train, valid, y_valid, test, fold):
        return np.polyfit(train["x1"], y_train, 1)

    def predict(self, coef, df):
        return np.polyval(coef, df["x1"])


class Short(Echo):
    def predict(self, fold, df):
        return ["one"]


class Crash(Echo):
    def fit_fold(self, train, *args):
        return train["nope"]


class Lists(Echo):
    def predict(self, fold, df):
        return [[v, v] for v in df["x"]]


def wrong(y_true, y_pred):
    return float(np.mean([t != p for t, p in zip(y_true, y_pred)]))


def length_gap(y_true, y_pred):
    return float(np.mean([abs(len(t) - len(p)) for t, p in zip(y_true, y_pred)]))


def mean_error(y_true, y_pred):
    assert y_true.ndim == y_pred.ndim == 1
    return float(np.abs(y_true - y_pred).mean())


def text_metric(y_true, y_pred):
    return "good"


not_a_pipeline = wrong
'''


@pytest.fixture
def project(workdir, monkeypatch):
    """A project folder with solution.py, isolated from the other tests' modules."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in [m for m in sys.modules if m == "solution" or m.split(".")[0] == "configs"]:
        monkeypatch.delitem(sys.modules, name)
    (workdir / "solution.py").write_text(SOLUTION, encoding="utf-8")
    yield workdir
    for name in [m for m in sys.modules if m == "solution" or m.split(".")[0] == "configs"]:
        del sys.modules[name]


@pytest.fixture
def text_cfg(project):
    """60 rows in 12 groups; the target of row x is 't<x>'."""
    folder = project / "data" / "toy"
    folder.mkdir(parents=True)
    df = pd.DataFrame({"id": [f"r{i:02d}" for i in range(80)], "x": range(80), "speaker": [i // 5 for i in range(80)]})
    df["text"] = "t" + df["x"].astype(str)
    df[:60].to_csv(folder / "train.csv", index=False)
    df[60:].drop(columns="text").to_csv(folder / "test.csv", index=False)
    df[60:][["id", "text"]].to_csv(folder / "solution.csv", index=False)
    df[60:][["id"]].iloc[::-1].assign(text="").to_csv(folder / "sample_submission.csv", index=False)

    def factory(name="toy", entry="solution:Echo", **extra):
        raw = {"name": name, "modality": "custom", "metric": "solution:wrong", "metric_direction": "minimize",
               "data": {"train": "data/toy/train.csv", "test": "data/toy/test.csv",
                        "sample_submission": "data/toy/sample_submission.csv", "id_col": "id", "target": "text"},
               "cv": {"n_splits": 3}, "model": {"entry": entry}}
        for key, value in extra.items():
            raw[key] = {**raw.get(key, {}), **value} if isinstance(value, dict) else value
        return load_config(data=raw)

    return factory


def test_string_targets_end_to_end(text_cfg):
    cfg = text_cfg(cv={"group_col": "speaker"})
    assert cfg["task"] == "custom"
    res = run_cv(cfg)
    assert res.score == 0.0 and len(res.fold_scores) == 3
    oof = pd.read_csv(res.run_dir / "oof.csv")
    assert list(oof.columns) == ["id", "fold", "text", "pred"] and (oof["text"] == oof["pred"]).all()
    train = pd.read_csv(cfg["data"]["train"])
    assert (oof.groupby(train["speaker"])["fold"].nunique() == 1).all()
    sub, sample = pd.read_csv(res.run_dir / "submission.csv"), pd.read_csv(cfg["data"]["sample_submission"])
    assert sub["id"].tolist() == sample["id"].tolist() and sub["text"].iloc[0] == "t79"
    row = pd.read_csv("outputs/runs.csv").iloc[-1]
    assert (row["task"], row["model"], row["cv"]) == ("custom", "solution:Echo", 0.0)


def test_text_predictions_use_first_fold_or_combine(text_cfg):
    first = run_cv(text_cfg("first", model={"params": {"wrong_every": 20}}))
    assert first.test_pred[0, 0] == "fold0"
    one = run_cv(text_cfg("one", train={"folds": [2, 1]}, model={"params": {"wrong_every": 20}}))
    assert one.test_pred[0, 0] == "fold2"
    test = pd.read_csv("data/toy/test.csv")
    assert Predictor("outputs/one").predict(test)[0, 0] == "fold2"  # same fold as the run
    voted = run_cv(text_cfg("voted", entry="solution:Voter"))
    assert voted.test_pred[0, 0] == "3 votes"
    shutil.copytree("outputs/voted/models/fold0", "outputs/voted/models/fold9")  # left by an older run
    assert Predictor("outputs/voted").predict(test)[0, 0] == "3 votes"
    single = run_cv(text_cfg("single", entry="solution:Voter", cv={"scheme": "holdout"}))
    assert len(single.fold_scores) == 1 and single.test_pred[0, 0] == "t60"


def test_holdout_keeps_groups_whole(text_cfg):
    ctx = prepare(text_cfg(cv={"scheme": "holdout", "group_col": "speaker"}))
    groups = pd.Series(ctx["folds"]).groupby(ctx["train"]["speaker"]).nunique()
    assert (groups == 1).all() and set(ctx["folds"]) == {-1, 0}
    prepare(text_cfg(cv={"scheme": "holdout"}))  # its own folds file: adding group_col later must not reuse it
    assert len(list(Path("outputs/folds").glob("*holdout*.csv"))) == 2


def test_group_col_problems_are_reported(text_cfg, caplog):
    with pytest.raises(KeyError, match="cv.group_col 'speeker' is not a column"):
        prepare(text_cfg(cv={"group_col": "speeker"}))
    train = pd.read_csv("data/toy/train.csv")
    train.assign(speaker=train["speaker"].where(train["x"] > 3)).to_csv("gaps.csv", index=False)
    with pytest.raises(ValueError, match="'speaker' is empty in 4 training rows"):
        prepare(text_cfg(cv={"group_col": "speaker"}, data={"train": "gaps.csv"}))
    prepare(text_cfg(cv={"group_col": "speaker"}))
    assert "several folds" not in caplog.text
    prepare(text_cfg(cv={"group_col": "speaker", "scheme": "kfold"}))  # kfold does not look at the groups
    assert "12 values of 'speaker' are in several folds" in caplog.text


def test_ids_with_leading_zeros_survive(text_cfg):
    for name in ("train", "test", "sample_submission", "solution"):
        df = pd.read_csv(f"data/toy/{name}.csv")
        df.assign(id="00" + df["id"].str[1:]).to_csv(f"data/toy/{name}.csv", index=False)
    cfg = text_cfg()
    run = run_cv(cfg)
    assert (run.run_dir / "submission.csv").read_text().splitlines()[1] == "0079,t79"
    again = import_run(text_cfg("again"), run.run_dir / "oof.csv", run.run_dir / "test_pred.csv")
    assert again.score == run.score
    (pd.read_csv(run.run_dir / "submission.csv")).to_csv("no_zeros.csv", index=False)
    with pytest.raises(SystemExit):
        main(["validate", "no_zeros.csv", "--sample", "data/toy/sample_submission.csv"])
    with pytest.raises(ValueError, match="repeats 1 ids"):
        score_submission(read_table("no_zeros.csv").iloc[[0, 0, 1]], read_table("data/toy/solution.csv"),
                         "solution:wrong", "custom", "id")


def test_id_column_in_second_place_keeps_its_zeros(text_cfg, caplog):
    for name in ("train", "test"):  # the sample has the id first
        df = pd.read_csv(f"data/toy/{name}.csv")
        df.assign(id="00" + df["id"].str[1:])[["x", *df.columns.drop("x")]].to_csv(f"data/toy/{name}.csv", index=False)
    sample = pd.read_csv("data/toy/sample_submission.csv")
    sample.assign(id="00" + sample["id"].str[1:]).to_csv("data/toy/sample_submission.csv", index=False)
    run = run_cv(text_cfg())
    assert (run.run_dir / "submission.csv").read_text().splitlines()[1] == "0079,t79"
    assert import_run(text_cfg("again"), run.run_dir / "oof.csv", run.run_dir / "test_pred.csv").score == run.score
    main(["predict", str(run.run_dir), "--input", "data/toy/test.csv", "--sample", "data/toy/sample_submission.csv"])
    assert (run.run_dir / "submission_predict.csv").read_text() == (run.run_dir / "submission.csv").read_text()
    sample.assign(id=sample["id"].str[1:]).to_csv("data/toy/sample_submission.csv", index=False)
    run_cv(text_cfg("numbers"))  # ids without their zeros in the sample only: reported, no crash after training
    assert "20 missing values" in caplog.text


def test_wrong_sample_fails_before_training(text_cfg):
    sample = pd.read_csv("data/toy/sample_submission.csv")
    for message, bad in {"no id column 'id'": sample.rename(columns={"id": "ID"}), "columns": sample.assign(more=1)}.items():
        bad.to_csv("bad.csv", index=False)
        with pytest.raises(ValueError, match=message):
            run_cv(text_cfg(data={"sample_submission": "bad.csv"}))
        assert not Path("outputs/toy").exists()


@pytest.mark.parametrize("scheme", ["stratified", "binned", "stratified_group"])
def test_class_based_schemes_are_refused(text_cfg, scheme):
    with pytest.raises(ValueError, match="use kfold, group, time or holdout"):
        prepare(text_cfg(cv={"scheme": scheme, "group_col": "speaker"}))


def test_texts_that_look_like_missing_values_survive(text_cfg):
    frame = pd.DataFrame({"id": range(8), "text": TEXTS, "num": [1, None, 3, 4, 5, 6, 7, 8]})
    frame.to_csv("odd.csv", index=False)
    back = read_table("odd.csv", text_cols=["text", "absent"])
    assert back["text"].tolist() == TEXTS and back["num"].isna().sum() == 1
    frame.to_csv("odd.tsv", index=False, sep="\t")
    assert read_table("odd.tsv", text_cols=["text"])["text"].tolist() == TEXTS
    ctx = prepare(text_cfg(data={"train": "odd.csv", "test": None, "sample_submission": None}))
    assert ctx["y"].tolist() == TEXTS  # the empty target is an answer, not a missing label


def test_ids_with_leading_zeros_on_a_built_in_task(make_cfg):
    cfg, path = make_cfg("binary", "logreg")
    for key in ("train", "test", "sample_submission"):
        df = pd.read_csv(cfg["data"][key])
        df.assign(id=[f"{i:06d}" for i in df["id"]]).to_csv(cfg["data"][key], index=False)
    res = run_cv(cfg)
    ids = read_table(cfg["data"]["sample_submission"])["id"].tolist()
    other = import_run(load_config(path, data={"name": "copy"}), res.run_dir / "oof.csv", res.run_dir / "test_pred.csv")
    ensemble_runs([str(res.run_dir), str(other.run_dir)], method="mean", name="blend", output_dir=cfg["output_dir"])
    assert compare_runs(str(res.run_dir), str(other.run_dir), n_boot=20)["verdict"] == "tie"
    main(["predict", str(res.run_dir), "--input", cfg["data"]["test"], "--sample", cfg["data"]["sample_submission"]])
    for file in (res.run_dir / "submission.csv", other.run_dir / "submission.csv", res.run_dir / "submission_predict.csv",
                 Path(cfg["output_dir"]) / "blend" / "submission.csv"):
        sub = pd.read_csv(file, dtype={"id": str})
        assert sub["id"].tolist() == ids and ids[0].startswith("00") and sub["target"].notna().all()


def test_compare_custom_runs(text_cfg, capsys):
    a = run_cv(text_cfg("a", model={"params": {"wrong_every": 2}}))
    b = run_cv(text_cfg("b", model={"params": {"wrong_every": 5}}))
    res = compare_runs(str(a.run_dir), str(b.run_dir), n_boot=200)
    assert res["delta"] > 0 and res["se"] > 0 and res["verdict"] == "likely real"
    assert res["a"] == pytest.approx(a.score)
    assert compare_runs(str(a.run_dir), str(a.run_dir), n_boot=50)["verdict"] == "tie"
    partial = run_cv(text_cfg("partial", train={"folds": [1]}))
    res = compare_runs(str(a.run_dir), str(partial.run_dir), n_boot=50)
    assert res["a"] == pytest.approx(a.fold_scores[1]) and res["b"] == 0.0


def test_compare_refuses_predictions_that_do_not_survive_the_csv(text_cfg):
    runs = [run_cv(text_cfg(n, entry="solution:Lists", metric="solution:length_gap")) for n in "ab"]
    with pytest.raises(ValueError, match="predict strings"):
        compare_runs(str(runs[0].run_dir), str(runs[1].run_dir), n_boot=10)


def test_text_runs_cannot_be_blended(text_cfg):
    runs = [str(run_cv(text_cfg(n)).run_dir) for n in "ab"]
    with pytest.raises(ValueError, match="cannot be averaged"):
        ensemble_runs(runs)


def test_several_targets(text_cfg):
    ctx_cfg = text_cfg()
    train = pd.read_csv(ctx_cfg["data"]["train"]).assign(tone="high")
    train.to_csv("two.csv", index=False)
    Path("two.py").write_text(
        "from mlt.pipelines.base import Pipeline\n"
        "class Two(Pipeline):\n"
        "    def fit_fold(self, *args): return 0\n"
        "    def predict(self, art, df): return [(f't{v}', 'high') for v in df['x']]\n"
        "def exact(y, p): return float((y == p).all(axis=1).mean())\n", encoding="utf-8")
    sample = pd.read_csv("data/toy/sample_submission.csv")[["id"]].assign(tone="", text="")
    sample.to_csv("two_sample.csv", index=False)
    res = run_cv(text_cfg("two", entry="two:Two", metric="two:exact", metric_direction="maximize",
                          data={"train": "two.csv", "target": ["text", "tone"], "sample_submission": "two_sample.csv"}))
    assert res.score == 1.0
    sub = pd.read_csv(res.run_dir / "submission.csv")
    assert list(sub.columns) == ["id", "tone", "text"] and set(sub["tone"]) == {"high"}


def test_own_model_and_metric_on_a_standard_task(make_cfg, project):
    own = {"modality": "custom", "metric": "solution:mean_error", "metric_direction": "minimize",
           "model": {"name": None, "entry": "solution:Linear"}}
    cfg, path = make_cfg("regression", "ridge", **own)
    res = run_cv(cfg)
    assert res.test_pred.shape == (100, 1) and res.test_pred.dtype == float
    assert np.allclose(Predictor(res.run_dir).predict(pd.read_csv(cfg["data"]["test"])), res.test_pred)
    other = load_config(path, ["modality=tabular", "model.entry=null", "model.name=ridge"], data={"name": "ridge"})
    b = run_cv(other)  # the same custom metric on a built-in model
    assert compare_runs(str(res.run_dir), str(b.run_dir), n_boot=50)["se"] > 0
    blend = ensemble_runs([str(res.run_dir), str(b.run_dir)], output_dir=cfg["output_dir"])
    assert blend <= max(res.score, b.score)  # minimised


def test_custom_metric_on_probabilities_submits_probabilities(make_cfg, project):
    Path("brier.py").write_text("def brier(y, p):\n    return float(((y - p) ** 2).mean())\n", encoding="utf-8")
    cfg, _ = make_cfg("binary", "logreg", metric="brier:brier", metric_direction="minimize")
    res = run_cv(cfg)
    assert 0 < res.score < 0.25
    assert pd.read_csv(res.run_dir / "submission.csv")["target"].between(0, 1).all()


@pytest.mark.parametrize("change, message", [
    ({"metric_direction": None}, "needs metric_direction"),
    ({"metric": "auc", "task": "custom", "metric_direction": None}, "needs your own metric"),
    ({"modality": "tabular", "model": {"entry": None}, "task": "custom"}, "needs modality: custom"),
    ({"modality": "tabular"}, "model.entry needs modality: custom"),
    ({"target_transform": "log1p"}, "numeric targets"),
    ({"metric": "rmse", "task": "regression", "metric_direction": "maximize"}, "contradicts"),
])
def test_config_errors(text_cfg, change, message):
    with pytest.raises(ConfigError, match=message):
        text_cfg(**change)


@pytest.mark.parametrize("change, message", [
    ({"entry": "solution:Nope"}, "has no 'Nope'"),
    ({"entry": "nowhere:Model"}, "no module 'nowhere'"),
    ({"entry": "solution:not_a_pipeline"}, "must be a class that extends"),
    ({"entry": None}, "needs model.entry"),
    ({"entry": "solution:Short"}, "expected predictions of shape"),
    ({"metric": "solution:text_metric"}, "must return one number"),
    ({"metric": "solution:nope"}, "has no 'nope'"),
])
def test_run_errors_are_clear(text_cfg, change, message):
    with pytest.raises((ValueError, ImportError), match=message):
        run_cv(text_cfg(**change))


def test_errors_in_your_own_code_point_to_debug(text_cfg, capsys, caplog):
    Path("configs").mkdir()
    for entry, hint in {"solution:Crash": True, "solution:Nope": False, "nowhere:Model": False}.items():
        raw = text_cfg(entry=entry)
        Path("configs/toy.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
        caplog.clear()
        with pytest.raises(SystemExit):
            main(["run", "configs/toy.yaml"])
        assert ("mlt --debug run" in caplog.text) == hint


def test_entry_as_a_file_path(text_cfg):
    for folder in ("mycode", "code"):
        Path(folder).mkdir()
        shutil.copy("solution.py", f"{folder}/own_model.py")
    assert run_cv(text_cfg(entry="mycode/own_model.py:Echo", metric="mycode.own_model:wrong")).score == 0.0
    shutil.copy("solution.py", "json.py")
    for entry in ("code/own_model.py:Echo", "json.py:Echo"):  # both are in the standard library
        with pytest.raises(ImportError, match="rename yours"):
            run_cv(text_cfg(entry=entry))
    assert load_object(f"{Path('mycode/own_model.py').resolve()}:Echo").__name__ == "Echo"
    for spec, message in {"../own_model.py:Echo": "must be inside the folder", "sys:Echo": "sys has no 'Echo'",
                          "solution:": "must look like"}.items():
        with pytest.raises(ValueError, match=message):
            load_object(spec)


def test_as_matrix_rejects_missing_custom_predictions():
    assert as_matrix([[1, 2], [3]], 2, 1, objects=True)[0, 0] == [1, 2]
    with pytest.raises(ValueError, match="4 predictions are None or nan"):
        as_matrix(["a", None, np.nan, np.float32("nan"), pd.NA], 5, 1, objects=True)
    with pytest.raises(ValueError, match="one item per row"):
        as_matrix("abc", 3, 1, objects=True)


# ---------------------------------------------------------------- mlt import
def _outside_run(cfg, name="mine", **columns):
    """What a separate training script would write: its own OOF and test files."""
    ctx = prepare(cfg)
    oof = pd.DataFrame({"id": ctx["train"]["id"], "fold": ctx["folds"], "prediction": "t" + ctx["train"]["x"].astype(str)})
    oof.sample(frac=1, random_state=0).assign(**columns).to_csv(f"{name}_oof.csv", index=False)
    ctx["test"][["id"]].assign(text="t" + ctx["test"]["x"].astype(str)).to_csv(f"{name}_test.csv", index=False)
    return ctx, oof


def test_import_text_run(text_cfg):
    cfg = text_cfg("mine", entry=None)
    _outside_run(cfg)
    res = import_run(cfg, "mine_oof.csv", "mine_test.csv")
    assert res.score == 0.0
    assert pd.read_csv(res.run_dir / "submission.csv")["text"].iloc[0] == "t79"
    assert pd.read_csv("outputs/runs.csv")["model"].iloc[-1] == "import"
    here = run_cv(text_cfg("here", model={"params": {"wrong_every": 3}}))
    assert compare_runs(str(here.run_dir), str(res.run_dir), n_boot=100)["delta"] > 0


def test_import_single_fold_and_bad_files(text_cfg):
    cfg = text_cfg("mine", entry=None)
    ctx, oof = _outside_run(cfg)
    oof[oof["fold"] == 1].to_csv("one.csv", index=False)
    res = import_run(cfg, "one.csv")
    assert json.loads((res.run_dir / "metrics.json").read_text())["fold_scores"] == [0.0] and res.test_pred is None
    own = run_cv(text_cfg("own", train={"folds": [1]}))  # oof.csv with an empty text in the other folds
    with pytest.raises(ValueError, match="trained by mlt; choose another"):
        import_run(text_cfg("own"), own.run_dir / "oof.csv")
    (res.run_dir / "submission.csv").write_text("old", encoding="utf-8")
    res = import_run(cfg, own.run_dir / "oof.csv")
    assert res.score == 0.0 and len(res.fold_scores) == 1 and not (res.run_dir / "submission.csv").exists()
    cases = {"another fold": oof.assign(fold=(oof["fold"] + 1) % 3), "missing predictions in folds": oof.iloc[5:],
             "duplicated ids": pd.concat([oof, oof]), "no id column": oof.drop(columns="id"),
             "needs the prediction column": oof.assign(text="true label")}
    for message, bad in cases.items():
        bad.to_csv("bad.csv", index=False)
        with pytest.raises(ValueError, match=message):
            import_run(cfg, "bad.csv")
    pd.read_csv("mine_test.csv").iloc[2:].to_csv("bad.csv", index=False)
    with pytest.raises(ValueError, match="2 test rows have no prediction"):
        import_run(cfg, "mine_oof.csv", "bad.csv")


@pytest.mark.parametrize("task", ["binary", "multiclass", "ordinal"])
def test_imported_numbers_match_the_original_run_and_blend(make_cfg, task):
    cfg, path = make_cfg(task, "lgbm")
    res = run_cv(cfg)
    again = import_run(load_config(path, data={"name": "copy"}), res.run_dir / "oof.csv", res.run_dir / "test_pred.csv")
    assert again.score == pytest.approx(res.score) and again.fold_scores == pytest.approx(res.fold_scores)
    oof = pd.read_csv(res.run_dir / "oof.csv")
    oof.assign(**{c: "yes" for c in oof if c.startswith("pred")}).to_csv("words.csv", index=False)
    with pytest.raises(ValueError, match="words.csv: task .* needs numbers"):
        import_run(load_config(path, data={"name": "words"}), "words.csv")
    a, b = (pd.read_csv(r.run_dir / "submission.csv") for r in (res, again))
    pd.testing.assert_frame_equal(a, b)
    ensemble_runs([str(res.run_dir), str(again.run_dir)], method="mean", output_dir=cfg["output_dir"])


# ------------------------------------------------------------- command line
def test_init_custom_writes_a_runnable_project(text_cfg):
    Path("solution.py").unlink()
    sys.modules.pop("solution", None)
    files = [f"--{k}={Path('data/toy') / v}" for k, v in
             {"train": "train.csv", "test": "test.csv", "sample": "sample_submission.csv"}.items()]
    main(["init", *files, "--modality", "custom"])
    assert "scheme" not in yaml.safe_load(Path("configs/toy.yaml").read_text(encoding="utf-8"))["cv"]  # otherwise a group_col added later would be ignored
    main(["run", "configs/toy.yaml"])
    assert pd.read_csv("outputs/toy/submission.csv")["text"].notna().all()
    Path("solution.py").write_text("# mine", encoding="utf-8")
    main(["init", *files, "--modality", "custom"])
    assert Path("solution.py").read_text(encoding="utf-8") == "# mine"
    with pytest.raises(ValueError, match="your own function"):
        scaffold("data/toy/train.csv", "data/toy/test.csv", metric="auc", modality="custom")


def test_shorthand_example_and_score_command(project, capsys):
    (project / "configs/examples").mkdir(parents=True)
    for suffix in (".py", ".yaml"):
        shutil.copy(ROOT / f"{EXAMPLE}{suffix}", project / f"{EXAMPLE}{suffix}")
    main(["example", "shorthand"])
    main(["run", f"{EXAMPLE}.yaml"])
    cv = json.loads(Path("outputs/custom_shorthand/metrics.json").read_text())["cv"]
    assert cv < 0.05
    capsys.readouterr()
    score = ["score", "outputs/custom_shorthand/submission.csv", "--solution", "data/shorthand/solution.csv"]
    main([*score, "--metric", "configs.examples.custom_shorthand:cer"])
    assert float(capsys.readouterr().out.split(":")[-1]) < 0.05
    with pytest.raises(SystemExit):
        main([*score, "--metric", "auc"])
    main(["check", f"{EXAMPLE}.yaml"])
    assert "different values" in capsys.readouterr().out
    main(["predict", "outputs/custom_shorthand", "--input", "data/shorthand/test.csv",
          "--sample", "data/shorthand/sample_submission.csv"])
    a, b = (Path("outputs/custom_shorthand", f).read_text(encoding="utf-8") for f in ("submission.csv", "submission_predict.csv"))
    assert a == b


@pytest.mark.skipif(not has("optuna"), reason="needs the tune extra")
def test_tune_custom_model(text_cfg):
    from mlt.tune import tune

    with pytest.raises(ValueError, match="tune.space"):
        tune(text_cfg(), n_trials=1)
    study = tune(text_cfg(tune={"space": {"model.params.wrong_every": {"type": "categorical", "choices": [2, 0]}}}), n_trials=4)
    assert study.best_value == 0.0


@pytest.mark.skipif(not has("fastapi"), reason="needs the serve extra")
def test_serve_custom_model(text_cfg):
    from fastapi.testclient import TestClient

    from mlt.serve import create_app

    client = TestClient(create_app(str(run_cv(text_cfg()).run_dir)))
    assert client.post("/predict", json={"records": [{"x": 5}]}).json()["predictions"] == ["t5"]
