"""Is run B really better than run A? A paired bootstrap over the same out-of-fold rows.

Both runs are scored on the same resampled rows each time, so the spread of the difference
reflects only the rows, not two independent draws. Reading the result:
    |delta| < 1 SE        a tie, do not trust either direction
    1 SE <= |delta| < 2   leaning one way, confirm with another seed or the leaderboard
    |delta| >= 2 SE       likely a real difference
The rows are resampled one by one: with few large groups (speakers, patients) the interval is too narrow.
Keep in mind that the best of many tried variants looks better than it is.
"""

from __future__ import annotations

import time

import numpy as np

from .config import targets
from .data import TargetEncoder
from .ensemble import Member
from .metrics import get_metric, score


def _check_saved_score(run: Member, metric: str, y, pred) -> None:
    """A custom metric must give the same score on the texts of oof.csv as it did during the run."""
    rows = run.oof["fold"].isin(run.state["folds"]).to_numpy()
    try:
        again = score(metric, y[rows], pred[rows], "custom")
    except Exception as exc:
        raise ValueError(f"{run.name}: metric '{metric}' fails on the texts read back from oof.csv "
                         f"({type(exc).__name__}: {exc}). Predict strings, or parse them in the metric") from exc
    if not np.isclose(again, run.info["cv"]):
        raise ValueError(f"{run.name}: the score from oof.csv ({again:.5f}) is not the recorded CV "
                         f"({run.info['cv']:.5f}). Either the metric changed since the run, or it treats the texts "
                         "read back from oof.csv differently: predict strings, or parse them in the metric")


def compare_runs(run_a: str, run_b: str, n_boot: int = 1000, seed: int = 0) -> dict:
    a, b = Member(run_a), Member(run_b)
    if a.state["task"] != b.state["task"] or a.state["metric"] != b.state["metric"]:
        raise ValueError("runs must share task and metric")
    if a.cfg["metric_direction"] != b.cfg["metric_direction"]:
        raise ValueError("the runs disagree on metric_direction")
    if a.info["folds_hash"] != b.info["folds_hash"]:
        print("warning: the runs used different folds, so OOF rows are not strictly comparable")
    task, metric = a.state["task"], a.state["metric"]
    m = get_metric(metric)
    if task == "segmentation":
        y = None
        pa, pb = a.oof["dice"].to_numpy(), b.oof["dice"].to_numpy()
        ok = ~np.isnan(pa) & ~np.isnan(pb)

        def fn(idx, p):
            return float(np.mean(p[idx]))
    elif task == "custom":  # texts as saved in oof.csv; rows of the folds that were run in both
        y = a.oof[targets(a.cfg)].to_numpy(object)
        pa, pb = a.oof[a.pred_cols].to_numpy(object), b.oof[b.pred_cols].to_numpy(object)
        if not np.array_equal(a.oof.iloc[:, 0].astype(str), b.oof.iloc[:, 0].astype(str)):
            raise ValueError("the runs have different training rows")
        ok = a.oof["fold"].isin(a.state["folds"]).to_numpy() & b.oof["fold"].isin(b.state["folds"]).to_numpy()
        for m_, p in ((a, pa), (b, pb)):
            _check_saved_score(m_, metric, y, p)

        def fn(idx, p):
            return score(metric, y[idx], p[idx], task)
    else:
        enc = TargetEncoder.from_state(a.state["target"])
        y = enc.transform(a.oof[targets(a.cfg)])
        pa, pb = a.oof[a.pred_cols].to_numpy(float), b.oof[b.pred_cols].to_numpy(float)
        ok = ~np.isnan(pa).any(1) & ~np.isnan(pb).any(1)
        thr = a.cfg["submission"]["threshold"]

        def fn(idx, p):
            return score(metric, y[idx], p[idx], task, threshold=thr)

    rows = np.flatnonzero(ok)
    sign = 1.0 if m.greater_is_better else -1.0
    start = time.perf_counter()
    base_a, base_b = fn(rows, pa), fn(rows, pb)
    expected = n_boot * (time.perf_counter() - start)
    if expected > 60:
        print(f"note: this metric needs about {expected / 60:.0f} min for {n_boot} resamples; lower --n-boot, "
              "or cache the per-row part of your metric (functools.cache)")
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idx = rng.choice(rows, size=len(rows), replace=True)
        try:
            deltas.append(sign * (fn(idx, pb) - fn(idx, pa)))
        except ValueError:  # a resample with one class only
            continue
    deltas = np.asarray(deltas)
    delta = sign * (base_b - base_a)
    se = float(deltas.std(ddof=1)) if len(deltas) > 1 else float("nan")
    z = abs(delta) / se if se > 0 else (float("inf") if delta else 0.0)
    verdict = "tie" if z < 1 else ("leaning, needs confirmation" if z < 2 else "likely real")
    better = b.name if delta > 0 else a.name
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    print(f"{a.name}: {metric} {base_a:.5f}")
    print(f"{b.name}: {metric} {base_b:.5f}")
    print(f"improvement of B over A: {delta:+.5f}  (SE {se:.5f}, 95% interval {lo:+.5f} .. {hi:+.5f})")
    print(f"B better in {100 * np.mean(deltas > 0):.1f}% of {len(deltas)} resamples -> {verdict}"
          + ("" if verdict == "tie" else f" ({better})"))
    return {"a": base_a, "b": base_b, "delta": delta, "se": se, "z": z, "verdict": verdict}
