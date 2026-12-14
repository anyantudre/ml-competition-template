"""Small helpers shared by every pipeline: logging, seeding, hashing, json and timing."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

LOG = logging.getLogger("mlt")


def setup_logging(level: str = "INFO") -> None:
    if LOG.handlers:  # already configured; keep the current level (tune lowers it)
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
    LOG.addHandler(handler)
    LOG.setLevel(level)
    LOG.propagate = False


def seed_everything(seed: int) -> None:
    """Seed python, numpy and, when it is already imported, torch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if "torch" in sys.modules:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def file_hash(path: str | Path, n: int = 10) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def array_hash(values, n: int = 10) -> str:
    return hashlib.md5(np.ascontiguousarray(values).tobytes()).hexdigest()[:n]


def git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10
        )
        if out.returncode != 0:
            return None
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


def write_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def read_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


@contextmanager
def timer(label: str):
    start = time.perf_counter()
    yield
    LOG.info("%s took %.1fs", label, time.perf_counter() - start)


def load_object(spec: str, what: str = "entry"):
    """Import `module:name` or `folder/file.py:name`, looking first in the folder mlt runs from."""
    root = Path.cwd()
    module, _, name = str(spec).rpartition(":")
    if module.endswith(".py"):
        file = (root / module.replace("\\", "/")).resolve()
        if not file.is_relative_to(root.resolve()):
            raise ValueError(f"{what} '{spec}': the file must be inside the folder you run mlt from ({root})")
        module = ".".join(file.relative_to(root.resolve()).with_suffix("").parts)
    if not module or module.startswith(".") or not name.isidentifier():
        raise ValueError(f"{what} must look like module:name, for example solution:Model (got '{spec}')")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if module not in sys.modules:
        importlib.invalidate_caches()
    local = root.joinpath(*module.split(".")).with_suffix(".py")
    clash = f"{what} '{spec}': another Python module is also called '{module.split('.')[0]}': rename yours"
    try:
        found = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if not exc.name or not f"{module}.".startswith(f"{exc.name}."):
            raise  # the module exists but one of its own imports is missing
        raise ImportError(clash if local.exists() and local.resolve().name == local.name else
                          f"{what} '{spec}': no module '{module}' in {root} (run mlt from the project folder; write "
                          "folder.file:name, and no dot inside a folder name)") from exc
    origin = getattr(found, "__file__", None)
    if local.exists() and (not origin or Path(origin).resolve() != local.resolve()):
        raise ImportError(clash)
    if not hasattr(found, name):
        raise ValueError(f"{what} '{spec}': {origin or module} has no '{name}'")
    return getattr(found, name)


def get_device(preference: str = "auto"):
    import torch

    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def require(module: str, extra: str):
    """Import an optional dependency or explain which extra installs it."""
    try:
        return __import__(module)
    except ImportError as exc:  # pragma: no cover - message only
        raise ImportError(
            f"'{module}' is needed for this step. Install it with: uv pip install -e '.[{extra}]'"
        ) from exc
