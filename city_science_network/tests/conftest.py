"""Test setup: study paths and shared fixtures."""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT), str(_REPO_ROOT.parent / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import copy

import pytest


@pytest.fixture(autouse=True)
def _restore_pipeline_column_sets():
    """Restores the pipeline's keep-sets, which a run extends, after every test."""
    mod = sys.modules.get("studytools.pipeline")
    if mod is None:
        yield
        return
    saved = {k: copy.copy(v) for k, v in vars(mod).items() if (k.endswith("_KEEP_COLUMNS") or k == "_RATE_COLUMNS") and isinstance(v, (set, dict))}
    yield
    for k, v in saved.items():
        cur = getattr(mod, k)
        cur.clear()
        cur.update(v)


def patch_everywhere(monkeypatch, package, name, value):
    """Replace ``name`` in a split package (``studytools.pipeline``) and in every submodule that has it, so that callers in any submodule see the replacement."""
    hit = False
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and (mod_name == package.__name__ or mod_name.startswith(package.__name__ + ".")) and hasattr(mod, name):
            monkeypatch.setattr(mod, name, value)
            hit = True
    assert hit, name
