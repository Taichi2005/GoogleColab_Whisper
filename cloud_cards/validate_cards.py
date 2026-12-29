"""Offline source and regression validation for KoeFlux Cloud Cards.

No provider registration, GPU allocation, API request or model download is part
of this validator. Tests use local synthetic media and mocked providers.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TESTS = [
    "tests/test_core.py",
    "kaggle/tests/test_kaggle_card.py",
    "modal/test_modal_batch.py",
    "zerogpu/test_core.py",
    "api/test_cloud_asr_api.py",
    "portable/tests/test_portable.py",
]


def check_sources() -> None:
    py_files = sorted(ROOT.rglob("*.py"))
    nb_files = sorted(ROOT.rglob("*.ipynb"))
    for path in py_files:
        if any(part.startswith(".") or part in {"__pycache__", "venv"} for part in path.relative_to(ROOT).parts):
            continue
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    try:
        import nbformat
    except ImportError as exc:
        raise RuntimeError("Install the offline QA dependencies (requirements-dev.txt).") from exc
    for path in nb_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        nb = nbformat.reads(json.dumps(data), as_version=4)
        nbformat.validate(nb)
        for index, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                if cell.outputs or cell.execution_count is not None:
                    raise ValueError(f"Stored execution output: {path}:{index}")
                compile(cell.source, f"{path}:{index}", "exec")
    print(f"Static compile: {len(py_files)} Python files; {len(nb_files)} notebooks validated.", flush=True)


def run_tests() -> None:
    # Fail closed on accidental credential/network access; tests inject mock clients.
    env = {k: v for k, v in os.environ.items()
           if not re.search(r"(token|secret|password|credential|api.?key|access.?key|authorization|modal.?token)", k, re.I)}
    env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    for rel in TESTS:
        path = ROOT / rel
        if not path.is_file():
            raise FileNotFoundError(rel)
        print(); print(f"=== {rel} ===", flush=True)
        subprocess.run([sys.executable, str(path)], cwd=path.parent, env=env, check=True, timeout=180)
    print(); print("All six offline regression suites completed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static-only", action="store_true", help="Compile sources and validate notebook schemas only")
    args = parser.parse_args()
    check_sources()
    if not args.static_only:
        run_tests()
