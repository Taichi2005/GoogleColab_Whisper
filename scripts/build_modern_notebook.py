"""Build the self-contained modern KoeFlux Colab notebook.

No model, dependency, or cloud requests are made by the builder.
"""
from __future__ import annotations
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "koeflux_colab"
UI = ROOT / "src" / "koeflux_colab_ui"
DEST = ROOT / "notebooks" / "KoeFlux_ASR_Modern.ipynb"
PACKAGE_FILES = ("__init__.py", "asr.py", "sources.py", "outputs.py", "runner.py", "launcher.py", "worker.py")

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def bundle():
    content = {}
    for filename in PACKAGE_FILES:
        path = PACKAGE / filename
        blob = path.read_bytes()
        compile(blob.decode("utf-8"), str(path), "exec")
        content["koeflux_colab/" + filename] = blob
    fp = io.BytesIO()
    with zipfile.ZipFile(fp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, blob in sorted(content.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 29, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o100644 << 16)
            archive.writestr(info, blob)
    data = fp.getvalue()
    return data, {name: sha(blob) for name, blob in sorted(content.items())}

def cell(id, typ, source, colab_form=False):
    result = {"cell_type": typ, "id": id, "metadata": {"id": id},
              "source": source.rstrip("\n").splitlines(keepends=True)}
    if result["source"]:
        result["source"][-1] += "\n"
    if typ == "code":
        result["execution_count"] = None
        result["outputs"] = []
        if colab_form:
            result["metadata"]["cellView"] = "form"
    return result

BOOT = """#@title ① ソース準備（編集不要・パッケージのインストールなし）
import base64
import hashlib
import importlib
import io
from pathlib import Path
import sys
import tempfile
import zipfile

if sys.version_info < (3, 11):
    raise RuntimeError("Python 3.11以上を使用してください。")

# Notebook includes the exact versioned source; no project clone or pip is
# needed by this cell. Model weights are fetched only during actual runs.
_KOEFLUX_BUNDLE_SHA = __BUNDLE_SHA__
_KOEFLUX_FILE_SHA = __FILE_SHA__
_KOEFLUX_B64 = (
__B64__
)

def _koeflux_init():
    data = base64.b64decode(_KOEFLUX_B64, validate=True)
    if hashlib.sha256(data).hexdigest() != _KOEFLUX_BUNDLE_SHA:
        raise RuntimeError("KoeFlux source integrity check failed.")
    def valid_root(root):
        if not root or not isinstance(root, Path):
            return False
        return all((root / name).is_file() and
                   hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
                   for name, digest in _KOEFLUX_FILE_SHA.items())
    prev = globals().get("_KOEFLUX_ROOT")
    if valid_root(prev):
        root = prev
    else:
        if any(k == "koeflux_colab" or k.startswith("koeflux_colab.") for k in sys.modules):
            raise RuntimeError("別バージョンのKoeFluxが読み込み済みです。ランタイムを再起動してください。")
        root = Path(tempfile.mkdtemp(prefix="koeflux_colab_modern_"))
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
            if set(names) != set(_KOEFLUX_FILE_SHA) or len(names) != len(_KOEFLUX_FILE_SHA):
                raise RuntimeError("Unexpected embedded module list.")
            for name, expected in _KOEFLUX_FILE_SHA.items():
                blob = archive.read(name)
                if hashlib.sha256(blob).hexdigest() != expected:
                    raise RuntimeError("Embedded module checksum mismatch.")
                target = root / name
                if not target.resolve().is_relative_to(root.resolve()):
                    raise RuntimeError("Unexpected module path.")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(blob)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    return root

_KOEFLUX_ROOT = _koeflux_init()
from koeflux_colab.launcher import launch
if not Path(sys.modules["koeflux_colab.launcher"].__file__).resolve().is_relative_to(_KOEFLUX_ROOT.resolve()):
    raise RuntimeError("Unexpected KoeFlux module source. Restart the runtime.")
print("準備完了：KoeFlux Modern / source SHA-256 " + _KOEFLUX_BUNDLE_SHA[:12])
"""

RUN = """#@title 🚀 ③ 確認・文字起こし実行（編集不要）
from pathlib import Path

# Drive is mounted only when selected paths require it, never in Plan mode.
def _uses_drive(value):
    try:
        return Path(str(value)).expanduser().resolve().is_relative_to(Path("/content/drive").resolve())
    except (OSError, ValueError):
        return False

def _required_drive_paths(cfg):
    paths = [cfg.get("output_dir")]
    if str(cfg.get("input_mode","")).startswith("drive_"):
        paths.append(cfg.get("input_dir"))
    if cfg.get("gemini_enabled"):
        paths.append(cfg.get("gemini_dir"))
    if str(cfg.get("input_mode","")).startswith("url_") and cfg.get("preserve_downloads"):
        paths.append(cfg.get("download_dir"))
    return [p for p in paths if p and _uses_drive(p)]

def _run_modern(cfg, plan):
    if not isinstance(cfg, dict):
        raise ValueError("設定セル②を先に実行してください。")
    if plan:
        return launch(cfg, plan_only=True)
    # Dry plan validation occurs before any Drive mounting or key lookup.
    launch(cfg, plan_only=True)
    if _required_drive_paths(cfg) and not Path("/content/drive/MyDrive").is_dir():
        try:
            from google.colab import drive
        except ImportError as exc:
            raise RuntimeError("Google Driveのパスを使う場合はColabで実行してください。ローカルパスも選べます。") from exc
        drive.mount("/content/drive")
        if not Path("/content/drive/MyDrive").is_dir():
            raise RuntimeError("Driveをマウントできませんでした。")
    secret = None
    if cfg.get("gemini_enabled"):
        try:
            from google.colab import userdata
            secret = userdata.get("GEMINI_API_KEY")
        except Exception:
            print("Geminiキーを読み取れませんでした。生の文字起こしを優先します。")
    try:
        return launch(cfg, gemini_key=secret, plan_only=False)
    finally:
        secret = None

if not globals().get("form_validated") or globals().get("config") is None:
    raise RuntimeError("設定セル②を先に正常に実行してください。")
result = _run_modern(config, plan_only)
if isinstance(result, dict):
    count_keys = ("completed", "skipped", "failed", "gemini_failed")
    counts = {key: result[key] for key in count_keys if key in result}
    if counts:
        print("処理結果:", counts)
"""

def build():
    zipped, manifest = bundle()
    encoded = base64.b64encode(zipped).decode("ascii")
    b64lines = "\n".join("    " + repr(encoded[i:i+100]) for i in range(0, len(encoded), 100))
    boot = BOOT.replace("__BUNDLE_SHA__", repr(sha(zipped))).replace("__FILE_SHA__", repr(manifest)).replace("__B64__", b64lines)
    overview=(UI / "overview.md").read_text(encoding="utf-8")
    form=(UI / "form.py").read_text(encoding="utf-8")
    compile(boot, "setup", "exec")
    compile(form, "form", "exec")
    compile(RUN, "run", "exec")
    doc = {"cells": [
        cell("view-in-github", "markdown", '<a href="https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/KoeFlux_ASR_Modern.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>'),
        cell("overview-modern", "markdown", overview),
        cell("setup-modern", "code", boot, True),
        cell("settings-modern", "code", form, True),
        cell("run-modern", "code", RUN, True)],
        "metadata": {"colab":{"provenance":[],"private_outputs":True,"gpuType":"T4","include_colab_link":True},
                     "accelerator":"GPU","kernelspec":{"name":"python3","display_name":"Python 3"},
                     "language_info":{"name":"python"},
                     "koeflux":{"edition":"modern-colab-preview","bundle_sha256":sha(zipped),"source_manifest":manifest}},
        "nbformat":4,"nbformat_minor":5}
    DEST.parent.mkdir(parents=True,exist_ok=True)
    DEST.write_bytes((json.dumps(doc,ensure_ascii=False,indent=2)+"\n").encode("utf-8"))
    # Maintain an exact compatibility alias at the existing notebook URL.
    (DEST.parent / "Whisper_Cohere_Unified.ipynb").write_bytes(DEST.read_bytes())
    print("Built",DEST, "source SHA-256", sha(zipped), "notebook SHA-256",sha(DEST.read_bytes()))
if __name__ == "__main__":
    build()
