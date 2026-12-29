"""Private ephemeral batch ASR on Modal; plan is offline and default."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

MODAL_VERSION = "1.7.0"
MIB = 1024 * 1024
MAX_FILE = 64 * MIB
MAX_BATCH = 128 * MIB
MAX_FILES = 8
MAX_OUTPUT = 32 * MIB
MAX_MEDIA_SECONDS = 3600
MAX_BATCH_MEDIA_SECONDS = 7200
PCM_BYTES_PER_SECOND = 32000
LOCAL_DEMUXERS = "wav,mp3,flac,aac,ogg,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,asf,aiff,mpeg,mpegts"
SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".webm", ".mp4", ".mkv", ".mov", ".wma"}
OUTPUT_SUFFIXES = {".txt", ".srt", ".json", ".vtt"}
GPU_RATE = {"L4": 0.000206, "T4": 0.000150}
CPU_RATE = 0.0000131
MEM_RATE = 0.00000222
CORES = 2
MEM_MIB = 8192
IDLE_SECONDS = 2
STARTUP_SECONDS = 300
DEFAULT_MODEL = "haas-ja-v1.5"


def estimate(gpu: str, timeout: int) -> dict:
    """Illustrative compute at requested CPU/RAM, not an enforceable cap."""
    hourly = (GPU_RATE[gpu] + CORES * CPU_RATE + MEM_MIB / 1024 * MEM_RATE) * 3600
    return {"gpu": gpu, "estimated_hourly_usd": round(hourly, 5),
            "illustrative_compute_usd": round(hourly * (timeout + STARTUP_SECONDS + IDLE_SECONDS) / 3600, 5),
            "considered_seconds": timeout + STARTUP_SECONDS + IDLE_SECONDS,
            "warning": "Estimate only: includes configured startup/execution/idle seconds; excludes image build, additional overhead, usage above requested resources, egress, platform retries/preemption, regional rates and other workspace spend."}


def inspect_inputs(paths: list[str]) -> list[dict]:
    if not 1 <= len(paths) <= MAX_FILES:
        raise ValueError(f"Choose 1–{MAX_FILES} explicit local files.")
    entries = []
    seen = set()
    total = 0
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_symlink() or not path.is_file():
            raise ValueError("Input must be a regular, non-symlink local file.")
        path = path.resolve(strict=True)
        if path in seen:
            raise ValueError("Duplicate input file.")
        seen.add(path)
        suffix = path.suffix.lower()
        if suffix not in SUFFIXES:
            raise ValueError(f"Unsupported media extension: {suffix!r}")
        stat = path.stat()
        if not 1 <= stat.st_size <= MAX_FILE:
            raise ValueError("Each input must be 1 byte–64 MiB.")
        total += stat.st_size
        if total > MAX_BATCH:
            raise ValueError("Combined input must not exceed 128 MiB.")
        entries.append({"path": path, "suffix": suffix, "size": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns})
    return entries


def read_payload(entries: list[dict]) -> list[tuple[str, bytes]]:
    result = []
    for entry in entries:
        path = entry["path"]
        before = path.stat()
        if path.is_symlink() or (before.st_size, before.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
            raise ValueError("Input was changed since validation.")
        with path.open("rb") as stream:
            data = stream.read(MAX_FILE + 1)
        after = path.stat()
        if len(data) != entry["size"] or (after.st_size, after.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
            raise ValueError("Input changed during read.")
        result.append((entry["suffix"], data))
    return result


def validate_gpu(gpu: str) -> None:
    """Fail closed on provider GPU name mismatch before model downloads."""
    if gpu not in GPU_RATE:
        raise ValueError("Unsupported GPU")
    result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                            check=True, capture_output=True, text=True, timeout=15)
    names = result.stdout.strip().splitlines()
    if len(names) != 1 or re.fullmatch(r"(?:NVIDIA |Tesla )?" + gpu, names[0].strip(), re.I) is None:
        raise RuntimeError("Requested actual GPU unavailable; no CPU/GPU substitution.")


def safe_name(name: str) -> str:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,119}", name):
        raise ValueError("Unsafe returned artifact name.")
    if name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        raise ValueError("Unsafe device filename.")
    if Path(name).suffix.lower() not in OUTPUT_SUFFIXES:
        raise ValueError("Unexpected returned artifact extension.")
    return name


def validate_config(model: str, language: str) -> None:
    allowed = {
        "haas-ja-v1.5": {"ja"},
        "granite-turboctc": {"ja", "auto", "en", "fr", "de", "es", "pt", "it"},
        "cohere2": {"ja", "auto", "en", "fr", "de", "it", "es", "pt", "el", "nl", "pl", "zh", "ko", "vi", "ar"},
    }
    if model == "whisper-large-v3-turbo":
        if language == "auto" or re.fullmatch(r"[a-z]{2}", language):
            return
    elif language in allowed.get(model, set()):
        return
    raise ValueError("Unsupported model/language combination; choose a documented language.")


def bounded_media_duration(path: Path, seconds: float) -> float:
    """Count actual decoded 16kHz mono samples, without writing PCM to disk."""
    cap_bytes = int(seconds * PCM_BYTES_PER_SECOND)
    if cap_bytes <= 0:
        raise ValueError("Batch duration exceeds the limit.")
    command = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file,pipe", "-format_whitelist", LOCAL_DEMUXERS,
               "-i", str(path), "-map", "0:a:0", "-t", str(seconds + 1),
               "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        count = 0
        try:
            while True:
                block = proc.stdout.read(256 * 1024)
                if not block:
                    break
                count += len(block)
                if count > cap_bytes:
                    raise ValueError("Decoded audio exceeds the per-file or batch duration limit.")
            if proc.wait(timeout=10) != 0 or count <= 0 or count % 2:
                raise RuntimeError("Audio decode preflight failed.")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
    return count / PCM_BYTES_PER_SECOND


def collect_outputs(directory: Path, output_files: dict) -> dict[str, bytes]:
    root = directory.resolve()
    expected = {"txt": ".txt", "timed_txt": ".txt", "srt": ".srt", "json": ".json"}
    if type(output_files) is not dict or set(output_files) != set(expected):
        raise RuntimeError("Unexpected shared core output schema.")
    outputs = {}
    total = 0
    for kind, value in output_files.items():
        if not isinstance(value, (str, Path)):
            raise RuntimeError("Unexpected output path type.")
        path = Path(value)
        resolved = path.resolve(strict=True)
        if (not path.is_absolute() or not path.is_file() or path.is_symlink() or root not in resolved.parents
                or any(parent.is_symlink() for parent in path.parents if parent != root and root in parent.parents)):
            raise RuntimeError("Unexpected non-regular output from shared core.")
        name = safe_name(path.name)
        if path.suffix.lower() != expected[kind] or name.casefold() in {n.casefold() for n in outputs}:
            raise RuntimeError("Unexpected output format or duplicate artifact name.")
        size = path.stat().st_size
        total += size
        if total > MAX_OUTPUT:
            raise RuntimeError("Output exceeds batch transfer bound.")
        outputs[name] = path.read_bytes()
    return outputs


def remote_batch(payload: list[tuple[str, bytes]], gpu: str, model: str, language: str) -> list[dict]:
    """Runs only in the explicitly requested ephemeral Modal container."""
    if not 1 <= len(payload) <= MAX_FILES:
        raise ValueError("Invalid payload count")
    if any(suffix not in SUFFIXES or type(data) is not bytes or not 1 <= len(data) <= MAX_FILE
           for suffix, data in payload) or sum(len(data) for _, data in payload) > MAX_BATCH:
        raise ValueError("Invalid payload size or type")
    validate_config(model, language)
    validate_gpu(gpu)
    # All temporary model caches are container-local; no named Volume or secrets.
    os.environ["HF_HOME"] = "/tmp/koeflux-hf-cache"
    os.environ["KOEFLUX_CACHE_DIR"] = "/tmp/koeflux-model-cache"
    from koeflux_cloud.core import transcribe_file
    results = []
    total = 0
    media_seconds = 0.0
    for suffix, data in payload:
        try:
            with tempfile.TemporaryDirectory(prefix="koeflux-modal-") as tmp:
                stage = Path(tmp)
                source = stage / ("audio" + suffix)
                source.write_bytes(data)
                media_seconds += bounded_media_duration(source, min(MAX_MEDIA_SECONDS, MAX_BATCH_MEDIA_SECONDS - media_seconds))
                output = stage / "output"
                output.mkdir()
                metadata = transcribe_file(source, output, model_preset=model, language=language, device_index=0)
                if not isinstance(metadata, dict) or metadata.get("device") != "cuda:0":
                    raise RuntimeError("Shared core did not confirm CUDA inference.")
                files = collect_outputs(output, metadata.get("output_files"))
                total += sum(len(blob) for blob in files.values())
                if total > MAX_OUTPUT:
                    raise RuntimeError("Batch output transfer exceeds limit")
                results.append({"ok": True, "artifacts": files})
        except Exception as exc:
            # Do not return stack traces, paths, model cache contents, or audio/transcripts in logs.
            results.append({"ok": False, "error": type(exc).__name__})
    return results


def core_folder() -> Path:
    parent = Path(__file__).resolve().parent
    for candidate in (parent.parent / "koeflux_cloud", parent.parent.parent / "koeflux_cloud"):
        if (candidate / "core.py").is_file():
            return candidate
    raise RuntimeError("Shared koeflux_cloud package missing beside cloud_cards or at repository root.")


def invoke_modal(payload, gpu, model, language, timeout):
    if importlib.metadata.version("modal") != MODAL_VERSION:
        raise RuntimeError(f"Install modal=={MODAL_VERSION} in a local virtual environment first.")
    import modal
    core = core_folder()
    image = (modal.Image.debian_slim(python_version="3.12")
             .apt_install("ffmpeg", "git", "libsndfile1")
             .pip_install("torch==2.11.0", "torchaudio==2.11.0",
                          index_url="https://download.pytorch.org/whl/cu126")
             .pip_install(*REMOTE_REQUIREMENTS)
             .run_commands("python -m pip check"))
    # Only checked-in Python source files; never mount the repository root or home directory.
    package_files = sorted(core.glob("*.py"))
    if not {"core.py", "__init__.py"}.issubset({p.name for p in package_files}):
        raise RuntimeError("Shared core package is incomplete.")
    for path in package_files:
        if path.is_symlink() or path.resolve().parent != core.resolve():
            raise RuntimeError("Unexpected source symlink.")
        image = image.add_local_file(str(path), remote_path="/root/koeflux_cloud/" + path.name)
    app = modal.App("koeflux-private-batch")
    worker = app.function(image=image, gpu=gpu, cpu=CORES, memory=MEM_MIB, timeout=timeout,
                          startup_timeout=STARTUP_SECONDS, min_containers=0, max_containers=1,
                          scaledown_window=IDLE_SECONDS, retries=0, serialized=True)(remote_batch)
    # Same ephemeral lifecycle as modal run (not modal deploy); no persistent services.
    with app.run(detach=False):
        return worker.remote(payload, gpu, model, language)


def persist_results(output_dir: Path, entries: list[dict], results: list[dict], gpu: str, model: str, language: str) -> tuple[Path, int]:
    if type(results) is not list or len(results) != len(entries):
        raise ValueError("Malformed batch response.")
    validated = []
    total = 0
    for item in results:
        if type(item) is not dict or type(item.get("ok")) is not bool:
            raise ValueError("Malformed job response.")
        if not item["ok"]:
            validated.append(None)
            continue
        files = item.get("artifacts")
        if type(files) is not dict or not files:
            raise ValueError("Missing artifacts")
        names = set()
        for name, blob in files.items():
            safe_name(name)
            if name.casefold() in names or type(blob) is not bytes:
                raise ValueError("Unsafe/duplicate artifact")
            names.add(name.casefold())
            total += len(blob)
            if total > MAX_OUTPUT:
                raise ValueError("Returned artifact bytes exceed limit")
        validated.append(files)
    output_dir = output_dir.expanduser()
    if output_dir.is_symlink() or (output_dir.exists() and not output_dir.is_dir()):
        raise ValueError("Output directory must be a real directory.")
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / ("koeflux-modal-" + uuid.uuid4().hex)
    run_dir.mkdir(exist_ok=False)
    summary = {"gpu": gpu, "model_preset": model, "language": language, "jobs": []}
    failed = 0
    for index, (entry, artifacts, response) in enumerate(zip(entries, validated, results), 1):
        record = {"input_index": index, "input_name": entry["path"].name, "input_size": entry["size"], "ok": bool(artifacts)}
        if artifacts is None:
            failed += 1
            error = response.get("error", "Error")
            record["error"] = error if isinstance(error, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", error) else "Error"
        else:
            job_dir = run_dir / f"{index:03d}"
            job_dir.mkdir(exist_ok=False)
            record["files"] = []
            for name, blob in artifacts.items():
                target = job_dir / name
                with target.open("xb") as stream:
                    stream.write(blob)
                record["files"].append({"name": f"{index:03d}/{name}", "sha256": hashlib.sha256(blob).hexdigest()})
        summary["jobs"].append(record)
    with (run_dir / "batch-summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    return run_dir, failed


def cli(argv=None, invoke=invoke_modal) -> int:
    parser = argparse.ArgumentParser(description="KoeFlux Modal private batch transcription (offline plan by default)")
    parser.add_argument("--input", action="append", required=True, help="Local file; repeat to batch")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", choices=tuple(GPU_RATE), default="L4")
    parser.add_argument("--model", choices=MODEL_CHOICES, default=DEFAULT_MODEL)
    parser.add_argument("--language", default="ja", help="ja, auto, en, etc. according to model support")
    parser.add_argument("--timeout", type=int, default=600, help="Per-execution seconds (60–1800)")
    parser.add_argument("--execute", action="store_true", help="Start billable cloud GPU workload")
    parser.add_argument("--confirm-billing", action="store_true", help="I verified correct workspace, card, credits and net spend limit")
    parser.add_argument("--confirm-upload", action="store_true", help="I authorize transfer of these explicit audio files to Modal")
    args = parser.parse_args(argv)
    try:
        if not 60 <= args.timeout <= 1800:
            raise ValueError("Timeout must be 60–1800 seconds.")
        validate_config(args.model, args.language)
        entries = inspect_inputs(args.input)
        if args.output_dir.is_symlink() or (args.output_dir.exists() and not args.output_dir.is_dir()):
            raise ValueError("Output directory must be a real directory.")
        # Don't expose local path names or private audio in diagnostics.
        print(json.dumps({"mode": "execute" if args.execute else "offline_plan",
                          "files": len(entries), "bytes": sum(e["size"] for e in entries),
                          "model_preset": args.model, "language": args.language,
                          "estimate": estimate(args.gpu, args.timeout)}, indent=2))
        if not args.execute:
            print("No upload, no Modal import, no cloud run, no output directory creation.")
            return 0
        if not (args.confirm_billing and args.confirm_upload):
            raise ValueError("Cloud run requires --confirm-billing AND --confirm-upload after checking the correct workspace and net spend limit.")
        payload = read_payload(entries)
        try:
            results = invoke(payload, args.gpu, args.model, args.language, args.timeout)
        except Exception as exc:
            print(f"Cloud invocation failed ({type(exc).__name__}). Check the Modal dashboard and confirm the run stopped. No automatic retry.", file=sys.stderr)
            return 2
        run_dir, failed = persist_results(args.output_dir, entries, results, args.gpu, args.model, args.language)
        print(f"Saved {len(entries) - failed}/{len(entries)} job outputs in {run_dir.name}; failed={failed}")
        return int(failed > 0)
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {type(exc).__name__}. Check Modal dashboard/logs; no automatic retry.", file=sys.stderr)
        return 2


# Kept explicit so the local CLI needs no ASR dependencies. Updated with shared core lock.
MODEL_CHOICES = ("haas-ja-v1.5", "granite-turboctc", "whisper-large-v3-turbo", "cohere2")
REMOTE_REQUIREMENTS = ("numpy==2.5.5", "onnxruntime-gpu==1.26.0", "transformers==5.27.1", "huggingface-hub>=2.4,<3", "filelock>=3.16,<4", "soundfile>=0.13,<1", "sentencepiece>=0.2,<1")

if __name__ == "__main__":
    raise SystemExit(cli())
