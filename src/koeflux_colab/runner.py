"""Maintained KoeFlux orchestration; package installation belongs only to launcher."""
import gc
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from .asr import ASR_PRESETS, EXPANDED_BACKENDS, _haas_settings, _validate_expanded, load_engine, transcribe_media, torch
from .sources import discover_jobs, materialize_job, validate_io_config, safe_job_title
from .outputs import output_paths, gemini_output_path, save_outputs, open_gemini_client, run_gemini

RUN_JST = timezone(timedelta(hours=9))

def _run_time():
    return datetime.now(RUN_JST).strftime("%Y-%m-%d %H:%M:%S JST")

def _media_duration(path):
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-show_entries", "format=duration",
                            "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                           capture_output=True, text=True, timeout=30, check=True)
        value = float(p.stdout.strip())
        return value if value > 0 else None
    except Exception:
        return None

def _elapsed_fmt(seconds):
    seconds = max(0, int(seconds))
    h, s = divmod(seconds, 3600)
    m, s = divmod(s, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def _validate_run_config(config):
    validate_io_config(config)
    if config["input_mode"] not in {"drive_all","drive_single","url_single","url_playlist"}:
        raise ValueError("入力モードを確認してください。")
    if config["output_format"] not in {"txt","srt","both","timed_txt","all"}:
        raise ValueError("出力形式を確認してください。")
    if not str(config["input_dir"]).strip() or not str(config["output_dir"]).strip():
        raise ValueError("入力と出力フォルダを指定してください。")
    if Path(config["input_dir"]).resolve() == Path(config["output_dir"]).resolve():
        raise ValueError("入力と出力フォルダは分けてください。")
    if config.get("gemini_enabled") and Path(config["gemini_dir"]).resolve() in (Path(config["input_dir"]).resolve(),Path(config["output_dir"]).resolve()):
        raise ValueError("Gemini出力フォルダは入力・文字起こし出力と分けてください。")
    if config["input_mode"].startswith("url_") and not config.get("authorized_url"):
        raise ValueError("許可された動画・音声であることを確認してチェックを入れてください。")
    _validate_expanded(config)
    config["need_timestamps"] = config["output_format"] in {"srt","both","timed_txt","all"} or (
        config.get("gemini_enabled") and config.get("gemini_mode") in {"translate", "translate_srt"})
    return config

def run_unified(config, install=False, *, gemini_key=None):
    config = _validate_run_config(dict(config))
    if install:
        raise RuntimeError("Dependencies must be prepared by koeflux_colab.launcher.launch; direct pip installation is disabled.")
    if config["input_mode"].startswith("drive_"):
        Path(config["input_dir"]).mkdir(parents=True, exist_ok=True)
    Path(config["output_dir"]).mkdir(parents=True, exist_ok=True)
    if config.get("gemini_enabled"):
        Path(config["gemini_dir"]).mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    print(f"[{_run_time()}] 入力確認")
    jobs = discover_jobs(config)
    total = len(jobs)
    print(f"対象: {total} 件 | モデル: {config['model_preset']} | 言語: {config['language']}")
    stats = {"completed": 0, "skipped": 0, "failed": 0, "gemini_failed": 0}
    if not jobs:
        print("対象ファイルがありません。入力フォルダへ音声・動画を入れてください。")
        return stats
    engine = None
    gemini = None
    gemini_error = None
    model_error = None
    try:
        for i, job in enumerate(jobs, 1):
            title = safe_job_title(job)
            try:
                paths = output_paths(job, config)
                gemini_path = gemini_output_path(job, config)
                if not config.get("overwrite") and all(p.is_file() for p in paths.values()) and (gemini_path is None or gemini_path.is_file()):
                    print(f"[{i}/{total}] スキップ（保存済み）: {title}")
                    stats["skipped"] += 1
                    continue
                print(f"\n[{_run_time()}] [{i}/{total}] {title}")
                if model_error is not None:
                    raise RuntimeError("共通モデル準備に失敗済みです。設定を見直して再実行してください。")
                with tempfile.TemporaryDirectory(prefix="unified_asr_") as work:
                    media = materialize_job(job, Path(work), config)
                    if engine is None:
                        started = time.monotonic()
                        try:
                            engine = load_engine(config)
                        except Exception as exc:
                            model_error = type(exc).__name__
                            raise
                        print(f"モデル準備: {time.monotonic()-started:.2f} 秒")
                    duration = _media_duration(media)
                    process_start = time.monotonic()
                    last = [-1.0]
                    def progress(seconds):
                        seconds = max(0.0, float(seconds))
                        if seconds == last[0]:
                            return
                        last[0] = seconds
                        if duration:
                            fraction = min(1.0, seconds / duration)
                            elapsed = time.monotonic() - process_start
                            eta = elapsed*(1-fraction)/fraction if fraction > 0 else 0
                            print(f"    {'█'*int(fraction*20)}{'░'*(20-int(fraction*20))} {fraction:5.1%} | {seconds:.1f}/{duration:.1f}秒 | 残り目安 {_elapsed_fmt(eta)}")
                        else:
                            print(f"    {seconds:.1f} 秒処理済")
                    result = transcribe_media(media, engine, config, progress)
                    outputs = save_outputs(job, result, config)
                    print(f"  ✅ {time.monotonic()-process_start:.2f}秒 | " + " / ".join(p.name for p in outputs.values()))
                    for warning in result.get("warnings", []):
                        print("  ⚠️", warning)
                    stats["completed"] += 1
                    if gemini_path is not None and (config.get("overwrite") or not gemini_path.is_file()):
                        try:
                            if gemini is None and gemini_error is None:
                                try:
                                    if not gemini_key:
                                        raise RuntimeError("Gemini API key unavailable.")
                                    gemini = open_gemini_client(api_key=gemini_key)
                                except Exception as exc:
                                    gemini_error = type(exc).__name__
                            if gemini_error:
                                raise RuntimeError("Gemini Secret接続に失敗しました: " + gemini_error)
                            path = run_gemini(job, result, config, outputs, client=gemini)
                            if path:
                                print("  ✅ Gemini:", Path(path).name)
                        except Exception as exc:
                            stats["gemini_failed"] += 1
                            # Do not print provider exception contents (possibly credentials/URLs).
                            print(f"  ⚠️ Gemini処理失敗 ({type(exc).__name__})。文字起こし結果は保存済みです。")
            except Exception as exc:
                stats["failed"] += 1
                # URL downloader exceptions may include a signed URL; avoid displaying it.
                if job.get("kind") == "url":
                    print(f"  ❌ {type(exc).__name__}: URL処理に失敗しました。URL、公開範囲、配信元の制限を確認してください。")
                else:
                    print(f"  ❌ {type(exc).__name__}: {exc}")
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    gc.collect()
                    torch.cuda.empty_cache()
                    print("    バッチ秒数を短くするか、Nanoモデルへの変更を検討してください。")
                # If engine loading failed, retrying every file may waste resources.
                if model_error is not None:
                    print("モデル準備エラー、未処理項目の再試行は行いません。")
    finally:
        if engine is not None and callable(engine.get("close")):
            try: engine["close"]()
            except Exception as exc: print("ASR worker cleanup warning:",type(exc).__name__)
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if gemini is not None and hasattr(gemini, "close"):
            gemini.close()
    print(f"\n[{_run_time()}] 完了 | 成功 {stats['completed']} / スキップ {stats['skipped']} / 失敗 {stats['failed']} / Gemini失敗 {stats['gemini_failed']} | 合計 {_elapsed_fmt(time.monotonic()-start)}")
    return stats
