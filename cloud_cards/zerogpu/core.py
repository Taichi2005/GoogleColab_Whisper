"""Bounded, upload-only audio processing for the KoeFlux ZeroGPU demo."""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 30
CHUNK_SECONDS = 15
GPU_DURATION_SECONDS = 30
GPU_SIZE = "large"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DOWNLOAD_TTL_SECONDS = 600
MODEL_ID = "ibm-granite/granite-speech-5.0-470m-turboctc"
MODEL_REVISION = "b8e0718e5b6d70b2e079add8a07c7689c95b89f1"
FORMATS = {".wav": {"WAV", "WAVEX", "RF64"}, ".flac": {"FLAC"}, ".mp3": {"MP3", "MPEG"}}


class UserInputError(ValueError):
    """Public-safe error text. No filenames or audio contents."""


def load_upload(upload: str | os.PathLike, upload_root: Path) -> np.ndarray:
    """Only decode local files in Gradio's isolated upload/cache root."""
    if not isinstance(upload, (str, os.PathLike)) or not upload:
        raise UserInputError("音声ファイルを1つ選択してください。")
    raw = os.fspath(upload)
    if not isinstance(raw, str) or "://" in raw or "\x00" in raw:
        raise UserInputError("URLではなく音声ファイルをアップロードしてください。")
    try:
        selected = Path(raw)
        if selected.is_symlink() or not selected.is_absolute():
            raise UserInputError("アップロードファイルだけを処理できます。")
        path = selected.resolve(strict=True)
        if not path.is_relative_to(upload_root.resolve(strict=True)) or not path.is_file():
            raise UserInputError("アップロードファイルだけを処理できます。")
        extension = path.suffix.lower()
        if extension not in FORMATS:
            raise UserInputError("WAV、FLAC、MP3のみ対応しています。")
        if not 0 < path.stat().st_size <= MAX_UPLOAD_BYTES:
            raise UserInputError("ファイルサイズは20 MiB以下にしてください。")
        with sf.SoundFile(path, mode="r") as audio:
            sr = int(audio.samplerate)
            channels = int(audio.channels)
            if audio.format not in FORMATS[extension] or not 8_000 <= sr <= 96_000 or channels not in (1, 2):
                raise UserInputError("対応音声形式・サンプリング周波数・チャンネル数を確認してください。")
            if not 0 < audio.frames <= MAX_AUDIO_SECONDS * sr:
                raise UserInputError("音声の長さは30秒以下にしてください。")
            data = audio.read(frames=MAX_AUDIO_SECONDS * sr + 1, dtype="float32", always_2d=True)
        if not 0 < len(data) <= MAX_AUDIO_SECONDS * sr or not np.isfinite(data).all():
            raise UserInputError("有効な30秒以下の音声を選択してください。")
        mono = np.mean(data, axis=1, dtype=np.float32)
        if sr != SAMPLE_RATE:
            divisor = math.gcd(sr, SAMPLE_RATE)
            mono = resample_poly(mono, SAMPLE_RATE // divisor, sr // divisor)
        mono = np.ascontiguousarray(mono[:MAX_AUDIO_SECONDS*SAMPLE_RATE], dtype=np.float32)
        if len(mono) < SAMPLE_RATE // 10:
            raise UserInputError("0.1秒以上の音声を選択してください。")
        return mono
    except UserInputError:
        raise
    except (OSError, RuntimeError, ValueError, TypeError, OverflowError):
        raise UserInputError("音声を読み込めません。対応する音声ファイルに変換してください。") from None


def transcribe_on_cuda(audio, model, processor, torch):
    """Must execute only inside an allocated ZeroGPU worker."""
    if not torch.cuda.is_available():
        raise RuntimeError("GPU not allocated; no CPU fallback.")
    parameter = next(model.parameters())
    if model.device.type != "cuda" or parameter.device.type != "cuda":
        raise RuntimeError("Model not allocated on CUDA; no CPU fallback.")
    if parameter.device.index != torch.cuda.current_device():
        raise RuntimeError("Model GPU index mismatch; no CPU fallback.")
    if model.dtype != torch.bfloat16 or parameter.dtype != torch.bfloat16:
        raise RuntimeError("Expected BF16 model weights.")
    # Materialize and check a real CUDA calculation within the decorated function.
    proof = torch.tensor([1, 2], device=model.device, dtype=torch.bfloat16).sum().item()
    if proof != 3:
        raise RuntimeError("CUDA execution probe failed.")
    if not isinstance(audio, np.ndarray) or audio.dtype != np.float32 or audio.ndim != 1:
        raise ValueError("Invalid audio array.")
    if len(audio) < SAMPLE_RATE // 10 or len(audio) > MAX_AUDIO_SECONDS*SAMPLE_RATE or not np.isfinite(audio).all():
        raise ValueError("Audio outside limits.")
    result = []
    step = CHUNK_SECONDS * SAMPLE_RATE
    with torch.inference_mode():
        for start in range(0, len(audio), step):
            clip = np.ascontiguousarray(audio[start:start+step], dtype=np.float32)
            # Avoid front-end failures for tiny tails: pad with silence, never invent timestamps.
            if len(clip) < SAMPLE_RATE // 10:
                clip = np.pad(clip, (0, SAMPLE_RATE//10-len(clip)))
            inputs = processor([clip], sampling_rate=SAMPLE_RATE, device=model.device)
            inputs.to(model.device, dtype=model.dtype)
            generated = model.generate(**inputs)
            if generated.device.type != "cuda":
                raise RuntimeError("Generation did not stay on CUDA; no fallback.")
            text = processor.batch_decode(generated.cpu(), skip_special_tokens=True)[0].strip()
            if text:
                result.append((start, min(start+step,len(audio)), text))
    torch.cuda.synchronize()
    return result


def _stamp(ms: int, separator: str = ".") -> str:
    hours, residue = divmod(ms, 3_600_000)
    minutes, residue = divmod(residue, 60_000)
    seconds, millis = divmod(residue, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{millis:03}"


def make_download(segments: list, sample_count: int, result_root: Path,
                  ttl: int = DOWNLOAD_TTL_SECONDS) -> tuple[str, str]:
    """Write a unique ZIP with coarse source clip intervals; no identifying metadata."""
    if not isinstance(segments, list) or not 0 < sample_count <= MAX_AUDIO_SECONDS*SAMPLE_RATE:
        raise ValueError("Invalid recognition result.")
    last = 0
    texts, timed, srt = [], [], []
    omitted = 0
    for item in segments:
        if not isinstance(item, (tuple,list)) or len(item) != 3:
            raise ValueError("Invalid segment.")
        start, end, text = item
        if type(start) is not int or type(end) is not int or not isinstance(text,str):
            raise ValueError("Invalid segment fields.")
        if not last <= start < end <= sample_count or start % (CHUNK_SECONDS*SAMPLE_RATE) or end != min(start+CHUNK_SECONDS*SAMPLE_RATE,sample_count):
            raise ValueError("Invalid or invented clip interval.")
        last=end
        words=text.strip()
        if not words:
            continue
        texts.append(words)
        a, b=round(start*1000/SAMPLE_RATE),round(end*1000/SAMPLE_RATE)
        if b <= a:
            omitted += 1
            continue
        timed.append(f"[{_stamp(a)} - {_stamp(b)}] {words}")
        srt.append(f"{len(srt)+1}\n{_stamp(a, ',')} --> {_stamp(b, ',')}\n{words}")
    body="\n".join(texts)
    metadata=dict(model_id=MODEL_ID, model_revision=MODEL_REVISION,
                  backend="ZeroGPU / CUDA / BF16", requested_gpu_size=GPU_SIZE,
                  gpu_request_limit_seconds=GPU_DURATION_SECONDS,
                  audio_duration_seconds=sample_count/SAMPLE_RATE,
                  sample_rate=SAMPLE_RATE, clip_seconds=CHUNK_SECONDS,
                  timestamp_kind="coarse_audio_clip_boundaries",
                  omitted_submillisecond_cues=omitted)
    root = result_root.resolve(strict=True)
    with tempfile.NamedTemporaryFile(dir=root,prefix="transcript-",suffix=".zip",delete=False) as f:
        path=Path(f.name)
    try:
        with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("transcript.txt", body+("\n" if body else ""))
            z.writestr("timed.txt", "\n".join(timed)+("\n" if timed else ""))
            z.writestr("subtitles.srt", "\n\n".join(srt)+("\n\n" if srt else ""))
            z.writestr("run.json", json.dumps(metadata, ensure_ascii=False, indent=2)+"\n")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    # Gradio copies returned paths into its own cache, separately time-limited.
    def cleanup():
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    timer = threading.Timer(ttl, cleanup)
    timer.daemon = True
    timer.start()
    return body, str(path)


def process_request(upload, consent, upload_root, result_root, gpu_function):
    if consent is not True:
        raise UserInputError("非機密音声の送信に同意してください。")
    audio = load_upload(upload, upload_root)  # validation before quota reservation
    segments = gpu_function(audio)
    return make_download(segments, len(audio), result_root)
