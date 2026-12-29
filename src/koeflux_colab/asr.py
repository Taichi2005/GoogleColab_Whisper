"""KoeFlux GPU unified ASR engines. Extracted from the verified Colab cell."""
# Unified ASR engines (Haas ONNX, Cohere Transcribe 2 and optional CTranslate2).
import gc
import math
import subprocess
import sys
import shutil
import tempfile
from pathlib import Path
import numpy as np
import torch

ASR_SAMPLE_RATE = 16000
HAAS_RELEASE = "e8764a8b01a3db66b1260eb43b424c3a3536828a"
HAAS_MODEL_ID = "third-intelligence/Haas-ja-v1.5-ONNX"
HAAS_MODEL_REVISION = "c456bae7792f550169e40c6141ce311f112795c7"
ASR_PRESETS = {
    "haas-ja-v1.5": ("haas", HAAS_MODEL_ID, HAAS_MODEL_REVISION),
    "haas-ja-v1.5-int8": ("haas", HAAS_MODEL_ID, HAAS_MODEL_REVISION),
    "cohere2": ("cohere", "CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201"),
    "cohere2-nano": ("cohere", "CohereLabs/cohere-transcribe-2.0-nano", None),
    "whisper-large-v3-turbo": ("whisper", "large-v3-turbo", None),
    "whisper-large-v3": ("whisper", "large-v3", None),
    "kotoba-whisper-v2.0": ("whisper", "kotoba-tech/kotoba-whisper-v2.0-faster", None),
}
COHERE_LANGUAGES = {"en","fr","de","it","es","pt","el","nl","pl","zh","ja","ko","vi","ar"}

def _native_bf16():
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        return torch.cuda.get_device_capability()[0] >= 8


import os
import tarfile
import threading

_HAAS_RUNNER_EXPORTS = {}
_HAAS_RUNNER_LOCK = threading.RLock()

def _offline():
    return os.environ.get("HF_HUB_OFFLINE","").strip().lower() in {"1","true","yes","on"}

def _child_env():
    # Public model/source downloads never need access tokens or private git credentials.
    env={k:v for k,v in os.environ.items() if not k.upper().startswith("GIT_") and
         k.upper() not in {"SSH_ASKPASS","SSH_ASKPASS_REQUIRE","SSH_AUTH_SOCK"} and not any(q in k.upper() for q in
            ("TOKEN","PASSWORD","SECRET","API_KEY","AUTHORIZATION","CREDENTIAL"))}
    env.update(GIT_TERMINAL_PROMPT="0",GIT_CONFIG_NOSYSTEM="1",GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_SYSTEM=os.devnull,GIT_CONFIG_COUNT="0",HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
    return env

def _git(args, *, capture=False):
    env=_child_env()
    if capture:
        return subprocess.check_output(["git",*args],text=True,env=env,timeout=60).strip()
    subprocess.run(["git",*args],check=True,env=env,timeout=180)

def _load_haas_runner(root):
    from filelock import FileLock
    if not shutil.which("git"):
        raise RuntimeError("Pinned Haas runner requires git.")
    with _HAAS_RUNNER_LOCK:
        cached=_HAAS_RUNNER_EXPORTS.get(os.getpid())
        if cached is not None:
            work,source,cls=cached
            if not Path(sys.modules["ondevice.onnx.run"].__file__).resolve().is_relative_to(source):
                raise RuntimeError("Haas runtime module location changed unexpectedly.")
            return cls
        if any(k=="ondevice" or k.startswith("ondevice.") for k in sys.modules):
            raise RuntimeError("Another ondevice runtime is already imported; use a fresh worker.")
        runner=root/"runners"/HAAS_RELEASE
        runner.parent.mkdir(parents=True,exist_ok=True)
        with FileLock(str(runner)+".lock",timeout=300):
            if not runner.is_dir():
                if _offline():
                    raise RuntimeError("Offline mode enabled but pinned Haas runner is not cached.")
                with tempfile.TemporaryDirectory(dir=runner.parent,prefix="fetch_") as tmp:
                    checkout=Path(tmp)/"source"
                    # Bare repo: no checkout filters, hooks or worktree source are executed.
                    _git(["init","--bare","-q",str(checkout)])
                    _git(["-C",str(checkout),"fetch","-q","--depth","1",
                          "https://github.com/third-intelligence/Haas-ASR.git",HAAS_RELEASE])
                    if _git(["-C",str(checkout),"rev-parse","FETCH_HEAD"],capture=True)!=HAAS_RELEASE:
                        raise RuntimeError("Haas runner checkout hash mismatch.")
                    _git(["-C",str(checkout),"update-ref","HEAD",HAAS_RELEASE])
                    checkout.rename(runner)
            if _git(["-C",str(runner),"rev-parse","HEAD"],capture=True)!=HAAS_RELEASE:
                raise RuntimeError("Cached Haas runner revision mismatch.")
            # Export only the tracked, immutable source at the exact checked commit.
            # Untracked files, stale bytecode, worktree edits or local source injections
            # in a supplied cache cannot be imported by the running worker.
            work=tempfile.TemporaryDirectory(prefix="koeflux_haas_")
            try:
                source=Path(work.name)/"source"
                source.mkdir()
                archive=Path(work.name)/"source.tar"
                _git(["-C",str(runner),"archive","--format=tar","--output",str(archive),
                      HAAS_RELEASE,"ondevice"])
                with tarfile.open(archive,"r:") as tar:
                    members=tar.getmembers()
                    for m in members:
                        target=(source/m.name).resolve()
                        if not target.is_relative_to(source.resolve()) or not (m.isdir() or m.isfile()):
                            raise RuntimeError("Unexpected path or link in pinned Haas runner archive.")
                    for m in members:
                        target=source/m.name
                        if m.isdir():
                            target.mkdir(parents=True,exist_ok=True)
                        else:
                            target.parent.mkdir(parents=True,exist_ok=True)
                            with tar.extractfile(m) as incoming, target.open("xb") as outgoing:
                                shutil.copyfileobj(incoming,outgoing)
                archive.unlink()
                source=source.resolve()
                sys.path.insert(0,str(source))
                from ondevice.onnx.run import OnnxTranscriber
                if not Path(sys.modules["ondevice.onnx.run"].__file__).resolve().is_relative_to(source):
                    raise RuntimeError("Haas import did not resolve to exported pinned source.")
                _HAAS_RUNNER_EXPORTS[os.getpid()]=(work,source,OnnxTranscriber)
                return OnnxTranscriber
            except BaseException:
                if "source" in locals() and str(source) in sys.path:
                    sys.path.remove(str(source))
                work.cleanup()
                raise

def _probe_cuda(precision="float16"):
    # Actual allocation and matrix operation on the current logical GPU; capability
    # claims alone do not validate its installed CUDA libraries or driver.
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA runtime unavailable; no automatic CPU fallback.")
    index = torch.cuda.current_device()
    if precision == "bfloat16" and not _native_bf16():
        raise RuntimeError("Native BF16 unavailable; T4 requires FP16 or FP32 depending on model.")
    dtype = getattr(torch, precision)
    with torch.cuda.device(index), torch.inference_mode():
        x = torch.ones((2,2), dtype=dtype, device=f"cuda:{index}")
        y = x @ x
        if y.device.type != "cuda" or y.device.index != index or y.dtype != dtype:
            raise RuntimeError("CUDA precision probe device/dtype mismatch; no fallback.")
        if not bool((y.detach().cpu() == 2).all().item()):
            raise RuntimeError("CUDA precision probe failed.")
    return index


def _verify_torch_model_device(model, device):
    expected = torch.cuda.current_device() if device == "cuda" else None
    params = list(model.parameters())
    if not params or any(p.device.type != device or (device == "cuda" and p.device.index != expected) for p in params):
        raise RuntimeError("ASR model parameter device mismatch; no fallback.")
    if any(b.device.type != device or (device == "cuda" and b.device.index != expected) for b in model.buffers()):
        raise RuntimeError("ASR model buffer device mismatch; no fallback.")


def _haas_settings(config):
    preset = config["model_preset"]
    is_int8 = preset == "haas-ja-v1.5-int8"
    dtype = "int8" if is_int8 else "float16"
    if str(config.get("language","ja")).strip().lower() != "ja":
        raise ValueError("Haas is Japanese-only. Select ja (not auto).")
    if config.get("precision","auto") not in {"auto", dtype}:
        raise ValueError(f"Selected Haas weights require auto or {dtype}. Choose another model preset to change weights.")
    if is_int8:
        if config.get("allow_cpu",False) is not True:
            raise ValueError("Haas INT8 is a CPU-only preset here. Explicitly enable allow_cpu.")
        return "cpu", dtype
    if not torch.cuda.is_available():
        raise RuntimeError("Haas FP16 requires a GPU runtime. For CPU, select the explicit Haas INT8 preset and enable allow_cpu.")
    return "cuda", dtype


def _load_haas(config):
    from huggingface_hub import snapshot_download
    import onnxruntime as ort
    provider, selected = _haas_settings(config)
    device_index = _probe_cuda("float16") if provider == "cuda" else None
    expected = "CUDAExecutionProvider" if provider == "cuda" else "CPUExecutionProvider"
    if provider == "cuda" and hasattr(ort,"preload_dlls"):
        ort.preload_dlls()
    if expected not in ort.get_available_providers():
        raise RuntimeError(f"Haas requires {expected}; ONNX Runtime offers {ort.get_available_providers()}. No automatic fallback.")
    root = Path("/content") / ".haas_asr"
    OnnxTranscriber = _load_haas_runner(root)
    cache = root / HAAS_RELEASE
    variant = "Haas-ja-v1.5-int8" if selected == "int8" else "Haas-ja-v1.5-fp16"
    required_files = ("config.json","decoder.bin","encoder.onnx","encoder_weights.bin",
                      "mel_window.f32","mel_filterbank.f32","vocab.json","tokenizer.json")
    snapshot_dir = Path(snapshot_download(repo_id=HAAS_MODEL_ID,revision=HAAS_MODEL_REVISION,
            allow_patterns=[f"{variant}/{name}" for name in required_files])) / variant
    missing = [name for name in required_files if not (snapshot_dir/name).is_file()]
    if missing:
        raise RuntimeError(f"Haas model download is incomplete: {missing}")
    # HF snapshots use symlinks to cache blobs. Recent ORT validates external ONNX
    # data against the graph's actual directory; use co-located real files instead.
    # Hardlinks safely reuse immutable pinned blobs without doubling disk use.
    model_dir = cache.parent / "models" / HAAS_MODEL_REVISION / variant
    model_dir.parent.mkdir(parents=True,exist_ok=True)
    if not model_dir.exists():
        with tempfile.TemporaryDirectory(dir=model_dir.parent,prefix="model_") as work:
            staged = Path(work) / variant
            staged.mkdir()
            for name in required_files:
                source = (snapshot_dir/name).resolve(strict=True)
                target = staged/name
                try:
                    target.hardlink_to(source)
                except OSError:
                    shutil.copy2(source,target)
            staged.rename(model_dir)
    for name in required_files:
        local = model_dir/name
        if (not local.is_file() or local.is_symlink() or
            local.resolve().parent != model_dir.resolve() or
            local.stat().st_size != (snapshot_dir/name).stat().st_size):
            raise RuntimeError(f"Haas materialized model file is invalid: {name}")
    model = OnnxTranscriber(model_dir,provider=provider,decoder_backend="native")
    if provider == "cuda":
        if getattr(model, "_enc_sess", None) is not None:
            raise RuntimeError("Haas encoder initialized before explicit device selection.")
        model.providers = [(expected, {"device_id": str(device_index)}), "CPUExecutionProvider"]
    session = model._get_encoder()
    session.disable_fallback()
    actual = session.get_providers()
    actual_index = session.get_provider_options().get(expected, {}).get("device_id") if provider == "cuda" else None
    if not actual or actual[0] != expected or (provider == "cuda" and str(actual_index) != str(device_index)):
        raise RuntimeError(f"Haas encoder actually loaded {actual}; expected {expected}. No automatic fallback.")
    warnings = ["Haas subtitles use approximate audio clip boundaries (quiet-point/VAD), not word alignment.",
                f"Haas ONNX {selected}; encoder={expected}; native decoder=CPU."]
    if config.get("beam_size",1) != 1:
        warnings.append("Haas uses its native decoder; beam_size is ignored.")
    return dict(model=model,backend="haas",model_id=HAAS_MODEL_ID+"/"+variant,
                model_preset=config["model_preset"],precision=selected,language="ja",
                device=provider,warnings=warnings,timestamp_kind="coarse_clip",
                model_revision=HAAS_MODEL_REVISION,runner_revision=HAAS_RELEASE,provider=expected)


def load_engine(config):
    preset = config["model_preset"]
    if preset not in ASR_PRESETS:
        raise ValueError(f"Unknown ASR preset: {preset}")
    backend, model_id, revision = ASR_PRESETS[preset]
    if backend in EXPANDED_BACKENDS:
        engine = _load_expanded(config,backend)
        print(f"ASR: {engine['model_id']} / {engine['device']} / {engine['precision']}")
        return engine
    if backend == "haas":
        engine = _load_haas(config)
        print(f"ASR: {engine['model_id']} / {engine['device']} / {engine['precision']}")
        return engine
    language = config.get("language", "ja").strip().lower()
    language = None if language == "auto" else language
    if not language is None and not (len(language) == 2 and language.isascii() and language.isalpha()):
        raise ValueError("Language must be auto or a two-letter language code.")
    if backend == "cohere" and language is not None and language not in COHERE_LANGUAGES:
        raise ValueError("Cohere supports these language codes: " + ", ".join(sorted(COHERE_LANGUAGES)))
    if preset == "kotoba-whisper-v2.0" and language != "ja":
        raise ValueError("Kotoba Whisper is Japanese-only. Select ja.")
    precision = config.get("precision", "auto")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and config.get("allow_cpu", False) is not True:
        raise RuntimeError("GPU not found. Select a GPU runtime or explicitly enable CPU.")
    warnings = []
    if backend == "cohere":
        from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
        if precision not in {"auto", "float16", "bfloat16", "float32"}:
            raise ValueError("INT8 options are available only with Whisper/CTranslate2.")
        if device == "cpu" and precision not in {"auto", "float32"}:
            raise ValueError("Cohere CPU supports auto/float32 in this notebook.")
        if device == "cuda" and precision == "bfloat16" and not _native_bf16():
            raise ValueError("Native BF16 is unavailable on this GPU; choose auto or float16.")
        selected = precision if precision != "auto" else (
            "float32" if device == "cpu" else "bfloat16" if _native_bf16() else "float16")
        if device == "cuda":
            _probe_cuda(selected)
        options = {"revision": revision, "trust_remote_code": False} if revision else {"trust_remote_code": False}
        processor = AutoProcessor.from_pretrained(model_id, **options)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=getattr(torch, selected), **options).to(device).eval()
        _verify_torch_model_device(model, device)
        if config.get("beam_size", 1) != 1:
            warnings.append("Cohere uses greedy decoding (beam 1) for timestamp alignment.")
        if config.get("use_vad_filter", False):
            from faster_whisper.vad import get_speech_timestamps
        engine = dict(processor=processor, model=model)
    else:
        import ctranslate2
        from faster_whisper import WhisperModel
        index = torch.cuda.current_device() if device == "cuda" else 0
        supported = ctranslate2.get_supported_compute_types(device, index)
        selected = ("int8_float16" if device == "cuda" else "int8") if precision == "auto" else precision
        if selected not in supported:
            raise ValueError(f"{selected} not supported by {device}; supported: {sorted(supported)}")
        if device == "cuda":
            _probe_cuda("bfloat16" if selected.endswith("bfloat16") else "float32" if selected in {"float32", "int8_float32", "int16"} else "float16")
        model = WhisperModel(model_id, device=device, device_index=index, compute_type=selected)
        actual_precision = model.model.compute_type
        allowed = {selected} if selected != "int8" else {"int8", "int8_float32", "int8_float16", "int8_bfloat16"}
        if model.model.device != device or actual_precision not in allowed or (device == "cuda" and list(model.model.device_index) != [index]):
            raise RuntimeError("CTranslate2 model device/compute type mismatch; no fallback.")
        if actual_precision != selected:
            # CT2 documents int8 as a family whose unquantized layers retain model dtype.
            warnings.append(f"CTranslate2 resolved {selected} to {actual_precision}.")
            selected = actual_precision
        engine = dict(model=model)
        if config.get("transcript_mode", "verbatim") == "clean":
            warnings.append("Clean/verbatim mode is native to Cohere; Whisper uses its normal transcript.")
    print(f"ASR: {model_id} / {device} / {selected}")
    engine.update(backend=backend, model_id=model_id, model_preset=preset, precision=selected,
                  language=language, device=device, warnings=warnings)
    return engine

def _asr_pcm_batches(media_path, batch_seconds):
    """Bound memory and preserve every sample, with low-energy (not VAD) cuts."""
    if not isinstance(batch_seconds, int) or not 10 <= batch_seconds <= 180:
        raise ValueError("batch_seconds must be 10-180.")
    size = ASR_SAMPLE_RATE * batch_seconds * 4
    with tempfile.TemporaryFile() as err:
        args = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", str(media_path), "-map", "0:a:0", "-vn", "-ac", "1",
                "-ar", str(ASR_SAMPLE_RATE), "-f", "f32le", "pipe:1"]
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=err) as proc:
            try:
                pending = b""
                while True:
                    raw = pending + proc.stdout.read(size - len(pending))
                    if not raw:
                        break
                    if len(raw) % 4:
                        raise RuntimeError("Invalid PCM size.")
                    audio = np.frombuffer(raw, dtype="<f4").copy()
                    pending = b""
                    if len(raw) == size:
                        window = ASR_SAMPLE_RATE // 10
                        span = audio[-5 * ASR_SAMPLE_RATE:]
                        energies = np.mean(span.reshape(-1, window)**2, axis=1)
                        cut = len(audio) - len(span) + int(np.argmin(energies)) * window + window // 2
                        pending = raw[cut * 4:]
                        audio = audio[:cut]
                    yield audio
                if proc.wait() != 0:
                    err.seek(0)
                    raise RuntimeError("FFmpeg: " + err.read(2000).decode("utf-8", errors="replace"))
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

def _asr_vad_ranges(audio, config, language):
    """Real Silero VAD. Keep timestamps on source timeline; merge short clips in auto mode."""
    if not config.get("use_vad_filter", False):
        return [(0, len(audio))]
    from faster_whisper.vad import get_speech_timestamps, VadOptions
    options = VadOptions(min_silence_duration_ms=int(config.get("vad_min_silence_duration_ms", 500)),
                         min_speech_duration_ms=0, speech_pad_ms=400)
    ranges = [(max(0, int(t["start"])), min(len(audio), int(t["end"])))
              for t in get_speech_timestamps(audio, vad_options=options, sampling_rate=ASR_SAMPLE_RATE)]
    ranges = [(a, b) for a, b in ranges if b > a]
    merged = []
    for a, b in ranges:
        if merged and (a <= merged[-1][1] or
                (language is None and (merged[-1][1]-merged[-1][0] < 4*ASR_SAMPLE_RATE or b-a < 4*ASR_SAMPLE_RATE))):
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a,b))
    return merged

def _asr_cjk(text):
    chars = [x for x in text if x.isalpha()]
    return bool(chars) and sum(("\u3040" <= x <= "\u30ff" or "\u3400" <= x <= "\u9fff")
                               for x in chars) >= len(chars)/2

def _asr_caption_segments(chunks, language, max_chars=42, max_seconds=6.0):
    """Convert alignment tokens/words into readable monotonic caption intervals."""
    current, result = [], []
    def body(items):
        words = [t.strip() for _,_,t in items if t.strip()]
        spaced = " ".join(words)
        return ("".join(words) if language in {"ja","zh"} or
                (language is None and _asr_cjk(spaced)) else spaced)
    def flush():
        if current:
            value = body(current)
            start = max(current[0][0], result[-1][1] if result else 0)
            end = max(t[1] for t in current)
            if value and end > start:
                result.append((start,end,value))
            current.clear()
    for s,e,t in chunks:
        if current and (len(body(current) + t) > max_chars or e-current[0][0] > max_seconds or s-current[-1][1] > .8):
            flush()
        current.append((s,e,t))
        if t.rstrip().endswith(("\u3002","\uff01","\uff1f","!","?",".")):
            flush()
    flush()
    return result

def transcribe_media(path, engine, config, progress=None):
    texts, segments, warnings, languages = [], [], list(engine.get("warnings", [])), set()
    offset = 0.0
    omitted = 0
    language = engine["language"]
    need_timestamps = config.get("need_timestamps", True)
    batch_seconds = int(config.get("batch_seconds", 60))
    vad_ms = int(config.get("vad_min_silence_duration_ms", 500))
    if not 10 <= batch_seconds <= 180:
        raise ValueError("batch_seconds must be 10-180.")
    if engine["backend"] == "haas":
        batch_seconds = min(30, batch_seconds)
    if not 100 <= vad_ms <= 2000:
        raise ValueError("VAD silence duration must be 100-2000 ms.")
    mode = config.get("transcript_mode", "verbatim")
    if mode not in {"verbatim", "clean"}:
        raise ValueError("Invalid transcript mode.")
    for audio in _asr_pcm_batches(path, batch_seconds):
        duration = len(audio)/ASR_SAMPLE_RATE
        if not duration:
            continue
        if engine.get("clip_transcribe") is not None:
            max_samples=int(engine.get("max_clip_seconds",30)*ASR_SAMPLE_RATE)
            min_samples=int(engine.get("min_clip_samples",320))
            for a,b in _asr_vad_ranges(audio,config,language):
                for x,y in _expanded_clip_ranges(audio,a,b,max_samples,min_samples):
                    clip=np.ascontiguousarray(audio[x:y],dtype=np.float32)
                    if len(clip)<min_samples:
                        warnings.append("Audio clip shorter than the selected backend minimum was omitted.")
                        continue
                    if not np.isfinite(clip).all():
                        raise ValueError("Audio contains non-finite samples.")
                    txt=engine["clip_transcribe"](clip,mode)
                    if not isinstance(txt,str):
                        raise TypeError("ASR backend must return text.")
                    txt=txt.strip()
                    if txt:
                        texts.append(txt)
                        if need_timestamps:
                            segments.append((offset+x/ASR_SAMPLE_RATE,offset+y/ASR_SAMPLE_RATE,txt))
        elif engine["backend"] == "haas":
            for a,b in _asr_vad_ranges(audio,config,language):
                clip = np.ascontiguousarray(audio[a:b],dtype=np.float32)
                # Upstream skips clips shorter than two mel hops; do not pretend they were recognized.
                hop = engine["model"].config["mel"]["hop"]
                if len(clip) < 2*hop:
                    warnings.append("Haas omitted an audio clip shorter than two mel hops.")
                    continue
                txt = engine["model"].transcribe(clip, mode="intended" if mode=="clean" else "verbatim",
                                                chunk_seconds=30.0).strip()
                if txt:
                    texts.append(txt)
                    if need_timestamps:
                        segments.append((offset+a/ASR_SAMPLE_RATE,offset+b/ASR_SAMPLE_RATE,txt))
        elif engine["backend"] == "cohere":
            processor, model = engine["processor"], engine["model"]
            for a,b in _asr_vad_ranges(audio, config, language):
                clip = audio[a:b]
                clip_duration = len(clip)/ASR_SAMPLE_RATE
                clip_offset = offset+a/ASR_SAMPLE_RATE
                if language is None and clip_duration < 4 and "Auto language detection on clips shorter than 4 seconds may be less accurate." not in warnings:
                    warnings.append("Auto language detection on clips shorter than 4 seconds may be less accurate.")
                inputs = processor.apply_transcription_request(clip, language=language,
                    transcript_mode=mode).to(model.device, dtype=model.dtype)
                with torch.inference_mode():
                    out = model.generate(**inputs, num_beams=1, return_alignment_logits=need_timestamps)
                    seq = out.sequences if hasattr(out, "sequences") else out
                    txt = processor.decode(seq, skip_special_tokens=True,
                                           audio_chunk_index=inputs["audio_chunk_index"])[0].strip()
                    if txt:
                        texts.append(txt)
                    if need_timestamps:
                        raw = processor.decode(seq, skip_special_tokens=True)
                        aligned = processor.align_word_timestamps(raw, out.alignment_logits,
                            inputs["attention_mask"], language=language,
                            audio_chunk_index=inputs["audio_chunk_index"])[0]
                        omitted += len(aligned.get("unaligned_words") or [])
                        if aligned.get("alignment_error"):
                            warnings.append("Some timestamps could not be aligned; TXT preserves the full transcript.")
                        chunks=[]
                        for token in aligned.get("chunks", []):
                            s,e=token["timestamp"]
                            if s is None or e is None or not math.isfinite(float(s)) or not math.isfinite(float(e)):
                                omitted += 1
                                continue
                            s,e=max(0,min(clip_duration,float(s))),max(0,min(clip_duration,float(e)))
                            if e>s:
                                chunks.append((clip_offset+s,clip_offset+e,token["text"]))
                            else:
                                omitted += 1
                        segments.extend(_asr_caption_segments(chunks, language))
                del inputs, out, seq
        else:
            beam=int(config.get("beam_size", 5))
            if not 1 <= beam <= 10:
                raise ValueError("beam_size must be 1-10.")
            kwargs=dict(language=language, beam_size=beam, vad_filter=config.get("use_vad_filter",False),
                        vad_parameters={"min_silence_duration_ms":vad_ms},
                        condition_on_previous_text=False)
            if engine["model_preset"] == "kotoba-whisper-v2.0":
                kwargs["chunk_length"]=15
            generated, info=engine["model"].transcribe(audio, **kwargs)
            if getattr(info,"language",None):
                languages.add(info.language)
            for seg in generated:
                txt=seg.text.strip()
                if txt:
                    texts.append(txt)
                    s,e=max(0,min(duration,float(seg.start))),max(0,min(duration,float(seg.end)))
                    if need_timestamps and e>s:
                        segments.append((offset+s,offset+e,txt))
        offset += duration
        if progress is not None:
            progress(offset)
    if offset == 0:
        raise RuntimeError("Empty audio stream.")
    if omitted:
        warnings.append(f"Unaligned/invalid timestamp elements: {omitted}.")
    if need_timestamps and texts and not segments:
        warnings.append("No valid timestamps; full transcript remains available.")
    return dict(text="\n".join(texts)+("\n" if texts else ""), segments=segments,
                language=language or (",".join(sorted(languages)) if languages else "auto (not reported)"),
                duration=offset, warnings=list(dict.fromkeys(warnings)),
                model_id=engine["model_id"], precision=engine["precision"],
                timestamp_kind=engine.get("timestamp_kind","word_aligned" if engine["backend"]=="cohere" else "model_segment"),
                model_revision=engine.get("model_revision"), runner_revision=engine.get("runner_revision"),
                provider=engine.get("provider"),
                **{k:engine[k] for k in ("model_sha256","license") if engine.get(k) is not None})


# speech.cpp adapters: immutable release and model assets, no shell installers.
import base64
import hashlib
import json
import os
import platform
import queue
import re
import subprocess
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

SPEECHCPP_VERSION = "0.20.3"
SPEECHCPP_ARCHIVES = {
    "cpu": ("linux-x64-cpu","db12102b1eda51fb257ff3e69117c6247299a7d5a5aaf323a35a2ec7097ae775"),
    "vulkan": ("linux-x64-vulkan","92a9fc634d4c8f45828c72e543c120dea6a6f520e882c7c68c8a7a719da95ba1"),
}
# Each entry pins the model catalog alias, repository, release commit prefix, GGUF type, file,
# exact byte count, full SHA256, and license. The verified binary catalog supplies full revision.
SPEECHCPP_MODELS = {
    "haas-ja-v1.5-q6k": (
        "haas-ja-v1.5","sakasegawa/Haas-ja-v1.5-GGUF","ddee7137f2df76c246607664c136d2a29aba30a2","q6_k","Haas-629M-ja-v1.5-Q6_K.gguf",
        536358176,"46d3563d5903d2fde20454fd3d61c630a9a45c5e682636fd55738da96c2dfca2","Apache-2.0"),
    "klab-asr-v1.0-f16": (
        "klab-asr-v1.0","sakasegawa/KLab-ASR-v1.0-GGUF","8b421977c614b64dc238abd8eaf24616eb0e92c2","f16","KLab-ASR-613M-v1.0-F16.gguf",
        1227035840,"aab1d2027f5e3c6fde8af5d955a2b4894b34abee53a93ff78831be71c594e9c1","CC-BY-NC-4.0"),
    "klab-asr-v1.0-q4k": (
        "klab-asr-v1.0","sakasegawa/KLab-ASR-v1.0-GGUF","8b421977c614b64dc238abd8eaf24616eb0e92c2","q4_k","KLab-ASR-613M-v1.0-Q4_K.gguf",
        346903552,"8442312fa210428e40bee0e3902a4cc1e8bbe7446288126e350f7b4c29deffa4","CC-BY-NC-4.0"),
    "kanaria-v1.0-q4k": (
        "kanaria-v1.0","sakasegawa/kanaria-GGUF","289f179332124d1f0ef3d0288c2fd04e91ab718f","q4_k","Kanaria-262M-v1.0-Q4_K.gguf",
        167733824,"bb2756a205bffc6af81e80aa6ca62c8415c28dae650f1a9ca690767345382fa2","Apache-2.0"),
    "kanaria-v1.0-q8": (
        "kanaria-v1.0","sakasegawa/kanaria-GGUF","289f179332124d1f0ef3d0288c2fd04e91ab718f","q8_0","Kanaria-262M-v1.0-Q8_0.gguf",
        281774656,"733435c6e149bd9085386d4510ae6d8d2f69c59b1c98bbc677d198e387050e01","Apache-2.0"),
}


def _speechcpp_settings(config):
    preset = config["model_preset"]
    if preset not in SPEECHCPP_MODELS:
        raise ValueError(f"Unknown speech.cpp model: {preset}")
    alias,repo,rev,weight,filename,size,digest,license_id = SPEECHCPP_MODELS[preset]
    if str(config.get("language","ja")).strip().lower() != "ja":
        raise ValueError("Selected GGUF ASR model is Japanese-only. Select ja.")
    precision = "float16" if weight=="f16" else weight
    if config.get("precision","auto") not in {"auto",precision}:
        raise ValueError(f"Selected GGUF preset requires precision auto or {precision}; choose a different preset for other quantization.")
    device = config.get("speechcpp_device","vulkan")
    if device not in {"vulkan","cpu"}:
        raise ValueError("speechcpp_device must be vulkan or cpu.")
    if device=="cpu" and config.get("allow_cpu") is not True:
        raise ValueError("For speech.cpp CPU, choose speechcpp_device=cpu and explicitly enable allow_cpu.")
    return device,precision


def _speechcpp_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def _speechcpp_exec(args,env,timeout=120):
    r = subprocess.run([str(x) for x in args],env=env,capture_output=True,text=True,encoding="utf8",
                       errors="strict",timeout=timeout,check=False)
    if r.returncode:
        raise RuntimeError(f"speech.cpp command failed (exit {r.returncode}): {r.stderr[-3000:]}")
    return r.stdout


def _speechcpp_install(device):
    if platform.system()!="Linux" or platform.machine().lower() not in {"x86_64","amd64"}:
        raise RuntimeError("This notebook's pinned speech.cpp builds target Linux x86-64 (Colab).")
    libc,libc_ver=platform.libc_ver()
    if libc=="glibc" and tuple(int(x) for x in libc_ver.split(".")[:2]) < (2,34):
        raise RuntimeError("speech.cpp Linux requires glibc 2.34+.")
    if device=="vulkan":
        import ctypes.util
        if not ctypes.util.find_library("vulkan"):
            raise RuntimeError("speech.cpp needs Vulkan, not CUDA. No Vulkan loader found; choose CPU explicitly or another CUDA model.")
    platform_tag,sha = SPEECHCPP_ARCHIVES[device]
    filename=f"speech-{SPEECHCPP_VERSION}-{platform_tag}.zip"
    cache=Path("/content/.speechcpp")
    cache.mkdir(parents=True,exist_ok=True)
    archive=cache/filename
    if not archive.is_file():
        with tempfile.TemporaryDirectory(prefix="archive_",dir=cache) as tdir:
            staged=Path(tdir)/filename
            url=f"https://github.com/nyosegawa/speech.cpp/releases/download/v{SPEECHCPP_VERSION}/{filename}"
            with urllib.request.urlopen(url,timeout=90) as response, staged.open("wb") as target:
                import shutil
                shutil.copyfileobj(response,target)
            if _speechcpp_sha(staged)!=sha:
                raise RuntimeError("speech.cpp release SHA256 mismatch.")
            staged.replace(archive)
    if _speechcpp_sha(archive)!=sha:
        raise RuntimeError("Cached speech.cpp archive SHA256 mismatch.")
    work=tempfile.TemporaryDirectory(prefix="runtime_",dir=cache)
    try:
        # The published archive holds a libspeech.so symlink; unzip preserves it.
        # Immutable SHA-pinned archive + explicit member path validation before extraction.
        with zipfile.ZipFile(archive) as z:
            for m in z.infolist():
                target=(Path(work.name)/m.filename).resolve()
                if not target.is_relative_to(Path(work.name).resolve()):
                    raise RuntimeError("Unexpected path in speech.cpp archive.")
        subprocess.run(["unzip","-q",str(archive),"-d",work.name],check=True,timeout=60)
        binaries=[f for f in Path(work.name).rglob("speech") if f.is_file() and not f.is_symlink()]
        if len(binaries)!=1:
            raise RuntimeError("speech.cpp archive executable not found.")
        binary=binaries[0]; binary.chmod(0o755)
        # Keep credentials and unrelated API tokens out of a local recognition subprocess.
        env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in
              ("TOKEN","PASSWORD","SECRET","API_KEY","AUTHORIZATION","CREDENTIAL"))}
        env.update(SPEECH_NO_UPDATE_CHECK="1",NO_COLOR="1")
        env["LD_LIBRARY_PATH"]=str(binary.parent)+(os.pathsep+env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        version_output=_speechcpp_exec([binary,"--version"],env)
        if not re.match(r"^speech\.cpp\s+0\.20\.3(?:\s|,|$)",version_output):
            raise RuntimeError(f"Unexpected speech.cpp release: {version_output[:120]}")
        return binary,env,work
    except BaseException:
        work.cleanup()
        raise


def _speechcpp_select_device(binary,env,device):
    listing=json.loads(_speechcpp_exec([binary,"devices","--json"],env))
    choices=listing.get("devices",[])
    if device=="vulkan":
        # Colab GPUs are NVIDIA. Reject software Vulkan (llvmpipe), CPU and iGPU.
        matches=[d for d in choices if d.get("kind")=="gpu" and "nvidia" in d.get("description","").lower()]
        if not matches:
            raise RuntimeError("speech.cpp cannot see a real NVIDIA Vulkan GPU. CUDA availability alone is not sufficient; choose CPU explicitly or Haas ONNX/Cohere.")
        picked=matches[0]
    else:
        matches=[d for d in choices if d.get("kind")=="cpu"]
        if not matches:
            raise RuntimeError("speech.cpp CPU device is unavailable.")
        picked=matches[0]
    if not isinstance(picked.get("name"),str) or not picked["name"]:
        raise RuntimeError("speech.cpp returned an invalid device name.")
    return picked["name"]


def _speechcpp_fetch(binary,env,preset):
    alias,repo,rev_prefix,weight,filename,size,digest,license_id=SPEECHCPP_MODELS[preset]
    catalog=json.loads(_speechcpp_exec([binary,"models","--json"],env))
    entries=[m for m in catalog["models"] if m.get("name")==alias]
    if len(entries)!=1:
        raise RuntimeError("Pinned speech.cpp model is missing from the release catalog.")
    entry=entries[0]; revision=entry.get("revision","")
    if (entry.get("repository")!=repo or not re.fullmatch(r"[0-9a-f]{40}",revision)
        or not revision.startswith(rev_prefix)):
        raise RuntimeError("speech.cpp model repository/revision mismatch.")
    files=[f for f in entry["files"] if f.get("type","").lower()==weight]
    if len(files)!=1:
        raise RuntimeError("Pinned GGUF weight type missing from catalog.")
    f=files[0]
    if f.get("file")!=filename or f.get("size")!=size or f.get("sha256")!=digest:
        raise RuntimeError("Pinned speech.cpp model catalog digest mismatch.")
    output=_speechcpp_exec([binary,"pull",f"{alias}:{weight}"],env,timeout=1800).strip().splitlines()
    if len(output)!=1:
        raise RuntimeError("speech.cpp pull did not return one model path.")
    path=Path(output[0])
    if path.name!=filename or not path.is_file() or path.stat().st_size!=size or _speechcpp_sha(path)!=digest:
        raise RuntimeError("GGUF model SHA256 or file size mismatch.")
    return path,revision


def _speechcpp_read_lines(stream,outbox):
    try:
        for line in stream:
            outbox.put(line)
    finally:
        outbox.put(None)


class _SpeechCppWorker:
    def __init__(self,binary,env,work,model_path,actual_device,alias,weight):
        self.work=work
        self.alias=alias
        self.process=None
        self.err=tempfile.TemporaryFile()
        self._queue=queue.Queue()
        try:
            self.process=subprocess.Popen(
                [str(binary),"worker",str(model_path),"--device",actual_device],
                env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,
                text=True,encoding="utf8",errors="strict",bufsize=1)
            self._thread=threading.Thread(target=_speechcpp_read_lines,args=(self.process.stdout,self._queue),daemon=True)
            self._thread.start()
            ready=self._get(time.monotonic()+300)
            if (ready.get("type")!="ready" or ready.get("protocol")!=4
                or ready.get("version")!=SPEECHCPP_VERSION):
                raise RuntimeError(f"speech.cpp worker startup failed: {ready}")
            info=ready.get("model",{})
            if (info.get("device","").casefold()!=actual_device.casefold()
                or info.get("task")!="recognition" or info.get("weight_type","").lower()!=weight):
                raise RuntimeError("speech.cpp worker actual device / model weight type differs from requested.")
            self.request_id=0
        except BaseException:
            self.close()
            raise

    def _get(self,deadline):
        remaining=deadline-time.monotonic()
        if remaining<=0:
            raise RuntimeError("speech.cpp worker timed out.")
        try:
            line=self._queue.get(timeout=remaining)
        except queue.Empty as exc:
            raise RuntimeError("speech.cpp worker timed out.") from exc
        if line is None:
            raise RuntimeError("speech.cpp worker ended unexpectedly.")
        msg=json.loads(line)
        if not isinstance(msg,dict):
            raise RuntimeError("Invalid speech.cpp worker message.")
        return msg

    def _send(self,msg):
        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("speech.cpp worker not running.")
        self.process.stdin.write(json.dumps(msg,ensure_ascii=False)+"\n")
        self.process.stdin.flush()

    def transcribe(self,clip,mode="verbatim",need_timestamps=False):
        # Use the documented protocol's little-endian 16-bit mono PCM.
        x=np.asarray(clip,dtype=np.float32).ravel()
        if not np.all(np.isfinite(x)):
            raise ValueError("Non-finite audio input.")
        pcm=np.rint(np.clip(x,-1.,1.)*32767.).astype("<i2").tobytes()
        if len(pcm)<640: # <20 ms, two mel frames; callers skip before invoking
            raise ValueError("Audio clip too short for speech.cpp.")
        self.request_id+=1; rid=str(self.request_id)
        try:
            for sequence,start in enumerate(range(0,len(pcm),32000)):
                self._send(dict(type="chunk",id=rid,seq=sequence,
                                pcm=base64.b64encode(pcm[start:start+32000]).decode("ascii")))
            msg={"type":"transcribe","id":rid,"sample_rate":16000}
            if self.alias=="haas-ja-v1.5":
                msg["transcript_mode"]="intended" if mode=="clean" else "verbatim"
            elif self.alias=="kanaria-v1.0":
                msg["decoding"]="beam" # Publisher's evaluated width-4 beam; not configurable here.
            self._send(msg)
            deadline=time.monotonic()+300
            while True:
                received=self._get(deadline)
                if received.get("id")!=rid:
                    raise RuntimeError("Mismatched speech.cpp worker response.")
                kind=received.get("type")
                if kind=="progress":
                    continue
                if kind!="end" or received.get("stop")!="complete":
                    raise RuntimeError(f"speech.cpp recognition failed or incomplete: {received.get('error',received.get('stop',kind))}")
                txt=received.get("text")
                if not isinstance(txt,str):
                    raise RuntimeError("speech.cpp worker did not return text.")
                return txt.strip()
        except BaseException:
            self.close()
            raise

    def close(self):
        proc=self.process
        self.process=None
        if proc is not None:
            try:
                if proc.stdin:
                    try: proc.stdin.close()
                    except (OSError, ValueError): pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try: proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill(); proc.wait(timeout=5)
            finally:
                if proc.stdout:
                    proc.stdout.close()
        if self.err is not None:
            self.err.close()
            self.err=None
        if self.work is not None:
            self.work.cleanup()
            self.work=None


def _load_speechcpp(config):
    device,precision=_speechcpp_settings(config)
    preset=config["model_preset"]
    alias,repo,rev_prefix,weight,filename,size,digest,license_id=SPEECHCPP_MODELS[preset]
    binary,env,work=_speechcpp_install(device)
    try:
        actual_device=_speechcpp_select_device(binary,env,device)
        model_path,revision=_speechcpp_fetch(binary,env,preset)
        model=_SpeechCppWorker(binary,env,work,model_path,actual_device,alias,weight)
    except BaseException:
        work.cleanup()
        raise
    warnings=["speech.cpp subtitle times are approximate audio-clip/VAD boundaries, not word alignment.",
              f"speech.cpp {SPEECHCPP_VERSION} {actual_device} / {weight}; weights SHA256 {digest}."]
    if alias!="haas-ja-v1.5" and config.get("transcript_mode","verbatim")=="clean":
        warnings.append("This GGUF model does not provide native clean/verbatim mode; normal transcript used.")
    if alias=="klab-asr-v1.0":
        warnings.append("KLab-ASR is CC BY-NC 4.0, non-commercial only, and outputs text without punctuation.")
    if alias=="kanaria-v1.0":
        warnings.append("Kanaria uses the publisher's evaluated beam decoding; notebook beam_size does not alter it.")
    elif int(config.get("beam_size",1))!=1:
        warnings.append("The selected speech.cpp model uses its native greedy decoder; beam_size is ignored.")
    return dict(backend="speechcpp",model=model,model_id=repo+"/"+filename,model_preset=preset,
                precision=precision,language="ja",device=device,warnings=warnings,timestamp_kind="coarse_clip",
                model_revision=revision,runner_revision=f"speech.cpp-v{SPEECHCPP_VERSION}",
                provider=actual_device,model_sha256=digest,license=license_id,
                max_clip_seconds=30,clip_transcribe=model.transcribe,close=model.close)


# Optional Kitsune models. Paste into the unified ASR definition cell.
# All model IDs are pinned to immutable public snapshots, December 29, 2026.
KITSUNE_PRESETS = {
    "kitsune-p0.3b": ("kitsune", "Multy123/kitsune-transcribe-p0.3b-ja", "f549ad62827458caf06394296cd4213f3e977c93"),
    "kitsune-p0.1b": ("kitsune", "Multy123/kitsune-transcribe-p0.1b-ja", "283a8b91bcb2bf12ffafa03db3213c9f84aa8ad7"),
    "kitsune-p0.05b": ("kitsune", "Multy123/kitsune-transcribe-p0.05b-ja", "d6c8921d7707f4050b1e9e3531b91c610f493453"),
    "kitsune-t0.6b": ("kitsune", "Multy123/kitsune-transcribe-t0.6b-ja", "60f54d2a283a9a5ef588a4c1a8e660fb7de5efb1"),
}
KITSUNE_LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"

def _kitsune_settings(config):
    preset = config["model_preset"]
    if preset not in KITSUNE_PRESETS:
        raise ValueError("Unknown Kitsune preset.")
    if str(config.get("language", "ja")).strip().lower() != "ja":
        raise ValueError("Kitsune is Japanese-only. Select ja (not auto).")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and config.get("allow_cpu", False) is not True:
        raise RuntimeError("Kitsune GPU unavailable. Explicitly enable allow_cpu to use CPU.")
    precision = config.get("precision", "auto")
    if precision not in {"auto", "float32", "bfloat16"}:
        raise ValueError("Kitsune root weights support auto, float32, or native bfloat16 here. Quantized/float16 recipes are not enabled.")
    bf16 = device == "cuda" and _native_bf16()
    if precision == "bfloat16" and not bf16:
        raise ValueError("Kitsune requires native BF16 for that precision; T4/CPU must use float32 or auto.")
    selected = ("bfloat16" if bf16 else "float32") if precision == "auto" else precision
    return device, selected

def load_kitsune_engine(config, preset=None, model_id=None, revision=None,
                        language=None, device=None, precision=None):
    # Recompute all security/precision checks before fetching any model files.
    device, selected = _kitsune_settings(config)
    preset = config["model_preset"]
    _, model_id, revision = KITSUNE_PRESETS[preset]
    if device == "cuda":
        _probe_cuda(selected)
    from transformers import AutoProcessor, ParakeetForCTC, CohereAsrForConditionalGeneration
    kind = "seq2seq" if preset == "kitsune-t0.6b" else "ctc"
    cls = CohereAsrForConditionalGeneration if kind == "seq2seq" else ParakeetForCTC
    options = dict(revision=revision, trust_remote_code=False)
    processor = AutoProcessor.from_pretrained(model_id, **options)
    model = cls.from_pretrained(model_id, dtype=getattr(torch, selected),
                                use_safetensors=True, **options).to(device).eval()
    _verify_torch_model_device(model, device)
    credit = "Kitsune-Transcribe " + preset.split("-", 1)[1].upper().replace("P", "P-", 1).replace("T", "T-", 1) + " by Multy123"
    warnings = [
        f"{credit}; CC BY-NC 4.0; noncommercial use only. Model: https://huggingface.co/{model_id}",
        "License: " + KITSUNE_LICENSE_URL + "; weights unchanged (inference dtype conversion only).",
        "Kitsune timestamps are actual source audio clip boundaries, not token/word alignment.",
        "Kitsune uses contiguous short clips (no overlap); developer benchmark uses overlapping chunks, so accuracy/speed may differ.",
    ]
    if preset == "kitsune-p0.1b":
        warnings.append("P-0.1B expects single utterances; several utterances per clip substantially degrade accuracy. Consider enabling VAD.")
    if config.get("beam_size", 1) != 1:
        warnings.append("Kitsune uses greedy decoding; beam size is ignored.")
    if config.get("transcript_mode", "verbatim") == "clean":
        warnings.append("Kitsune does not implement the clean/verbatim mode toggle; normal Japanese transcript is returned.")
    if device == "cuda" and not _native_bf16():
        warnings.append("T4-class GPU without native BF16: use root weights converted to FP32, not BF16 emulation.")
    return dict(model=model, processor=processor, backend="kitsune", kitsune_kind=kind,
                model_id=model_id, model_revision=revision, model_preset=preset,
                precision=selected, language="ja", device=device, warnings=warnings,
                timestamp_kind="coarse_clip", provider=device, runner_revision=None,
                max_clip_seconds=8, clip_transcribe=lambda clip, mode: _kitsune_transcribe_clip(clip, model, processor, kind))

def _kitsune_clip_ranges(audio, config):
    """Split only at actual samples on the original timeline, without overlaps or lost samples."""
    maximum = 8 * ASR_SAMPLE_RATE
    search = ASR_SAMPLE_RATE  # look back at most one second for a quiet 100 ms window
    window = ASR_SAMPLE_RATE // 10
    for a,b in _asr_vad_ranges(audio, config, "ja"):
        a, b = int(a), int(b)
        start = a
        while b - start > maximum:
            target = start + maximum
            candidates = range(target-search, target-window+1, window)
            cut_at = min(candidates, key=lambda i: float(np.mean(np.square(audio[i:i+window]))))
            cut = cut_at + window//2
            yield start, cut
            start = cut
        if start < b:
            yield start, b

def _kitsune_transcribe_clip(clip, model, processor, kind):
    clip = np.ascontiguousarray(clip, dtype=np.float32)
    if clip.ndim != 1 or len(clip) == 0 or len(clip) > 8 * ASR_SAMPLE_RATE:
        raise ValueError("Kitsune requires nonempty mono audio clips of at most eight seconds.")
    # Very small tails need enough frames for the encoder. Pad only the
    # inference input to 0.2s, not the source timestamp.
    if len(clip) < ASR_SAMPLE_RATE // 5:
        clip = np.pad(clip, (0, ASR_SAMPLE_RATE//5-len(clip)))
    options = dict(sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt")
    if kind == "seq2seq":
        options.update(language="ja", punctuation=True)
    inputs = processor(clip, **options).to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        if kind == "seq2seq":
            prompt_len = inputs["decoder_input_ids"].shape[1]
            ids = model.generate(**inputs, num_beams=1, do_sample=False,
                                 max_new_tokens=16 + int(10 * len(clip) / ASR_SAMPLE_RATE))
            ids = ids[:, prompt_len:]
        else:
            ids = model.generate(**inputs)
        decoded = processor.decode(ids, skip_special_tokens=True)
    if isinstance(decoded,str):
        return decoded.strip()
    if isinstance(decoded,(tuple,list)) and all(isinstance(t,str) for t in decoded):
        return "".join(decoded).strip()
    raise RuntimeError("Unexpected Kitsune decoded output.")

def transcribe_kitsune_batch(audio, engine, config, offset):
    texts, segments = [], []
    for a,b in _kitsune_clip_ranges(audio, config):
        txt=engine["clip_transcribe"](audio[a:b], config.get("transcript_mode","verbatim"))
        if txt:
            texts.append(txt)
            if config.get("need_timestamps", True):
                segments.append((offset+a/ASR_SAMPLE_RATE, offset+b/ASR_SAMPLE_RATE, txt))
    return texts, segments



# Optional recorded-audio engines for the unified notebook. All imports below are lazy.
EXPANDED_GRANITE_NEMO_PRESETS = {
    "granite-turboctc": ("granite", "ibm-granite/granite-speech-5.0-470m-turboctc", "b8e0718e5b6d70b2e079add8a07c7689c95b89f1"),
    "parakeet-ja": ("nemo", "nvidia/parakeet-tdt_ctc-0.6b-ja", "44edb27eea9317daf89333e75eb830db4b1cc298"),
    "parakeet-ja-dialogue": ("nemo", "dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue", "839ce2508439c6865394a18f0e0899eec925fe3d"),
}
EXPANDED_NEMO_FILES = {
    "parakeet-ja": "parakeet-tdt_ctc-0.6b-ja.nemo",
    "parakeet-ja-dialogue": "parakeet-tdt_ctc-0.6b-ja-dialogue.nemo",
}
EXPANDED_NEMO_VERSION = "3.1.1"


def validate_expanded_granite_nemo(config):
    """Validate before downloads; returns backend, model, revision, device, dtype."""
    import torch
    preset = config["model_preset"]
    backend, repo, revision = EXPANDED_GRANITE_NEMO_PRESETS[preset]
    language = str(config.get("language", "ja")).strip().lower()
    if language not in ({"ja", "auto", "en", "fr", "de", "es", "pt", "it"} if backend == "granite" else {"ja"}):
        raise ValueError("Select ja for Parakeet; Granite accepts Japanese, English, French, German, Spanish, Portuguese, Italian or auto.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and config.get("allow_cpu", False) is not True:
        raise RuntimeError("GPU not found. Explicitly enable CPU or select a GPU runtime.")
    precision = config.get("precision", "auto")
    if backend == "nemo" or device == "cpu":
        if precision not in {"auto", "float32"}:
            raise ValueError("This NeMo or CPU preset uses auto/float32; select another precision or model.")
        dtype = "float32"
    else:
        if precision not in {"auto", "float32", "float16", "bfloat16"}:
            raise ValueError("Granite uses auto/float32/float16/bfloat16 on GPU.")
        bf16 = torch.cuda.get_device_capability()[0] >= 8
        if precision == "bfloat16" and not bf16:
            raise ValueError("Native BF16 is unavailable on this GPU; choose auto or float16.")
        dtype = ("bfloat16" if bf16 else "float16") if precision == "auto" else precision
    return backend, repo, revision, device, dtype


# Official NeMo models are loaded in a dedicated venv/process to avoid changing
# the notebook's existing Transformers/PyTorch import state.
_EXPANDED_NEMO_WORKER = r'''
import json
import sys
import traceback
protocol = sys.stdout
sys.stdout = sys.stderr

def reply(payload):
    print(json.dumps(payload, ensure_ascii=True), file=protocol, flush=True)

try:
    import numpy as np
    import torch
    import nemo.collections.asr as nemo_asr
    from huggingface_hub import hf_hub_download
    from importlib.metadata import version
    cfg = json.loads(sys.stdin.readline())
    if version("nemo-toolkit") != cfg["version"]:
        raise RuntimeError("Unexpected NeMo package version")
    device = torch.device(cfg["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in NeMo worker; no fallback")
    local = hf_hub_download(repo_id=cfg["repo"], filename=cfg["filename"], revision=cfg["revision"], token=False)
    model = nemo_asr.models.ASRModel.restore_from(restore_path=local, map_location=device)
    model = model.to(device).float().eval()
    actual_device = next(model.parameters()).device
    if actual_device.type != device.type or (device.type == "cuda" and actual_device.index != torch.cuda.current_device()):
        raise RuntimeError("NeMo model device mismatch; no fallback")
    reply({"ok": True, "device": device.type})
except Exception as exc:
    traceback.print_exc()
    reply({"ok": False, "error": str(exc)})
    sys.exit(1)
for line in sys.stdin:
    try:
        req = json.loads(line)
        if req["cmd"] == "close":
            reply({"ok": True})
            break
        if req["cmd"] != "transcribe":
            raise ValueError("Unknown worker command")
        clip = np.load(req["path"], allow_pickle=False)
        if clip.ndim != 1 or clip.dtype != np.float32 or not 0 < len(clip) <= 480000:
            raise ValueError("Expected mono float32 16kHz audio <=30s")
        with torch.inference_mode():
            out = model.transcribe([clip], batch_size=1, verbose=False)
        hyp = out[0]
        text = hyp if isinstance(hyp, str) else hyp.text
        if not isinstance(text, str):
            raise TypeError("Unexpected NeMo transcription output")
        reply({"ok": True, "text": text})
    except Exception as exc:
        traceback.print_exc()
        reply({"ok": False, "error": str(exc)})
'''


class _ExpandedNeMoWorker:
    """Persistent subprocess, one model per selected preset; no notebook import mutation."""
    def __init__(self, preset, repo, revision, device):
        import json, os, queue, re, subprocess, sys, tempfile, threading
        from pathlib import Path
        if sys.platform != "linux" or sys.version_info < (3, 12):
            raise RuntimeError("NeMo 3.1.1 requires Linux and Python 3.12+ in this notebook. Use a current Colab GPU runtime.")
        self._json, self._queue = json, queue
        self.root = Path(tempfile.mkdtemp(prefix="colab_nemo_"))
        self.log = (self.root / "worker.log").open("w+", encoding="utf-8")
        self.proc = None
        self.responses = queue.Queue()
        try:
            envdir = self.root / "venv"
            # Public checkpoints and PyPI packages do not require credentials.
            secret_name = re.compile(r"TOKEN|SECRET|PASSWORD|PASS_PHRASE|PASSPHRASE|CREDENTIAL|PRIVATE[_-]?KEY|API[_-]?KEY|ACCESS[_-]?KEY|AUTH", re.I)
            child_env = {k:v for k,v in os.environ.items() if not secret_name.search(k)}
            for k in ("PIP_EXTRA_INDEX_URL","PIP_TRUSTED_HOST","PIP_FIND_LINKS"):
                child_env.pop(k, None)
            child_env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PIP_CONFIG_FILE=os.devnull,
                             PIP_INDEX_URL="https://pypi.org/simple")
            subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(envdir)],
                           check=True, env=child_env)
            py = envdir / "bin" / "python"
            subprocess.run([str(py), "-m", "pip", "install", "--disable-pip-version-check",
                            "nemo_toolkit[asr]==" + EXPANDED_NEMO_VERSION], check=True, env=child_env)
            worker = self.root / "worker.py"
            worker.write_text(_EXPANDED_NEMO_WORKER, encoding="utf-8")
            self.proc = subprocess.Popen([str(py), "-u", str(worker)], stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8", bufsize=1, env=child_env)
            def reader():
                for line in self.proc.stdout:
                    self.responses.put(line)
                self.responses.put(None)
            threading.Thread(target=reader, daemon=True).start()
            self.proc.stdin.write(json.dumps(dict(repo=repo, revision=revision,
                filename=EXPANDED_NEMO_FILES[preset], device=device, version=EXPANDED_NEMO_VERSION))+"\n")
            self.proc.stdin.flush()
            ans = self._receive(1800)
            if ans.get("device") != device:
                raise RuntimeError("Worker loaded a different device; no fallback")
        except BaseException:
            self.close()
            raise

    def _receive(self, timeout):
        try:
            line = self.responses.get(timeout=timeout)
        except self._queue.Empty:
            raise RuntimeError("NeMo worker timed out; no fallback")
        if line is None:
            raise RuntimeError("NeMo worker exited before returning a response; no fallback")
        try:
            value = self._json.loads(line)
        except ValueError:
            raise RuntimeError("Unexpected NeMo worker protocol response; no fallback")
        if not value.get("ok"):
            raise RuntimeError("NeMo worker failed: " + str(value.get("error", "unknown error")))
        return value

    def transcribe(self, clip, mode):
        import numpy as np
        in_path = self.root / "clip.npy"
        np.save(in_path, np.ascontiguousarray(clip, dtype=np.float32), allow_pickle=False)
        try:
            self.proc.stdin.write(self._json.dumps({"cmd":"transcribe", "path":str(in_path)})+"\n")
            self.proc.stdin.flush()
            return self._receive(600)["text"]
        finally:
            in_path.unlink(missing_ok=True)

    def close(self):
        import shutil, subprocess
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            for pipe in (self.proc.stdin,self.proc.stdout):
                if pipe is not None:
                    pipe.close()
            self.proc = None
        if not self.log.closed:
            self.log.close()
        shutil.rmtree(self.root, ignore_errors=True)


def load_expanded_granite_nemo(config):
    import numpy as np
    import torch
    preset = config["model_preset"]
    backend, repo, revision, device, dtype = validate_expanded_granite_nemo(config)
    if device == "cuda":
        _probe_cuda(dtype)
    warnings = ["Subtitles use approximate source audio clip boundaries, not word alignment.",
                "This preset uses the model's normal transcription style; clean/verbatim selection is not native."]
    if config.get("beam_size", 1) != 1:
        warnings.append("This preset uses its native decoder; beam_size is ignored.")
    if config.get("transcript_mode", "verbatim") == "clean":
        warnings.append("Clean mode is not supported natively; output is not post-edited.")
    if backend == "granite":
        from transformers import AutoModelForCTC, AutoProcessor
        processor = AutoProcessor.from_pretrained(repo, revision=revision, trust_remote_code=False, token=False)
        if int(processor.feature_extractor.sampling_rate) != 16000:
            raise RuntimeError("Unexpected Granite sample rate.")
        model = AutoModelForCTC.from_pretrained(repo, revision=revision,
                                dtype=getattr(torch,dtype), trust_remote_code=False, use_safetensors=True, token=False).to(device).eval()
        _verify_torch_model_device(model, device)
        def transcribe_clip(clip, mode):
            with torch.inference_mode():
                inputs = processor([np.ascontiguousarray(clip,dtype=np.float32)],
                                   sampling_rate=16000, device=model.device)
                inputs.to(model.device,dtype=model.dtype)
                out = model.generate(**inputs)
                return processor.batch_decode(out,skip_special_tokens=True)[0].strip()
        warnings.append("Granite detects language automatically; language cannot be forced by this model.")
        language = None
        close = None
        runner = "transformers==5.27.1"
    else:
        worker = _ExpandedNeMoWorker(preset, repo, revision, device)
        transcribe_clip = worker.transcribe
        close = worker.close
        language = "ja"
        runner = "nemo-toolkit==" + EXPANDED_NEMO_VERSION
        warnings.append("Parakeet uses the default TDT decoder in a separate NeMo Python environment.")
    return dict(backend=backend, model_id=repo, model_preset=preset, precision=dtype,
                language=language, device=device, warnings=warnings, timestamp_kind="coarse_clip",
                model_revision=revision, runner_revision=runner, provider="PyTorch " + device.upper(),
                clip_transcribe=transcribe_clip, max_clip_seconds=30, close=close)




"""Experimental native Haas fast, isolated subprocess only; not a Colab T4 preset."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile

HAAS_FAST_COMMIT = "e8764a8b01a3db66b1260eb43b424c3a3536828a"
HAAS_FAST_MODEL = "third-intelligence/Haas-ja-v1.5"
HAAS_FAST_REVISION = "47249ad0723ee1c8863f5c992325f7e83c69c6d0"

def haas_fast_preflight():
    """Fail closed; never install optional packages into the notebook interpreter."""
    if sys.platform != "linux" or sys.version_info[:2] != (3, 13):
        raise RuntimeError("Native Haas fast requires a separate Linux Python 3.13 runtime.")
    if not shutil.which("uv"):
        raise RuntimeError("Native Haas fast needs uv in this isolated runtime. See guide; ONNX is unaffected.")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Native Haas fast experiment requires an NVIDIA GPU; use ONNX otherwise.")
    major, minor = torch.cuda.get_device_capability()
    if major < 8 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("T4/SM75 does not support native BF16; use Haas ONNX FP16.")
    p = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                       capture_output=True, text=True, check=True, timeout=10)
    if any(int(x.strip().split(".")[0]) < 580 for x in p.stdout.splitlines() if x.strip()):
        raise RuntimeError("Pinned official CUDA 13 stack requires a compatible NVIDIA driver (>=580).")
    return (major, minor)

def setup_haas_fast_isolated(workspace):
    """Call only after selecting experimental runtime; no notebook pip changes."""
    haas_fast_preflight()
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)
    checkout = root / ("Haas-ASR-" + HAAS_FAST_COMMIT[:12])
    if not checkout.exists():
        subprocess.run(["git", "clone", "--no-checkout", "https://github.com/third-intelligence/Haas-ASR.git", str(checkout)], check=True)
        subprocess.run(["git", "checkout", "--detach", HAAS_FAST_COMMIT], cwd=checkout, check=True)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if actual != HAAS_FAST_COMMIT:
        raise RuntimeError("Unexpected Haas-ASR checkout; choose a fresh isolated workspace.")
    # Official pyproject override-dependencies apply only in uv sync of this project.
    subprocess.run(["uv", "sync", "--locked", "--no-dev", "--python", "3.13"],
                   cwd=checkout, check=True)
    python = checkout / ".venv/bin/python"
    if not python.is_file():
        raise RuntimeError("Isolated Python was not created.")
    return python

def haas_fast_worker_main():
    """JSON-lines protocol; load pinned model once, never print private input text to logs."""
    import contextlib
    # Isolate stdout protocol even from native extension log output.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with contextlib.redirect_stdout(sys.stderr):
        import numpy as np
        import torch
        import haas_asr
        import haas_asr.fast
        from huggingface_hub import hf_hub_download
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Isolated PyTorch does not support native BF16 on this GPU.")
        local = hf_hub_download(HAAS_FAST_MODEL, filename="Haas-ja-v1.5.nemo", revision=HAAS_FAST_REVISION)
        model = haas_asr.load_model(local, device="cuda")
        fast = haas_asr.fast.accelerate(model, precision="bf16", encoder_backend="compile",
                                        budget_s=120, batch_hint=8)
        print("Native Haas installed:", fast.installed, file=sys.stderr)
    protocol.write('{"ready":true}\n')
    protocol.flush()
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if req.get("stop"):
                break
            mode = req.get("mode", "verbatim")
            if mode not in ("verbatim", "intended"):
                raise ValueError("Unsupported mode")
            with contextlib.redirect_stdout(sys.stderr):
                audio = np.load(req["audio_path"], allow_pickle=False)
                if audio.ndim != 1 or audio.dtype != np.float32 or len(audio) > 180 * 16000 or not np.isfinite(audio).all():
                    raise ValueError("Expected finite mono float32 PCM of <=180 seconds at 16 kHz")
                bounds = haas_asr.split_at_quiet_points(audio)
                segments = []
                for i in range(0, len(bounds), 8):
                    group = bounds[i:i+8]
                    texts = fast([audio[a:b] for a,b in group], mode=mode)
                    if len(texts) != len(group):
                        raise RuntimeError("Unexpected transcription count")
                    for (a,b),text in zip(group,texts):
                        if not isinstance(text,str):
                            raise RuntimeError("Unexpected transcription type")
                        if text.strip():
                            segments.append([a / 16000, b / 16000, text.strip()])
            result = {"segments": segments, "duration": len(audio)/16000}
        except Exception as exc:
            result = {"error": type(exc).__name__}
        protocol.write(json.dumps(result, ensure_ascii=False)+"\n")
        protocol.flush()


def validate_haas_fast_config(config):
    """Check explicit config and GPU/driver/uv before any downloads."""
    if config.get("haas_fast_opt_in") is not True:
        raise RuntimeError("Native Haas fast is experimental and needs explicit opt-in and a separate prepared runtime.")
    if config.get("language", "ja") != "ja":
        raise ValueError("Native Haas is Japanese-only; language must be ja.")
    if config.get("precision", "auto") not in ("auto", "bfloat16"):
        raise ValueError("Native Haas experiment supports BF16 only.")
    if config.get("use_vad_filter") or config.get("beam_size",1) != 1:
        raise ValueError("Native Haas adapter does not support VAD or beam options.")
    return haas_fast_preflight()

def load_haas_fast_engine(config):
    """Experimental adapter for the generic Unified clip contract.

    Explicit setup and opt-in required. No implicit install or fallback.
    Caller must close this engine in its finally block.
    """
    import queue
    import threading
    import numpy as np
    validate_haas_fast_config(config)
    original = Path(config["haas_fast_python"]).absolute()
    original.resolve(strict=True)
    worker = Path(config.get("haas_fast_worker_path") or __file__).resolve(strict=True)
    # Restrict to the dedicated checked-out locked venv from setup above.
    if original.parent.parent.name != ".venv" or original.parent.parent.parent.name != "Haas-ASR-" + HAAS_FAST_COMMIT[:12]:
        raise ValueError("Use the isolated Python returned by setup_haas_fast_isolated.")
    actual = subprocess.check_output(["git","rev-parse","HEAD"], cwd=original.parent.parent.parent, text=True).strip()
    if actual != HAAS_FAST_COMMIT:
        raise RuntimeError("Unexpected native source revision.")
    worker_env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ("TOKEN","SECRET","API_KEY","PASSWORD","CREDENTIAL"))}
    worker_env["HF_HUB_DISABLE_IMPLICIT_TOKEN"]="1"
    process = subprocess.Popen([str(original), str(worker)], env=worker_env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, encoding="utf-8", bufsize=1)
    replies = queue.Queue()
    def reader():
        try:
            for line in process.stdout:
                replies.put(line)
        finally:
            replies.put(None)
    threading.Thread(target=reader, daemon=True).start()
    def read_reply(timeout):
        try:
            line = replies.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("Native Haas worker timed out.") from None
        if line is None:
            raise RuntimeError("Native Haas worker exited unexpectedly.")
        return json.loads(line)
    def close():
        if process.poll() is not None:
            return
        try:
            process.stdin.write('{"stop":true}\n')
            process.stdin.flush()
            process.stdin.close()
            process.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    try:
        if read_reply(900) != {"ready":True}:
            raise RuntimeError("Native Haas worker failed preflight.")
    except BaseException:
        close()
        raise
    def transcribe_clip(clip, mode):
        if mode not in ("verbatim", "clean", "intended"):
            raise ValueError("Unsupported transcript mode")
        clip = np.asarray(clip, dtype=np.float32)
        if clip.ndim != 1 or not 0 < len(clip) <= 30*16000 or not np.isfinite(clip).all():
            raise ValueError("Native Haas needs a finite mono 16kHz clip of <=30s.")
        with tempfile.TemporaryDirectory(prefix="haasfast_req_") as d:
            p = Path(d) / "clip.npy"
            np.save(p, clip, allow_pickle=False)
            request = {"audio_path":str(p),"mode":"intended" if mode=="clean" else mode}
            process.stdin.write(json.dumps(request)+"\n")
            process.stdin.flush()
            reply = read_reply(1800)
        if "error" in reply:
            raise RuntimeError("Native Haas worker failed: "+reply["error"])
        return "".join(item[2] for item in reply["segments"])
    return {"backend":"haas_fast_native","model_id":HAAS_FAST_MODEL,"model_preset":"haas-ja-v1.5-fast-experimental",
            "precision":"bfloat16","language":"ja","device":"cuda",
            "timestamp_kind":"coarse_clip","model_revision":HAAS_FAST_REVISION,"runner_revision":HAAS_FAST_COMMIT,
            "provider":"official isolated Haas-ASR/NeMo","max_clip_seconds":30,"clip_transcribe":transcribe_clip,
            "warnings":["Experimental modern GPU native path (not validated on T4 or Colab).",
                        "Subtitle timing is approximate whole-clip boundaries, not token alignment."],
            "close":close}



HAAS_FAST_WORKER_SOURCE = '"""Experimental native Haas fast, isolated subprocess only; not a Colab T4 preset."""\nfrom pathlib import Path\nimport json\nimport os\nimport shutil\nimport subprocess\nimport sys\nimport tempfile\n\nHAAS_FAST_COMMIT = "e8764a8b01a3db66b1260eb43b424c3a3536828a"\nHAAS_FAST_MODEL = "third-intelligence/Haas-ja-v1.5"\nHAAS_FAST_REVISION = "47249ad0723ee1c8863f5c992325f7e83c69c6d0"\n\ndef haas_fast_preflight():\n    """Fail closed; never install optional packages into the notebook interpreter."""\n    if sys.platform != "linux" or sys.version_info[:2] != (3, 13):\n        raise RuntimeError("Native Haas fast requires a separate Linux Python 3.13 runtime.")\n    if not shutil.which("uv"):\n        raise RuntimeError("Native Haas fast needs uv in this isolated runtime. See guide; ONNX is unaffected.")\n    import torch\n    if not torch.cuda.is_available():\n        raise RuntimeError("Native Haas fast experiment requires an NVIDIA GPU; use ONNX otherwise.")\n    major, minor = torch.cuda.get_device_capability()\n    if major < 8 or not torch.cuda.is_bf16_supported(including_emulation=False):\n        raise RuntimeError("T4/SM75 does not support native BF16; use Haas ONNX FP16.")\n    p = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],\n                       capture_output=True, text=True, check=True, timeout=10)\n    if any(int(x.strip().split(".")[0]) < 580 for x in p.stdout.splitlines() if x.strip()):\n        raise RuntimeError("Pinned official CUDA 13 stack requires a compatible NVIDIA driver (>=580).")\n    return (major, minor)\n\ndef setup_haas_fast_isolated(workspace):\n    """Call only after selecting experimental runtime; no notebook pip changes."""\n    haas_fast_preflight()\n    root = Path(workspace).resolve()\n    root.mkdir(parents=True, exist_ok=True)\n    checkout = root / ("Haas-ASR-" + HAAS_FAST_COMMIT[:12])\n    if not checkout.exists():\n        subprocess.run(["git", "clone", "--no-checkout", "https://github.com/third-intelligence/Haas-ASR.git", str(checkout)], check=True)\n        subprocess.run(["git", "checkout", "--detach", HAAS_FAST_COMMIT], cwd=checkout, check=True)\n    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()\n    if actual != HAAS_FAST_COMMIT:\n        raise RuntimeError("Unexpected Haas-ASR checkout; choose a fresh isolated workspace.")\n    # Official pyproject override-dependencies apply only in uv sync of this project.\n    subprocess.run(["uv", "sync", "--locked", "--no-dev", "--python", "3.13"],\n                   cwd=checkout, check=True)\n    python = checkout / ".venv/bin/python"\n    if not python.is_file():\n        raise RuntimeError("Isolated Python was not created.")\n    return python\n\ndef haas_fast_worker_main():\n    """JSON-lines protocol; load pinned model once, never print private input text to logs."""\n    import contextlib\n    # Isolate stdout protocol even from native extension log output.\n    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)\n    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())\n    with contextlib.redirect_stdout(sys.stderr):\n        import numpy as np\n        import torch\n        import haas_asr\n        import haas_asr.fast\n        from huggingface_hub import hf_hub_download\n        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported(including_emulation=False):\n            raise RuntimeError("Isolated PyTorch does not support native BF16 on this GPU.")\n        local = hf_hub_download(HAAS_FAST_MODEL, filename="Haas-ja-v1.5.nemo", revision=HAAS_FAST_REVISION)\n        model = haas_asr.load_model(local, device="cuda")\n        fast = haas_asr.fast.accelerate(model, precision="bf16", encoder_backend="compile",\n                                        budget_s=120, batch_hint=8)\n        print("Native Haas installed:", fast.installed, file=sys.stderr)\n    protocol.write(\'{"ready":true}\\n\')\n    protocol.flush()\n    for line in sys.stdin:\n        try:\n            req = json.loads(line)\n            if req.get("stop"):\n                break\n            mode = req.get("mode", "verbatim")\n            if mode not in ("verbatim", "intended"):\n                raise ValueError("Unsupported mode")\n            with contextlib.redirect_stdout(sys.stderr):\n                audio = np.load(req["audio_path"], allow_pickle=False)\n                if audio.ndim != 1 or audio.dtype != np.float32 or len(audio) > 180 * 16000 or not np.isfinite(audio).all():\n                    raise ValueError("Expected finite mono float32 PCM of <=180 seconds at 16 kHz")\n                bounds = haas_asr.split_at_quiet_points(audio)\n                segments = []\n                for i in range(0, len(bounds), 8):\n                    group = bounds[i:i+8]\n                    texts = fast([audio[a:b] for a,b in group], mode=mode)\n                    if len(texts) != len(group):\n                        raise RuntimeError("Unexpected transcription count")\n                    for (a,b),text in zip(group,texts):\n                        if not isinstance(text,str):\n                            raise RuntimeError("Unexpected transcription type")\n                        if text.strip():\n                            segments.append([a / 16000, b / 16000, text.strip()])\n            result = {"segments": segments, "duration": len(audio)/16000}\n        except Exception as exc:\n            result = {"error": type(exc).__name__}\n        protocol.write(json.dumps(result, ensure_ascii=False)+"\\n")\n        protocol.flush()\n\n\ndef validate_haas_fast_config(config):\n    """Check explicit config and GPU/driver/uv before any downloads."""\n    if config.get("haas_fast_opt_in") is not True:\n        raise RuntimeError("Native Haas fast is experimental and needs explicit opt-in and a separate prepared runtime.")\n    if config.get("language", "ja") != "ja":\n        raise ValueError("Native Haas is Japanese-only; language must be ja.")\n    if config.get("precision", "auto") not in ("auto", "bfloat16"):\n        raise ValueError("Native Haas experiment supports BF16 only.")\n    if config.get("use_vad_filter") or config.get("beam_size",1) != 1:\n        raise ValueError("Native Haas adapter does not support VAD or beam options.")\n    return haas_fast_preflight()\n\ndef load_haas_fast_engine(config):\n    """Experimental adapter for the generic Unified clip contract.\n\n    Explicit setup and opt-in required. No implicit install or fallback.\n    Caller must close this engine in its finally block.\n    """\n    import queue\n    import threading\n    import numpy as np\n    validate_haas_fast_config(config)\n    original = Path(config["haas_fast_python"]).absolute()\n    original.resolve(strict=True)\n    worker = Path(config.get("haas_fast_worker_path") or __file__).resolve(strict=True)\n    # Restrict to the dedicated checked-out locked venv from setup above.\n    if original.parent.parent.name != ".venv" or original.parent.parent.parent.name != "Haas-ASR-" + HAAS_FAST_COMMIT[:12]:\n        raise ValueError("Use the isolated Python returned by setup_haas_fast_isolated.")\n    actual = subprocess.check_output(["git","rev-parse","HEAD"], cwd=original.parent.parent.parent, text=True).strip()\n    if actual != HAAS_FAST_COMMIT:\n        raise RuntimeError("Unexpected native source revision.")\n    worker_env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ("TOKEN","SECRET","API_KEY","PASSWORD","CREDENTIAL"))}\n    worker_env["HF_HUB_DISABLE_IMPLICIT_TOKEN"]="1"\n    process = subprocess.Popen([str(original), str(worker)], env=worker_env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,\n                               text=True, encoding="utf-8", bufsize=1)\n    replies = queue.Queue()\n    def reader():\n        try:\n            for line in process.stdout:\n                replies.put(line)\n        finally:\n            replies.put(None)\n    threading.Thread(target=reader, daemon=True).start()\n    def read_reply(timeout):\n        try:\n            line = replies.get(timeout=timeout)\n        except queue.Empty:\n            raise TimeoutError("Native Haas worker timed out.") from None\n        if line is None:\n            raise RuntimeError("Native Haas worker exited unexpectedly.")\n        return json.loads(line)\n    def close():\n        if process.poll() is not None:\n            return\n        try:\n            process.stdin.write(\'{"stop":true}\\n\')\n            process.stdin.flush()\n            process.stdin.close()\n            process.wait(timeout=10)\n        except (OSError, subprocess.TimeoutExpired):\n            process.terminate()\n            try:\n                process.wait(timeout=10)\n            except subprocess.TimeoutExpired:\n                process.kill()\n                process.wait()\n    try:\n        if read_reply(900) != {"ready":True}:\n            raise RuntimeError("Native Haas worker failed preflight.")\n    except BaseException:\n        close()\n        raise\n    def transcribe_clip(clip, mode):\n        if mode not in ("verbatim", "clean", "intended"):\n            raise ValueError("Unsupported transcript mode")\n        clip = np.asarray(clip, dtype=np.float32)\n        if clip.ndim != 1 or not 0 < len(clip) <= 30*16000 or not np.isfinite(clip).all():\n            raise ValueError("Native Haas needs a finite mono 16kHz clip of <=30s.")\n        with tempfile.TemporaryDirectory(prefix="haasfast_req_") as d:\n            p = Path(d) / "clip.npy"\n            np.save(p, clip, allow_pickle=False)\n            request = {"audio_path":str(p),"mode":"intended" if mode=="clean" else mode}\n            process.stdin.write(json.dumps(request)+"\\n")\n            process.stdin.flush()\n            reply = read_reply(1800)\n        if "error" in reply:\n            raise RuntimeError("Native Haas worker failed: "+reply["error"])\n        return "".join(item[2] for item in reply["segments"])\n    return {"backend":"haas_fast_native","model_id":HAAS_FAST_MODEL,"model_preset":"haas-ja-v1.5-fast-experimental",\n            "precision":"bfloat16","language":"ja","device":"cuda",\n            "timestamp_kind":"coarse_clip","model_revision":HAAS_FAST_REVISION,"runner_revision":HAAS_FAST_COMMIT,\n            "provider":"official isolated Haas-ASR/NeMo","max_clip_seconds":30,"clip_transcribe":transcribe_clip,\n            "warnings":["Experimental modern GPU native path (not validated on T4 or Colab).",\n                        "Subtitle timing is approximate whole-clip boundaries, not token alignment."],\n            "close":close}\n\n\nif __name__ == "__main__":\n    haas_fast_worker_main()\n'

# Additional selectable engines; only chosen engine performs install/download.
ASR_PRESETS.update({k:("speechcpp",v[1],v[2]) for k,v in SPEECHCPP_MODELS.items()})
ASR_PRESETS.update(KITSUNE_PRESETS)
ASR_PRESETS.update(EXPANDED_GRANITE_NEMO_PRESETS)
ASR_PRESETS["haas-ja-v1.5-fast-experimental"]=("haas_fast_native",HAAS_FAST_MODEL,HAAS_FAST_REVISION)
EXPANDED_BACKENDS={"speechcpp","kitsune","granite","nemo","haas_fast_native"}

def _validate_expanded(config):
    preset=config["model_preset"]
    if preset not in ASR_PRESETS:
        raise ValueError("Unknown ASR preset: "+str(preset))
    backend=ASR_PRESETS[preset][0]
    if backend=="speechcpp": _speechcpp_settings(config)
    elif backend=="kitsune": _kitsune_settings(config)
    elif backend in {"granite","nemo"}: validate_expanded_granite_nemo(config)
    elif backend=="haas_fast_native": validate_haas_fast_config(config)

def _load_expanded(config,backend):
    _validate_expanded(config)
    if backend=="speechcpp": return _load_speechcpp(config)
    if backend=="kitsune":
        engine=load_kitsune_engine(config)
        engine.update(license="CC BY-NC 4.0",runner_revision="transformers==5.27.1")
        return engine
    if backend in {"granite","nemo"}:
        engine=load_expanded_granite_nemo(config)
        engine["license"]="Apache-2.0" if backend=="granite" else "CC BY 4.0"
        return engine
    if backend=="haas_fast_native":
        cfg=dict(config)
        work=tempfile.TemporaryDirectory(prefix="native_haas_worker_")
        try:
            worker=Path(work.name)/"haas_fast_worker.py"
            worker.write_text(HAAS_FAST_WORKER_SOURCE,encoding="utf-8")
            cfg["haas_fast_worker_path"]=str(worker)
            cfg["haas_fast_python"]=str(setup_haas_fast_isolated("/content/.haas_fast_experiment"))
            engine=load_haas_fast_engine(cfg)
        except BaseException:
            work.cleanup()
            raise
        original_close=engine["close"]
        def close():
            try: original_close()
            finally: work.cleanup()
        engine["close"]=close
        engine["license"]="Apache-2.0"
        return engine
    raise ValueError("Unsupported expanded backend")

def _expanded_clip_ranges(audio,a,b,max_samples,min_samples=320):
    """Contiguous sample-exact ranges with quiet cuts near the maximum clip length."""
    a,b,max_samples,min_samples=map(int,(a,b,max_samples,min_samples))
    if not (0 <= a <= b <= len(audio)) or max_samples < min_samples or min_samples<1:
        raise ValueError("Invalid expanded audio clip bounds")
    while b-a > max_samples:
        end=a+max_samples
        window=ASR_SAMPLE_RATE//10
        search_start=max(a+min_samples,end-ASR_SAMPLE_RATE)
        choices=range(search_start,end+1,window)
        candidates=[i for i in choices if a+min_samples<=i<=end and b-i>=min_samples]
        if candidates:
            cut=min(candidates,key=lambda i: float(np.mean(audio[max(a,i-window//2):i]**2)))
        else:
            cut=min(end,b-min_samples)
        if cut<=a: raise RuntimeError("Invalid clip cut")
        yield a,cut
        a=cut
    if b>a: yield a,b
