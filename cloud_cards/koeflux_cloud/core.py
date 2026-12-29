"""Provider-neutral, local-file CUDA ASR for KoeFlux cloud execution cards.

Models are accessed only at immutable revisions. Audio is decoded and recognized
locally in the worker process. There are no remote ASR APIs or CPU model fallback.
"""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unicodedata

SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 3600
TRANSFORMERS_VERSION = "5.27.1"
HAAS_RUNNER_REV = "e8764a8b01a3db66b1260eb43b424c3a3536828a"
HAAS_FILES = ("config.json","decoder.bin","encoder.onnx","encoder_weights.bin",
              "mel_window.f32","mel_filterbank.f32","vocab.json","tokenizer.json")
HAAS_VARIANT = "Haas-ja-v1.5-fp16"
MODELS = {
    "haas-ja-v1.5": ("haas","third-intelligence/Haas-ja-v1.5-ONNX","c456bae7792f550169e40c6141ce311f112795c7",30),
    "granite-turboctc": ("granite","ibm-granite/granite-speech-5.0-470m-turboctc","b8e0718e5b6d70b2e079add8a07c7689c95b89f1",30),
    "whisper-large-v3-turbo": ("whisper","openai/whisper-large-v3-turbo","41f01f3fe87f28c78e2fbf8b568835947dd65ed9",30),
    "cohere2": ("cohere","CohereLabs/cohere-transcribe-2.0","e7a14c47621a0b2f905fe22e42f601ac0e218201",15),
}
LANGUAGES_GRANITE = {"ja","auto","en","fr","de","es","pt","it"}
LANGUAGES_COHERE = {"en","fr","de","it","es","pt","el","nl","pl","zh","ja","ko","vi","ar","auto"}
# Reject URL-style/playlist/container formats that can initiate network requests.
LOCAL_EXTENSIONS = {
    ".wav",".mp3",".flac",".m4a",".aac",".ogg",".opus",".mp4",".mkv",".webm",
    ".mov",".avi",".wma",".wmv",".aiff",".aif",".mpeg",".mpg",".m2ts",".ts",
}
LOCAL_DEMUXERS = "wav,mp3,flac,aac,ogg,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,asf,aiff,mpeg,mpegts"
_ENGINE_CACHE = {}  # (process ID, model preset, logical CUDA ordinal)
_LOCKS = {}
_RUNNER_EXPORTS = {}  # PID -> (private TemporaryDirectory, exported source, class)
_LOCK = threading.RLock()


def _validate_request(input_path, output_dir, model_preset, language, device_index):
    if model_preset not in MODELS:
        raise ValueError(f"Unknown/unsupported KoeFlux CUDA preset: {model_preset!r}; available: {', '.join(MODELS)}")
    if isinstance(device_index,bool) or not isinstance(device_index,int) or device_index < 0:
        raise ValueError("device_index must be a non-negative integer CUDA ordinal in this process.")
    if not isinstance(language,str):
        raise ValueError("language must be a language code.")
    language=language.strip().lower()
    kind=MODELS[model_preset][0]
    if kind=="haas" and language!="ja":
        raise ValueError("Haas is Japanese-only; select ja.")
    if kind=="granite" and language not in LANGUAGES_GRANITE:
        raise ValueError("Granite supports ja/auto/en/fr/de/es/pt/it.")
    if kind=="cohere" and language not in LANGUAGES_COHERE:
        raise ValueError("Selected Cohere language is unsupported.")
    if kind=="whisper" and language!="auto" and not re.fullmatch(r"[a-z]{2}",language):
        raise ValueError("Whisper requires auto or a two-letter language code.")
    if "://" in os.fspath(input_path):
        raise ValueError("Only a local media file is allowed; URLs are not accepted.")
    source=Path(input_path).expanduser().resolve(strict=True)
    if not source.is_file() or source.suffix.lower() not in LOCAL_EXTENSIONS:
        raise ValueError("Input must be a regular supported local audio/video file.")
    if not source.stat().st_size:
        raise ValueError("Input media is empty.")
    if "://" in os.fspath(output_dir):
        raise ValueError("Output directory must be a local path.")
    out=Path(output_dir).expanduser().resolve()
    if out.exists() and not out.is_dir():
        raise ValueError("Output location is not a directory.")
    return source,out,language


def _get_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _cuda_device(index):
    if sys.version_info < (3,11):
        raise RuntimeError("KoeFlux cloud cards require Python 3.11+.")
    import torch
    v=re.match(r"^(\d+)\.(\d+)",str(torch.__version__))
    if v is None or tuple(map(int,v.groups()))<(2,6):
        raise RuntimeError("KoeFlux cloud cards require CUDA PyTorch >=2.6.")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch runtime is required. No CPU model fallback.")
    count=int(torch.cuda.device_count())
    if index>=count:
        raise ValueError(f"Requested logical CUDA device {index}, but only {count} devices are visible.")
    capability=tuple(torch.cuda.get_device_capability(index))
    if capability<(7,5):
        raise RuntimeError(f"CUDA compute capability {capability} is unsupported; KoeFlux cloud cards target T4 (SM 7.5) or newer.")
    device=torch.device(f"cuda:{index}")
    with torch.cuda.device(index), torch.inference_mode():
        # Actual device/dtype work; this also surfaces invalid driver/runtime installations.
        x=torch.ones((2,2),dtype=torch.float16,device=device)
        y=x@x
        if y.device.type!="cuda" or y.device.index!=index or y.dtype!=torch.float16:
            raise RuntimeError("Actual CUDA FP16 execution did not use the requested device.")
        if not bool((y.detach().cpu()==2).all().item()):
            raise RuntimeError("CUDA FP16 check returned unexpected results.")
    return device


def _cache_root():
    return Path(os.environ.get("KOEFLUX_CACHE_DIR",str(Path.home()/".cache"/"koeflux_cloud"))).expanduser().resolve()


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
    with _LOCK:
        cached=_RUNNER_EXPORTS.get(os.getpid())
        if cached is not None:
            work,source,cls=cached
            if not Path(sys.modules["ondevice.onnx.run"].__file__).resolve().is_relative_to(source):
                raise RuntimeError("Haas runtime module location changed unexpectedly.")
            return cls
        if any(k=="ondevice" or k.startswith("ondevice.") for k in sys.modules):
            raise RuntimeError("Another ondevice runtime is already imported; use a fresh worker.")
        runner=root/"runners"/HAAS_RUNNER_REV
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
                          "https://github.com/third-intelligence/Haas-ASR.git",HAAS_RUNNER_REV])
                    if _git(["-C",str(checkout),"rev-parse","FETCH_HEAD"],capture=True)!=HAAS_RUNNER_REV:
                        raise RuntimeError("Haas runner checkout hash mismatch.")
                    _git(["-C",str(checkout),"update-ref","HEAD",HAAS_RUNNER_REV])
                    checkout.rename(runner)
            if _git(["-C",str(runner),"rev-parse","HEAD"],capture=True)!=HAAS_RUNNER_REV:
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
                      HAAS_RUNNER_REV,"ondevice"])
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
                _RUNNER_EXPORTS[os.getpid()]=(work,source,OnnxTranscriber)
                return OnnxTranscriber
            except BaseException:
                work.cleanup()
                raise

def _haas_model_dir(root, repo, revision):
    from huggingface_hub import snapshot_download
    from filelock import FileLock
    # Store all HF snapshots in KOEFLUX_CACHE_DIR/hf for portable offline caches.
    # Weights only: no speaker/streaming models.
    snapshot=Path(snapshot_download(repo_id=repo,revision=revision,
        cache_dir=str(root/"hf"),token=False,local_files_only=_offline(),
        allow_patterns=[f"{HAAS_VARIANT}/{f}" for f in HAAS_FILES]))/HAAS_VARIANT
    if any(not (snapshot/name).is_file() for name in HAAS_FILES):
        raise RuntimeError("Pinned Haas ONNX offline assets are incomplete.")
    real=root/"models"/revision/HAAS_VARIANT
    real.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(real)+".lock",timeout=300):
        if not real.is_dir():
            # ORT 1.32 checks real ONNX external-data directory; HF blob symlinks
            # can break that check. Materialize co-located regular files atomically.
            with tempfile.TemporaryDirectory(dir=real.parent,prefix="materialize_") as tmp:
                stage=Path(tmp)/HAAS_VARIANT
                stage.mkdir()
                for name in HAAS_FILES:
                    source=(snapshot/name).resolve(strict=True)
                    target=stage/name
                    try:
                        target.hardlink_to(source)
                    except OSError:
                        shutil.copy2(source,target)
                stage.rename(real)
        for name in HAAS_FILES:
            f=real/name
            if not f.is_file() or f.is_symlink() or f.resolve().parent!=real.resolve() or f.stat().st_size!=(snapshot/name).stat().st_size:
                raise RuntimeError(f"Invalid materialized Haas model data: {name}")
    return real


def _load_haas(repo,revision,index):
    import torch
    expected={"12":"1.26.0","13":"1.32.0"}.get(str(torch.version.cuda or "").split(".")[0])
    if expected is None:
        raise RuntimeError(f"Haas requires CUDA 12 or 13 PyTorch (found {torch.version.cuda!r}).")
    if _get_version("onnxruntime-gpu")!=expected or _get_version("onnxruntime") is not None:
        raise RuntimeError(f"Install only onnxruntime-gpu=={expected} for this CUDA runtime; remove conflicting CPU onnxruntime. No packages are changed by the core.")
    import onnxruntime as ort
    if ort.__version__!=expected:
        raise RuntimeError("Imported ONNX Runtime version does not match its pinned distribution; restart the worker.")
    if hasattr(ort,"preload_dlls"):
        ort.preload_dlls()
    expected_provider="CUDAExecutionProvider"
    if expected_provider not in ort.get_available_providers():
        raise RuntimeError("ONNX CUDA execution provider is unavailable; no CPU encoder fallback.")
    root=_cache_root()
    OnnxTranscriber=_load_haas_runner(root)
    model=OnnxTranscriber(_haas_model_dir(root,repo,revision),provider="cuda",decoder_backend="native")
    # The official pinned runner lazily initializes the encoder in _get_encoder().
    # Specify its provider options before the first session is constructed. Logical
    # device IDs are relative to CUDA_VISIBLE_DEVICES, and never modify that env.
    if getattr(model,"_enc_sess",None) is not None:
        raise RuntimeError("Pinned Haas encoder was unexpectedly initialized before device selection.")
    model.providers=[(expected_provider,{"device_id":str(index)}),"CPUExecutionProvider"]
    session=model._get_encoder()
    session.disable_fallback()
    actual=session.get_providers()
    actual_options=session.get_provider_options()
    actual_index=actual_options.get(expected_provider,{}).get("device_id")
    if not actual or actual[0]!=expected_provider or str(actual_index)!=str(index):
        raise RuntimeError(f"Haas encoder provider/device mismatch: {actual}, device_id={actual_index!r}. No fallback.")
    def infer(audio,language):
        return model.transcribe(audio,mode="verbatim",chunk_seconds=30.).strip()
    return dict(model=model,infer=infer,model_id=repo+"/"+HAAS_VARIANT,model_revision=revision,
                runner_revision=HAAS_RUNNER_REV,precision="float16",provider=expected_provider,
                warnings=["Haas official ONNX FP16; native NumPy decoder runs on CPU by model design, but the encoder is explicitly CUDA."])


def _check_model_device(model,index):
    params=list(model.parameters())
    if not params:
        raise RuntimeError("ASR model has no parameters.")
    if any(p.device.type!="cuda" or p.device.index!=index for p in params):
        raise RuntimeError("ASR model parameters are not all on the required CUDA device.")
    if any(b.device.type!="cuda" or b.device.index!=index for b in model.buffers()):
        raise RuntimeError("ASR model buffers are not all on the required CUDA device.")


def _check_tensor_device(tensor,index,description):
    if getattr(tensor,"device",None) is None or tensor.device.type!="cuda" or tensor.device.index!=index:
        raise RuntimeError(f"{description} did not run on cuda:{index}; refusing fallback.")


def _load_transformers(kind, repo, revision, index):
    import torch
    if _get_version("transformers")!=TRANSFORMERS_VERSION:
        raise RuntimeError(f"Install transformers=={TRANSFORMERS_VERSION} in this worker.")
    from transformers import AutoProcessor, AutoModelForCTC, AutoModelForSpeechSeq2Seq, WhisperForConditionalGeneration
    import numpy as np
    if kind=="granite":
        # Granite feature extractor uses torchaudio. Import up front so a
        # mismatched TorchAudio ABI fails clearly, rather than downloading weights.
        try:
            import torchaudio
        except (ImportError,OSError) as exc:
            raise RuntimeError("Granite requires TorchAudio matched to the worker's CUDA PyTorch.") from exc
    options=dict(revision=revision,token=False,trust_remote_code=False,
                 local_files_only=_offline(),cache_dir=str(_cache_root()/"hf"))
    processor=AutoProcessor.from_pretrained(repo,**options)
    model_class=(AutoModelForCTC if kind=="granite" else
                 WhisperForConditionalGeneration if kind=="whisper" else AutoModelForSpeechSeq2Seq)
    model=model_class.from_pretrained(repo,dtype=torch.float16,use_safetensors=True,**options).to(f"cuda:{index}").eval()
    _check_model_device(model,index)
    if int(processor.feature_extractor.sampling_rate)!=SAMPLE_RATE:
        raise RuntimeError("Unexpected ASR model sample rate.")
    def infer(audio,language):
        with torch.inference_mode():
            if kind=="granite":
                host=processor([audio],sampling_rate=SAMPLE_RATE,return_tensors="pt",device="cpu")
                features=host["input_features"].to(model.device,dtype=model.dtype)
                host_mask=host.get("attention_mask")
                mask=host_mask.to(model.device) if host_mask is not None else None
                _check_tensor_device(features,index,"Granite input features")
                result=model(input_features=features,attention_mask=mask,return_dict=True)
                _check_tensor_device(result.logits,index,"Granite CTC logits")
                ids=result.logits.argmax(dim=-1)
                _check_tensor_device(ids,index,"Granite CTC greedy IDs")
                ids=ids.detach().cpu()
                if host_mask is not None:
                    valid=model._get_output_attention_mask(host_mask,target_length=ids.shape[1])
                    ids=ids.masked_fill(~valid,model.config.pad_token_id)
                text=processor.batch_decode(ids,skip_special_tokens=True)[0]
                return "" if text.strip()=="<|nospeech|>" else text.strip()
            lang=None if language=="auto" else language
            if kind=="whisper":
                batch=processor(audio,sampling_rate=SAMPLE_RATE,return_tensors="pt",
                                return_attention_mask=True,padding="max_length",truncation=True)
                kwargs=dict(task="transcribe",return_timestamps=False,num_beams=1,do_sample=False,
                            max_new_tokens=400,disable_compile=True)
                if lang is not None:
                    kwargs["language"]=lang
            else:
                batch=processor.apply_transcription_request(audio,language=lang,transcript_mode="verbatim")
                kwargs=dict(num_beams=1,do_sample=False,return_alignment_logits=False,max_new_tokens=256,
                            disable_compile=True)
            inputs=batch.to(model.device,dtype=model.dtype)
            _check_tensor_device(inputs["input_features"],index,"ASR input features")
            output=model.generate(**inputs,**kwargs)
            ids=output.sequences if hasattr(output,"sequences") else output
            _check_tensor_device(ids,index,"ASR generated token IDs")
            ids=ids.detach().cpu()
            if kind=="whisper":
                return processor.batch_decode(ids,skip_special_tokens=True)[0].strip()
            chunk_index=batch["audio_chunk_index"]
            if hasattr(chunk_index,"detach"):
                chunk_index=chunk_index.detach().cpu()
            return processor.decode(ids,skip_special_tokens=True,audio_chunk_index=chunk_index)[0].strip()
    warnings=[]
    if kind=="granite":
        warnings.append("Granite recognizes language automatically; requested language is not forced.")
    if kind=="cohere":
        warnings.append("Cohere uses Japanese/multilingual verbatim generation. Word alignment is disabled in these portable cards.")
    return dict(model=model,processor=processor,infer=infer,model_id=repo,model_revision=revision,
                runner_revision=f"transformers=={TRANSFORMERS_VERSION}",precision="float16",
                provider="PyTorch CUDA",warnings=warnings)


def _get_engine(preset,index):
    import torch
    key=(os.getpid(),preset,index)
    # Each GPU is serialized independently. Concurrent callers on different GPUs
    # use independent engine caches. Keep only the currently selected model per
    # GPU to avoid allocating several large checkpoints simultaneously.
    with _LOCK:
        engine=_ENGINE_CACHE.get(key)
        if engine is not None:
            return engine
        stale=[k for k in _ENGINE_CACHE if k[0]==key[0] and k[2]==index]
        for k in stale:
            del _ENGINE_CACHE[k]
    if stale:
        gc.collect()
        with torch.cuda.device(index):
            torch.cuda.empty_cache()
    kind,repo,revision,maximum=MODELS[preset]
    with torch.cuda.device(index):
        engine=_load_haas(repo,revision,index) if kind=="haas" else _load_transformers(kind,repo,revision,index)
    engine.update(kind=kind,max_clip_seconds=maximum,model_preset=preset,device_index=index)
    with _LOCK:
        _ENGINE_CACHE[key]=engine
    return engine


@contextmanager
def _per_device(index):
    key=(os.getpid(),index)
    with _LOCK:
        lock=_LOCKS.setdefault(key,threading.RLock())
    with lock:
        yield


def _pcm_chunks(path, maximum):
    import numpy as np
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg command is required on the worker.")
    sample_limit=int(maximum*SAMPLE_RATE)
    if sample_limit<5*SAMPLE_RATE:
        raise ValueError("Invalid ASR clip size.")
    size=sample_limit*4
    # Protocol and demuxer allowlists prevent e.g. local playlists opening network URLs.
    args=[ffmpeg,"-nostdin","-hide_banner","-loglevel","error",
          "-protocol_whitelist","file,pipe","-format_whitelist",LOCAL_DEMUXERS,
          "-i",str(path),"-map","0:a:0","-vn","-sn","-dn",
          "-ac","1","-ar",str(SAMPLE_RATE),"-f","f32le","pipe:1"]
    with tempfile.TemporaryFile() as err:
        proc=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=err)
        try:
            pending=b""
            while True:
                raw=pending+proc.stdout.read(size-len(pending))
                if not raw:
                    break
                if len(raw)%4:
                    raise RuntimeError("Invalid FFmpeg PCM byte alignment.")
                audio=np.frombuffer(raw,dtype="<f4").astype(np.float32,copy=True)
                pending=b""
                if not np.isfinite(audio).all():
                    raise ValueError("Audio contains non-finite PCM samples.")
                if len(raw)==size:
                    # Search near the end (2 seconds) for a low energy clip boundary;
                    # retain every sample in the next chunk, with no overlaps/drops.
                    hop=SAMPLE_RATE//10
                    window=audio[-2*SAMPLE_RATE:]
                    energy=np.mean(window.reshape(-1,hop)**2,axis=1)
                    cut=len(audio)-len(window)+int(np.argmin(energy))*hop+hop//2
                    if 0<cut<len(audio):
                        pending=raw[cut*4:]
                        audio=audio[:cut]
                yield audio
            if proc.wait()!=0:
                err.seek(0)
                raise RuntimeError("FFmpeg media decode failed: "+err.read(1500).decode("utf8",errors="replace"))
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()


def _safe_stem(name):
    stem=unicodedata.normalize("NFKC",name)
    stem="".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
    return "audio-"+(stem.strip("_-")[:60] or "file")


def _timestamp(seconds, srt=False):
    milliseconds=int(round(float(seconds)*1000.))
    h,remaining=divmod(max(0,milliseconds),3600000)
    m,remaining=divmod(remaining,60000)
    s,ms=divmod(remaining,1000)
    return f"{h:02d}:{m:02d}:{s:02d}{',' if srt else '.'}{ms:03d}"


def _write_outputs(out,source,meta):
    # One exclusive directory per input/run, so concurrent workers, duplicate
    # filenames, and reruns cannot silently overwrite one another.
    out.mkdir(parents=True,exist_ok=True)
    stem=_safe_stem(source.stem)+"--"+meta["model_preset"]
    run_dir=Path(tempfile.mkdtemp(prefix=stem+"--",dir=out))
    paths={"txt":run_dir/(stem+".txt"),"timed_txt":run_dir/(stem+".timed.txt"),
           "srt":run_dir/(stem+".srt"),"json":run_dir/(stem+".meta.json")}
    outputs={key:str(value.resolve()) for key,value in paths.items()}
    meta["output_files"]=outputs
    meta["outputs"]=dict(outputs)
    timed=[]
    cues=[]
    for seg in meta["segments"]:
        text=" ".join(seg["text"].splitlines()).strip()
        if not text:
            continue
        timed.append(f"[{_timestamp(seg['start'])} - {_timestamp(seg['end'])}] {text}")
        if _timestamp(seg["start"],True)==_timestamp(seg["end"],True):
            meta["warnings"].append("A sub-millisecond interval was omitted from SRT but retained in JSON/TXT.")
            continue
        cues.append(f"{len(cues)+1}\n{_timestamp(seg['start'],True)} --> {_timestamp(seg['end'],True)}\n{text}")
    payload={"txt":meta["text"],"timed_txt":"\n".join(timed)+("\n" if timed else ""),
             "srt":"\n\n".join(cues)+("\n" if cues else ""),
             "json":json.dumps(meta,ensure_ascii=False,indent=2)+"\n"}
    created=[]
    try:
        for key,path in paths.items():
            with path.open("x",encoding="utf8",newline="\n") as f:
                created.append(path)
                f.write(payload[key])
    except BaseException:
        # Remove only files created by this very invocation; never touch another run.
        for path in created:
            path.unlink(missing_ok=True)
        try: run_dir.rmdir()
        except OSError: pass
        raise
    return meta


def transcribe_file(input_path, output_dir, *, model_preset="haas-ja-v1.5", language="ja", device_index=0):
    """Transcribe one local supported media file using one explicit CUDA device.

    Returns only JSON-compatible objects (including full text and absolute paths).
    All timestamped output describes actual source clip intervals, not words.
    One exclusive output directory is created per invocation.
    """
    source,out,language=_validate_request(input_path,output_dir,model_preset,language,device_index)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is missing.")
    import numpy as np
    import torch
    with _per_device(device_index):
        device=_cuda_device(device_index)
        engine=_get_engine(model_preset,device_index)
        warnings=list(engine.get("warnings",[]))
        warnings.append("Timing represents actual source audio clip boundaries (coarse), not word-level alignment.")
        records=[]; count=0
        with torch.cuda.device(device_index):
            for clip in _pcm_chunks(source,engine["max_clip_seconds"]):
                samples=len(clip)
                if samples<1:
                    continue
                start=count/SAMPLE_RATE
                count+=samples
                if count>MAX_AUDIO_SECONDS*SAMPLE_RATE:
                    raise ValueError(f"Decoded audio exceeds the {MAX_AUDIO_SECONDS//60}-minute per-file limit.")
                end=count/SAMPLE_RATE
                # Model minimum input padding does not change source timestamps.
                if samples<3200:
                    clip=np.pad(clip,(0,3200-samples))
                txt=engine["infer"](np.ascontiguousarray(clip,dtype=np.float32),language)
                if not isinstance(txt,str):
                    raise RuntimeError("ASR backend did not return a text string.")
                if txt.strip():
                    records.append(dict(start=start,end=end,text=txt.strip()))
        if count==0:
            raise RuntimeError("Input has no decodable audio.")
    text="\n".join(seg["text"] for seg in records)
    if text:
        text+="\n"
    meta=dict(text=text,segments=records,duration_seconds=count/SAMPLE_RATE,source_name=source.name,
              processed_at_utc=datetime.now(timezone.utc).isoformat(),model_preset=model_preset,
              model_id=engine["model_id"],model_revision=engine["model_revision"],
              runner_revision=engine["runner_revision"],precision=engine["precision"],device=str(device),
              device_index=device_index,provider=engine["provider"],timestamp_kind="coarse_clip",
              requested_language=language,
              language=None if engine["kind"]=="granite" or language=="auto" else language,
              warnings=list(dict.fromkeys(warnings)))
    return _write_outputs(out,source,meta)
