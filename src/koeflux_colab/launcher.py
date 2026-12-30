"""Ephemeral, per-backend isolated execution of the unified notebook.

No imports of ASR dependencies, no base pip/uninstall, no implicit credentials.
"""
from __future__ import annotations

import json
import importlib.metadata as md
import os
import platform
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile

PRESET_GROUP = {
    "haas-ja-v1.5": "haas-cuda", "haas-ja-v1.5-int8": "haas-cpu",
    "cohere2": "transformers", "cohere2-nano": "transformers",
    "whisper-large-v3-turbo": "whisper", "whisper-large-v3": "whisper", "kotoba-whisper-v2.0": "whisper",
    "haas-ja-v1.5-q6k": "speechcpp", "klab-asr-v1.0-f16": "speechcpp",
    "klab-asr-v1.0-q4k": "speechcpp", "kanaria-v1.0-q4k": "speechcpp", "kanaria-v1.0-q8": "speechcpp",
    "granite-turboctc": "transformers", "kitsune-p0.3b": "transformers", "kitsune-p0.1b": "transformers",
    "kitsune-p0.05b": "transformers", "kitsune-t0.6b": "transformers",
    "parakeet-ja": "nemo", "parakeet-ja-dialogue": "nemo",
    "haas-ja-v1.5-fast-experimental": "haas-native",
}
CONFIG_KEYS = set("""input_mode input_dir specific_filename video_url authorized_url playlist_limit
model_preset language output_format output_dir include_metadata legacy_header overwrite gemini_enabled
gemini_mode gemini_model gemini_target_language gemini_prompt gemini_dir precision batch_seconds transcript_mode
use_vad_filter vad_min_silence_duration_ms beam_size allow_cpu max_download_mb speechcpp_device
haas_fast_opt_in preserve_downloads download_dir need_timestamps
""".split())
CREDENTIAL_NAMES = re.compile(r"TOKEN|SECRET|PASSWORD|PASS_PHRASE|PASSPHRASE|CREDENTIAL|PRIVATE[_-]?KEY|API[_-]?KEY|ACCESS[_-]?KEY|AUTH", re.I)
WORKER = Path(__file__).resolve().with_name("worker.py")
# CT2 4.9.5 Linux x86_64 binary is built against CUDA 12.8, not CUDA 13.
# Hashes are pinned to NVIDIA's official PyPI Linux x86_64 wheels.
CT2_CUDA12_WHEELS = (
    ("nvidia-cublas-cu12", "12.8.4.1", "8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142"),
    ("nvidia-cuda-runtime-cu12", "12.8.90", "adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90"),
)
CT2_CUDA12_SONAMES = ("nvidia/cublas/lib/libcublas.so.12", "nvidia/cublas/lib/libcublasLt.so.12",
                     "nvidia/cuda_runtime/lib/libcudart.so.12")



def _sanitize_env():
    env = {}
    for k,v in os.environ.items():
        u=k.upper()
        if CREDENTIAL_NAMES.search(k) or u.startswith(("PIP_","PYTHON","UV_")) or u in {"VIRTUAL_ENV","CONDA_PREFIX"}:
            continue
        env[k]=v
    env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", PIP_CONFIG_FILE=os.devnull,
               PIP_REQUIRE_VIRTUALENV="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    return env


def _validate_config_dict(config):
    if type(config) is not dict:
        raise TypeError("Configuration must be a dict.")
    if set(config)-CONFIG_KEYS:
        raise ValueError("Unexpected configuration field; API keys must not be passed in config.")
    for k,v in config.items():
        if type(v) not in {str,int,float,bool,type(None)}:
            raise TypeError(f"Non-scalar configuration field: {k}")
    if config.get("model_preset") not in PRESET_GROUP:
        raise ValueError("Unknown model preset.")
    for k in ("gemini_enabled","allow_cpu","use_vad_filter","authorized_url","include_metadata","legacy_header",
              "overwrite","haas_fast_opt_in","preserve_downloads","need_timestamps"):
        if k in config and type(config[k]) is not bool:
            raise ValueError(f"{k} must be a boolean.")
    limits={"batch_seconds":(10,180),"beam_size":(1,10),"vad_min_silence_duration_ms":(100,2000),
            "playlist_limit":(1,500),"max_download_mb":(1,8192)}
    for k,(low,high) in limits.items():
        if k in config and (type(config[k]) is not int or not low<=config[k]<=high):
            raise ValueError(f"{k} must be an integer from {low} to {high}.")
    choices={"transcript_mode":{"verbatim","clean"},"precision":{"auto","float16","bfloat16","float32","int8_float16","int8","q6_k","q4_k","q8_0"},
             "gemini_mode":{"summary","translate","translate_srt","custom"}}
    for k,allowed in choices.items():
        if k in config and config[k] not in allowed:
            raise ValueError(f"Invalid {k}.")
    json.dumps(config,ensure_ascii=False,allow_nan=False)
    return dict(config)


def dependency_plan(config, facts):
    group = PRESET_GROUP[config["model_preset"]]
    has_vad = config.get("use_vad_filter",False)
    requires_fw = group=="whisper" or has_vad
    ort = None
    if group == "haas-cuda":
        major = str(facts.get("cuda") or "").split(".")[0]
        version = {"12":"1.26.0","13":"1.32.0"}.get(major)
        if not version:
            raise RuntimeError("Haas GPU requires PyTorch CUDA 12 or 13, no fallback.")
        ort = ("onnxruntime-gpu", version)
    elif group == "haas-cpu" or requires_fw:
        ort = ("onnxruntime","1.26.0")
    requirements = []
    no_deps = []
    if group == "transformers":
        requirements.extend(["transformers[torch,audio]==5.27.1","soundfile>=0.13,<1","sentencepiece>=0.2,<1"])
    if group.startswith("haas-") and group!="haas-native":
        requirements.extend(["huggingface-hub>=2.4,<3","tokenizers>=0.21,<1"])
    if ort:
        # Resolve dependencies first without ever uninstalling an inherited ORT.
        requirements.append(f"{ort[0]}=={ort[1]}")
    if requires_fw:
        requirements.append("ctranslate2==4.9.5")
        if ort and ort[0]=="onnxruntime-gpu":
            # GPU ORT already provides CPUExecutionProvider for Silero. Never install the
            # CPU ORT distribution in this venv: two wheels own the same Python paths.
            no_deps.append("faster-whisper==1.2.1")
            requirements.extend(["av>=11,<20","huggingface-hub>=0.21,<3","tokenizers>=0.13,<1","tqdm>=4.66,<5"])
        else:
            requirements.append("faster-whisper==1.2.1")
    if config.get("input_mode","").startswith("url_"):
        requirements.append("yt-dlp[default]==2026.12.12")
    if config.get("gemini_enabled"):
        requirements.append("google-genai==3.12.0")
    ct2_cuda12 = group == "whisper" and sys.platform == "linux" and facts.get("device") == "cuda" and str(facts.get("cuda") or "").split(".")[0] == "13"
    if ct2_cuda12 and platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError("CUDA13 Whisper compatibility wheels require Linux x86_64; no fallback.")
    return {"group":group,"requirements":requirements,"ort":list(ort) if ort else None,
            "no_deps":no_deps,"requires_fw":bool(requires_fw),
            "ct2_cuda12":list(map(list, CT2_CUDA12_WHEELS)) if ct2_cuda12 else []}


def _write_json(path, data):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False)


def _read_json(path):
    with path.open("r",encoding="utf-8") as f:
        return json.load(f)


def _stop_process(proc):
    # Each child starts its own session, so cancellation also stops native subprocesses.
    if proc.poll() is not None and os.name!="posix":
        return
    try:
        if os.name=="posix":
            os.killpg(proc.pid,signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=10)
    except (ProcessLookupError,subprocess.TimeoutExpired):
        if proc.poll() is None:
            if os.name=="posix":
                try: os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError: pass
            else: proc.kill()
            proc.wait(timeout=10)


def _stream(command, env, *, redact=()):
    # Pipe combined logs, replacing literal secret/URL values before displaying.
    proc=subprocess.Popen([str(x) for x in command],env=env,stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",
                          bufsize=1,start_new_session=(os.name=="posix"))
    try:
        for line in proc.stdout:
            for item in redact:
                if isinstance(item,str) and item:
                    line=line.replace(item,"[REDACTED]")
            print(line,end="",flush=True)
        code=proc.wait()
        if code:
            raise RuntimeError(f"Isolated process failed ({code}); no fallback was attempted.")
    except BaseException:
        _stop_process(proc)
        raise
    finally:
        if proc.stdout: proc.stdout.close()


def _worker(python, phase, config_path, result_path, env, *, facts_path=None, plan_path=None, redact=()):
    command=[python,"-I","-u",WORKER,phase,config_path,result_path]
    if facts_path is not None:
        command.extend(["--facts",facts_path])
    if plan_path is not None:
        command.extend(["--plan",plan_path])
    _stream(command,env,redact=redact)
    return _read_json(result_path)


def _python_path(envdir):
    return envdir / ("Scripts/python.exe" if os.name=="nt" else "bin/python")


def _pip(python, args, env):
    # The worker has already confirmed sys.prefix points to this venv. Do not invoke
    # the parent pip, use --user, uninstall, or force-reinstall arbitrary dependencies.
    _stream([python,"-I","-m","pip","--isolated","install","--no-input","--disable-pip-version-check",
             "--index-url","https://pypi.org/simple",*args],env)


def _install_dependencies(python, plan, facts, work, env):
    constraints=work/"constraints.txt"
    # Only package names/versions from validated runtime metadata; no URL requirements.
    protected=facts["protected"]
    lines=[]
    for name,version in sorted(protected.items()):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+",name) or not re.fullmatch(r"[A-Za-z0-9_.+!-]+",version):
            raise RuntimeError("Unexpected base dependency metadata.")
        lines.append(f"{name}=={version}")
    constraints.write_text("\n".join(lines)+"\n",encoding="utf-8")
    if plan["requirements"]:
        _pip(python,["--constraint",constraints,*plan["requirements"]],env)
    if plan["ort"]:
        name,version=plan["ort"]
        # Install the one chosen distribution locally even if an equal version is
        # inherited from the system. --no-deps prevents touching inherited PyTorch.
        _pip(python,["--ignore-installed","--no-deps",f"{name}=={version}"],env)
    if plan["no_deps"]:
        _pip(python,["--ignore-installed","--no-deps",*plan["no_deps"]],env)
    if plan.get("ct2_cuda12"):
        if plan["group"] != "whisper" or plan["ct2_cuda12"] != list(map(list, CT2_CUDA12_WHEELS)):
            raise RuntimeError("Unexpected CUDA12 sidecar plan.")
        target=work/"venv"/"ct2_cuda12"
        if target.exists():
            raise RuntimeError("Unexpected preexisting CT2 CUDA12 sidecar.")
        pinned=work/"ct2-cuda12-wheels.txt"
        pinned.write_text("".join(f"{name}=={version} --hash=sha256:{digest}\n" for name,version,digest in CT2_CUDA12_WHEELS),encoding="utf-8")
        # Not in Python site-packages: never changes inherited/locally protected metadata.
        _pip(python,["--target",target,"--only-binary=:all:","--no-deps","--require-hashes","-r",pinned],env)


def _ct2_worker_env(python, plan, work, env):
    if not plan.get("ct2_cuda12"):
        return env.copy()
    if plan["group"] != "whisper" or plan["ct2_cuda12"] != list(map(list, CT2_CUDA12_WHEELS)):
        raise RuntimeError("Unexpected CUDA12 sidecar plan.")
    sidecar=work/"venv"/"ct2_cuda12"
    target=sidecar.resolve(strict=True)
    if not target.is_relative_to((work/"venv").resolve()) or sidecar.is_symlink():
        raise RuntimeError("CT2 sidecar must be inside its own venv.")
    actual=[(re.sub(r"[-_.]+","-",d.metadata["Name"]).lower(),d.version) for d in md.distributions(path=[str(target)])]
    if sorted(actual) != sorted((name,version) for name,version,_ in CT2_CUDA12_WHEELS):
        raise RuntimeError("Unexpected pinned CT2 CUDA12 sidecar distributions.")
    libs=[]
    for relative in CT2_CUDA12_SONAMES:
        p=target/relative
        if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(target):
            raise RuntimeError("Pinned CT2 CUDA12 library missing or invalid.")
        if str(p.parent) not in libs:
            libs.append(str(p.parent))
    child=env.copy()
    prior=child.get("LD_LIBRARY_PATH","")
    child["LD_LIBRARY_PATH"]=os.pathsep.join(libs+([prior] if prior else []))
    # Check the exact SONAMEs resolve from the intended sidecar in a disposable child,
    # before importing CT2 or loading any model. Do not mutate the parent linker env.
    _stream([python,"-I","-c",
             'import ctypes,sys,pathlib; root=pathlib.Path(sys.argv[1]).resolve(); '
             'names=sys.argv[2:]; handles=[ctypes.CDLL(pathlib.Path(n).name) for n in names]; '
             'maps=pathlib.Path("/proc/self/maps").read_text(); '
             'assert all(str(root/n) in maps for n in names), "CT2 CUDA12 loaded from wrong location"; '
             'print("CT2 CUDA12 sidecar: 3 native libraries verified")',target,*CT2_CUDA12_SONAMES],child)
    return child



def launch(config, *, gemini_key=None, plan_only=False):
    """Validate offline, then run only in a fresh isolated venv. Returns run stats or plan."""
    config=_validate_config_dict(config)
    if not isinstance(plan_only,bool):
        raise TypeError("plan_only must be a boolean.")
    enabled=config.get("gemini_enabled",False)
    if gemini_key is not None and (not enabled or plan_only):
        raise ValueError("Pass a Gemini key only for an explicitly enabled non-plan run.")
    if gemini_key is not None and not isinstance(gemini_key,str):
        raise TypeError("Gemini key must be text or None.")
    if isinstance(gemini_key,str) and not gemini_key.strip():
        gemini_key=None
    if sys.version_info < (3,11):
        raise RuntimeError("Python 3.11+ is required.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FFmpeg and FFprobe are required in the base runtime.")
    env=_sanitize_env()
    redact=[config.get("video_url",""),config.get("gemini_prompt",""),gemini_key]
    # Per-run venv, not reused across backend groups (eliminates stale site-packages).
    # TemporaryDirectory is private and cleaned after cancellation/failure/success.
    with tempfile.TemporaryDirectory(prefix="koeflux-"+PRESET_GROUP[config["model_preset"]]+"-") as tmp:
        work=Path(tmp)
        config_path=work/"config.json"
        _write_json(config_path,config)
        facts_path=work/"base.json"
        facts=_worker(sys.executable,"preflight",config_path,facts_path,env,redact=redact)
        plan=dependency_plan(config,facts)
        if plan_only:
            return {"mode":"plan","group":plan["group"],"device":facts["device"],
                    "python":facts["python"],"cuda":facts.get("cuda"),"dependencies":plan,
                    "media_processed":False,"installed":False}
        plan_path=work/"plan.json"
        _write_json(plan_path,plan)
        envdir=work/"venv"
        # Colab may omit or break ensurepip. Reuse the shipped pip module, not the
        # base interpreter's install target; provenance is checked before any pip.
        _stream([sys.executable,"-I","-m","venv","--system-site-packages","--without-pip",envdir],env)
        python=_python_path(envdir)
        # Verify interpreter provenance before permitting any pip call.
        _worker(python,"provenance",config_path,work/"provenance.json",env,facts_path=facts_path,redact=redact)
        _stream([python,"-I","-c",
                 'import sys,sysconfig,pathlib,pip; p=pathlib.Path(sys.prefix).resolve(); '
                 'assert p!=pathlib.Path(sys.base_prefix).resolve(); '
                 'assert all(pathlib.Path(sysconfig.get_path(k)).resolve().is_relative_to(p) '
                 'for k in ("purelib","platlib")); print("Isolated pip", pip.__version__)'],env)
        _install_dependencies(python,plan,facts,work,env)
        worker_env=_ct2_worker_env(python,plan,work,env)
        _worker(python,"verify",config_path,work/"verify.json",worker_env,facts_path=facts_path,plan_path=plan_path,redact=redact)
        run_env=worker_env.copy()
        if enabled and gemini_key:
            run_env["KOEFLUX_GEMINI_API_KEY"]=gemini_key
        try:
            result=_worker(python,"run",config_path,work/"result.json",run_env,
                           facts_path=facts_path,plan_path=plan_path,redact=redact)
        finally:
            run_env.pop("KOEFLUX_GEMINI_API_KEY",None)
        expected={"completed","skipped","failed","gemini_failed"}
        if type(result) is not dict or set(result)!=expected or any(type(v) is not int or v<0 for v in result.values()):
            raise RuntimeError("Invalid isolated worker statistics.")
        return result