"""Isolated worker entry; run with python -I -u worker.py PHASE ..."""
from __future__ import annotations

import argparse
import ctypes.util
import importlib.metadata as md
import json
import os
from pathlib import Path
import re
import shutil
import sys
import sysconfig

# -I excludes the project directory; import only the exact bootstrap/package parent.
PACKAGE_PARENT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PACKAGE_PARENT))

PROTECTED_RE=re.compile(r"^(?:torch|torchaudio|torchvision|numpy|triton|pytorch-triton|nvidia[-_].+)$",re.I)


def _read(path):
    with Path(path).open("r",encoding="utf-8") as f:
        return json.load(f)


def _write(path,data):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"w",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False)


def _dist_name(dist):
    return re.sub(r"[-_.]+","-",dist.metadata["Name"]).lower()


def _site_paths():
    return list(dict.fromkeys(str(Path(sysconfig.get_path(k)).resolve()) for k in ("purelib","platlib")))


def _protected():
    found={}
    for d in md.distributions():
        name=_dist_name(d)
        if PROTECTED_RE.fullmatch(name):
            found.setdefault(name,d.version)
    return found


def _facts(device):
    import torch
    import numpy as np
    return {"python":list(sys.version_info[:3]),"prefix":str(Path(sys.prefix).resolve()),
            "base_prefix":str(Path(sys.base_prefix).resolve()),
            "torch_path":str(Path(torch.__file__).resolve()),"torch_version":str(torch.__version__),
            "numpy_path":str(Path(np.__file__).resolve()),"numpy_version":str(np.__version__),
            "cuda":torch.version.cuda,"device":device,"protected":_protected()}


def _validate_device(config):
    from koeflux_colab import asr
    from koeflux_colab.runner import _validate_run_config
    cfg=_validate_run_config(dict(config))
    preset=cfg["model_preset"]
    backend=asr.ASR_PRESETS[preset][0]
    torch=asr.torch
    language=str(cfg.get("language","ja")).strip().lower()
    precision=cfg.get("precision","auto")
    available=bool(torch.cuda.is_available())
    device="cuda" if available else "cpu"
    if backend=="haas":
        device,_=asr._haas_settings(cfg)
    elif backend=="speechcpp":
        device,_=asr._speechcpp_settings(cfg)
        if sys.platform!="linux" or not shutil.which("unzip"):
            raise RuntimeError("speech.cpp requires Linux and unzip in this runtime.")
        if device=="vulkan" and (not ctypes.util.find_library("vulkan") or not available):
            raise RuntimeError("NVIDIA Vulkan runtime unavailable; select a compatible runtime or explicit CPU.")
    elif backend=="haas_fast_native":
        asr.validate_haas_fast_config(cfg)
        device="cuda"
    elif backend=="kitsune":
        device,_=asr._kitsune_settings(cfg)
    elif backend in {"granite","nemo"}:
        *_,device,_=asr.validate_expanded_granite_nemo(cfg)
        if backend=="nemo" and (sys.platform!="linux" or sys.version_info < (3,12)):
            raise RuntimeError("NeMo 3.1.1 requires Linux Python 3.12+.")
    else:
        if device=="cpu" and cfg.get("allow_cpu") is not True:
            raise RuntimeError("GPU not found; explicitly enable CPU or select GPU.")
        if language!="auto" and not re.fullmatch(r"[a-z]{2}",language):
            raise ValueError("Language must be auto or two-letter language code.")
        if backend=="cohere":
            if language!="auto" and language not in asr.COHERE_LANGUAGES:
                raise ValueError("Cohere language unavailable.")
            allowed={"auto","float32"} if device=="cpu" else {"auto","float16","float32","bfloat16"}
            if precision not in allowed:
                raise ValueError("Unsupported Cohere precision for selected device.")
        elif backend=="whisper":
            if preset=="kotoba-whisper-v2.0" and language!="ja":
                raise ValueError("Kotoba requires ja.")
            allowed={"auto","float32","int8"} if device=="cpu" else {"auto","float16","float32","int8","int8_float16","bfloat16"}
            if precision not in allowed:
                raise ValueError("Unsupported Whisper precision for selected device.")
    if device in {"cuda","vulkan"}:
        if not available:
            raise RuntimeError("GPU not available; no automatic fallback.")
        if precision=="bfloat16" and not asr._native_bf16():
            raise RuntimeError("Native BF16 is unavailable on this GPU.")
        # Confirm actual CUDA execution and synchronization before package or model downloads.
        with torch.no_grad():
            x=torch.ones((2,2),device="cuda:0",dtype=torch.float32)
            y=x@x
            if y.device.type!="cuda" or float(y[0,0].item())!=2.0:
                raise RuntimeError("CUDA computation probe failed.")
            del x,y
        torch.cuda.empty_cache()
        if backend=="haas" and str(torch.version.cuda or "").split(".")[0] not in {"12","13"}:
            raise RuntimeError("Haas GPU requires CUDA 12/13.")
    return device


def _verify_provenance(base,config_path):
    expected=Path(config_path).resolve().parent/"venv"
    prefix=Path(sys.prefix).resolve()
    executable=Path(sys.executable).absolute()
    if prefix!=expected.resolve() or prefix==Path(sys.base_prefix).resolve() or not executable.is_relative_to(expected.absolute()):
        raise RuntimeError("Refusing to install or run outside the requested venv.")
    if str(Path(sys.base_prefix).resolve())!=base["base_prefix"] or list(sys.version_info[:3])!=base["python"]:
        raise RuntimeError("Venv interpreter does not match base Python.")
    actual=_facts(base["device"])
    for k in ("torch_path","torch_version","numpy_path","numpy_version","cuda"):
        if actual[k]!=base[k]:
            raise RuntimeError("Venv changed inherited PyTorch/NumPy/CUDA provenance.")
    local=[_dist_name(d) for d in md.distributions(path=_site_paths())]
    if any(PROTECTED_RE.fullmatch(n) for n in local):
        raise RuntimeError("Protected PyTorch/NumPy/CUDA distributions were installed locally; refusing to run.")
    if actual["protected"]!=base["protected"]:
        raise RuntimeError("Protected dependency versions changed; refusing to run.")
    return {"ok":True,"prefix":str(prefix)}


def _verify_dependencies(plan, config):
    group=plan["group"]
    local=[_dist_name(d) for d in md.distributions(path=_site_paths())]
    local_ort={n for n in local if n in {"onnxruntime","onnxruntime-gpu"}}
    if plan["ort"]:
        name,version=plan["ort"]
        if local_ort!={name}:
            raise RuntimeError("Expected exactly one selected local ONNX Runtime distribution.")
        local_dists=[d for d in md.distributions(path=_site_paths()) if _dist_name(d)==name]
        if len(local_dists)!=1 or local_dists[0].version!=version:
            raise RuntimeError("Unexpected local ONNX Runtime metadata.")
        import onnxruntime as ort
        loaded=Path(ort.__file__).resolve()
        if not any(loaded.is_relative_to(Path(p)) for p in _site_paths()) or ort.__version__!=version:
            raise RuntimeError("ONNX module is not the selected isolated installation.")
        if name=="onnxruntime-gpu" and hasattr(ort,"preload_dlls"):
            ort.preload_dlls()
        providers=ort.get_available_providers()
        expected="CUDAExecutionProvider" if name=="onnxruntime-gpu" else "CPUExecutionProvider"
        if expected not in providers or (plan["requires_fw"] and "CPUExecutionProvider" not in providers):
            raise RuntimeError("Required ONNX provider unavailable; no fallback.")
    elif local_ort:
        raise RuntimeError("Unexpected local ONNX Runtime installation.")
    if group=="transformers":
        import transformers
        if transformers.__version__!="5.27.1":
            raise RuntimeError("Transformers version mismatch.")
    if plan["requires_fw"]:
        import faster_whisper, ctranslate2
        if md.version("faster-whisper")!="1.2.1" or md.version("ctranslate2")!="4.9.5":
            raise RuntimeError("Whisper dependency version mismatch.")
        if group=="whisper":
            from koeflux_colab import asr
            device="cuda" if asr.torch.cuda.is_available() else "cpu"
            precision=config.get("precision","auto")
            precision=("int8_float16" if device=="cuda" else "int8") if precision=="auto" else precision
            if precision not in ctranslate2.get_supported_compute_types(device):
                raise RuntimeError("Selected CTranslate2 precision is unavailable.")
    if config.get("input_mode","").startswith("url_") and md.version("yt-dlp")!="2026.12.12":
        raise RuntimeError("yt-dlp version mismatch.")
    if config.get("gemini_enabled") and md.version("google-genai")!="3.12.0":
        raise RuntimeError("Gemini dependency version mismatch.")
    return {"ok":True}


def main(argv=None):
    # The key exists only on the actual run process, not preflight/pip/verification.
    # Remove it immediately before imports or other child processes can inherit it.
    gemini_key=os.environ.pop("KOEFLUX_GEMINI_API_KEY",None)
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("preflight","provenance","verify","run"))
    p.add_argument("config")
    p.add_argument("result")
    p.add_argument("--facts")
    p.add_argument("--plan")
    args=p.parse_args(argv)
    cfg=_read(args.config)
    if args.phase!="run" and gemini_key is not None:
        raise RuntimeError("Unexpected credential in preparation process.")
    if args.phase=="preflight":
        result=_facts(_validate_device(cfg))
    elif args.phase=="provenance":
        result=_verify_provenance(_read(args.facts),args.config)
    elif args.phase in {"verify","run"}:
        base=_read(args.facts)
        plan=_read(args.plan)
        _verify_provenance(base,args.config)
        actual=_validate_device(cfg)
        if actual!=base["device"]:
            raise RuntimeError("Accelerator changed since preflight.")
        _verify_dependencies(plan,cfg)
        if args.phase=="verify":
            result={"ok":True}
        else:
            if not cfg.get("gemini_enabled") and gemini_key is not None:
                raise RuntimeError("Unexpected Gemini credential.")
            from koeflux_colab.runner import run_unified
            result=run_unified(cfg,install=False,gemini_key=gemini_key)
    _write(args.result,result)
    return 0


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        # No traceback (may contain private paths, signed media URLs or credentials).
        # Parent's streaming logger additionally removes exact secret/URL values.
        print(f"Worker error ({type(exc).__name__}): {exc}",file=sys.stderr,flush=True)
        raise SystemExit(1)