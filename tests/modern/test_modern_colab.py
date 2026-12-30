"""Offline independent modern-Colab regression suite. No real model/provider/network."""
import argparse
import base64
import io
import zipfile
import ast
import contextlib
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "unified" / "qa-deps"))
import numpy as np
import nbformat

PARSER = argparse.ArgumentParser()
PARSER.add_argument("--candidate", required=True, type=Path)
PARSER.add_argument("--source", required=True, type=Path, help="Parent directory of koeflux_colab")
PARSER.add_argument("--baseline", default=ROOT/"notebooks"/"archive"/"Whisper_Cohere_Unified_legacy_2026.12.29.ipynb", type=Path)
ARGS = PARSER.parse_args()
BASE_SHA = "4ced2f756a5442d72cc37d2f67540545cb8992cd1a1528a800045246a49ede0c"
assert hashlib.sha256(ARGS.baseline.read_bytes().replace(bytes([13,10]),bytes([10]))).hexdigest() == BASE_SHA
baseline = nbformat.read(ARGS.baseline, as_version=4)
candidate = nbformat.read(ARGS.candidate, as_version=4)
print("CANDIDATE SHA", hashlib.sha256(ARGS.candidate.read_bytes()).hexdigest())
nbformat.validate(candidate)
assert candidate.nbformat == 4 and candidate.nbformat_minor >= 5
ids = [cell.id for cell in candidate.cells]
assert len(ids) == len(set(ids)) and all(re.fullmatch(r"[-A-Za-z0-9_]{1,64}", i) for i in ids)
assert candidate.metadata.accelerator == "GPU"
for cell in candidate.cells:
    if cell.cell_type == "code":
        assert cell.outputs == [] and cell.execution_count is None
        compile(cell.source, cell.id, "exec")
print("PASS notebook schema, unique cell IDs, no embedded outputs, compile")
# Verify the self-contained module archive against all stage source files, without executing bootstrap.
boot = next(c.source for c in candidate.cells if c.cell_type=="code" and "_KOEFLUX_BUNDLE_SHA" in c.source)
constants={}
for stmt in ast.parse(boot).body:
    if isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name):
        name=stmt.targets[0].id
        if name in {"_KOEFLUX_B64","_KOEFLUX_BUNDLE_SHA","_KOEFLUX_FILE_SHA"}:
            constants[name]=ast.literal_eval(stmt.value)
bundle=base64.b64decode(constants["_KOEFLUX_B64"],validate=True)
assert hashlib.sha256(bundle).hexdigest()==constants["_KOEFLUX_BUNDLE_SHA"]
with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
    names=archive.namelist()
    assert len(names)==len(set(names))==7
    assert set(names)==set(constants["_KOEFLUX_FILE_SHA"])
    for name in names:
        assert re.fullmatch(r"koeflux_colab/[A-Za-z_]+\.py",name)
        blob=archive.read(name)
        assert blob==(ARGS.source/name).read_bytes(),name
        assert hashlib.sha256(blob).hexdigest()==constants["_KOEFLUX_FILE_SHA"][name]
print("PASS embedded package exact source bytes, archive SHA and per-file hashes")

# Only evaluate form literal assignments; never execute mount/setup/launch cells.
def literal_form(nb):
    fields = {}
    options = {}
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for line in cell.source.splitlines():
            m = re.match(r"^([A-Za-z_]\w*)\s*=\s*(.*?)\s*#\s*@param\s*(.*)$", line)
            if not m:
                continue
            key, expr, annotation = m.groups()
            fields[key] = ast.literal_eval(expr)
            if annotation.startswith("["):
                options[key] = ast.literal_eval(annotation[:annotation.rfind("]")+1])
    return fields, options
oldfields, oldoptions = literal_form(baseline)
newfields, newoptions = literal_form(candidate)
assert oldfields, "baseline form unexpectedly missing"
mismatches = {key:(value,newfields.get(key,"<missing>")) for key,value in oldfields.items()
              if key != "gemini_model" and (key not in newfields or value != newfields[key])}
assert not mismatches, mismatches
for key, choices in oldoptions.items():
    assert choices == newoptions[key], (key, choices, newoptions.get(key))
assert newfields["gemini_model"] == "gemini-helium" and newfields["gemini_custom_model"] == ""
assert newoptions["gemini_model"] == ["gemini-helium","gemini-4-neon","gemini-4-carbon","gemini-4-hydrogen","gemini-3.8-flash","gemini-3.5-flash-lite","gemini-flash-latest"]
assert newfields["model_preset"] == "haas-ja-v1.5"
assert newfields["language"] == "ja"
assert newfields["allow_cpu"] is False and newfields["gemini_enabled"] is False
assert "noncommercial_research_confirmed" not in newfields
print("PASS all",len(oldfields),"legacy form default values and dropdowns",sorted(set(newfields)-set(oldfields)))

# Stub only torch and optional dependencies. Module-local imports must all be explicit.
fake_cuda = NS(is_available=lambda: True, is_bf16_supported=lambda **kw: False,
               get_device_capability=lambda *args:(7,5), get_device_name=lambda *args:"T4",
               empty_cache=lambda:None, OutOfMemoryError=type("OutOfMemoryError",(RuntimeError,),{}),
               device_count=lambda:1)
fake_torch=NS(cuda=fake_cuda, version=NS(cuda="12.6"), float32="float32", float16="float16",
              bfloat16="bfloat16", inference_mode=contextlib.nullcontext)
sys.modules["torch"]=fake_torch
# Baseline code cells loaded into original shared namespace (no setup, Drive, run).
old = {"__name__":"baseline_qa"}
for cell in baseline.cells:
    if cell.metadata.get("id") in {"asr","sources","outputs","runner"}:
        exec(compile(cell.source,cell.metadata["id"],"exec"),old)
sys.path.insert(0,str(ARGS.source.resolve()))
A=importlib.import_module("koeflux_colab.asr")
S=importlib.import_module("koeflux_colab.sources")
O=importlib.import_module("koeflux_colab.outputs")
R=importlib.import_module("koeflux_colab.runner")
L=importlib.import_module("koeflux_colab.launcher")
W=importlib.import_module("koeflux_colab.worker")
assert len(old["ASR_PRESETS"])==20
assert A.ASR_PRESETS == old["ASR_PRESETS"]
assert list(A.ASR_PRESETS)==list(old["ASR_PRESETS"])
assert set(newoptions["model_preset"]) == set(A.ASR_PRESETS)
print("PASS all 20 exact preset registry entries and ordering")
for mod in (A,S,O,R,L,W):
    src=Path(mod.__file__).read_text(encoding="utf8")
    compile(src,mod.__name__,"exec")
    # scan for accidental workstation paths / credentials
    for pattern in (r"\bgh[pousr]_[A-Za-z0-9]{30,}",r"\bhf_[A-Za-z0-9]{30,}",r"AIza[A-Za-z0-9_-]{30,}",
                    r"-----BEGIN [A-Z ]+PRIVATE KEY-----",r"C:[\\/]Users[\\/]",r"@gmail\.com"):
        assert not re.search(pattern,src,re.I),(mod.__name__,pattern)
print("PASS module import/compile and secret scan")

def cfg(d, **kw):
    return {**oldfields, "input_dir":str(d/"input"),"output_dir":str(d/"output"),
            "gemini_dir":str(d/"gem"),"download_dir":str(d/"downloads"),**kw}

class QA(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.d=Path(self.tmp.name)
        (self.d/"input").mkdir()
        self.conf=cfg(self.d)
    def tearDown(self):
        self.tmp.cleanup()

    def test_all_config_and_identity(self):
        for preset, info in A.ASR_PRESETS.items():
            c=dict(self.conf,model_preset=preset)
            # experimental native requires explicit opt-in, model settings are checked separately.
            if preset.endswith("fast-experimental"):
                c["haas_fast_opt_in"]=True
            for fmt in oldoptions["output_format"]:
                variant=dict(c,output_format=fmt)
                try:
                    expected=old["_validate_run_config"](dict(variant))
                except (ValueError,RuntimeError) as exc:
                    with self.assertRaises(type(exc)):
                        R._validate_run_config(dict(variant))
                else:
                    self.assertEqual(expected,R._validate_run_config(dict(variant)))
                job={"title":"fixture","stem":"fixture","key":"fixture","kind":"drive"}
                self.assertEqual(old["output_paths"](job,variant),O.output_paths(job,variant))
                self.assertEqual(old["gemini_output_path"](job,variant),O.gemini_output_path(job,variant))

    def test_invalid_config_before_provider(self):
        for change in ({"input_mode":"bogus"},{"output_format":"bogus"},{"input_dir":self.conf["output_dir"]},
                       {"input_mode":"url_single","authorized_url":False},
                       {"gemini_enabled":True,"gemini_dir":self.conf["input_dir"]},
                       {"model_preset":"not-a-preset"}):
            invalid=dict(self.conf,**change)
            with patch.object(R,"discover_jobs",side_effect=AssertionError("source side effect")), patch.object(R,"load_engine",side_effect=AssertionError("model side effect")):
                with self.assertRaises((ValueError,RuntimeError,KeyError)):
                    R.run_unified(invalid,install=False)
        self.assertFalse((self.d/"output").exists())

    def test_cpu_optin(self):
        with patch.object(fake_cuda,"is_available",return_value=False):
            for preset in ("haas-ja-v1.5","haas-ja-v1.5-int8"):
                c=dict(self.conf,model_preset=preset,allow_cpu=False)
                with self.assertRaises((ValueError,RuntimeError)):
                    A._haas_settings(c)
            provider,_=A._haas_settings(dict(self.conf,model_preset="haas-ja-v1.5-int8",allow_cpu=True))
            self.assertEqual(provider,"cpu")
        c=dict(self.conf,model_preset="haas-ja-v1.5-q6k",speechcpp_device="cpu",allow_cpu=False)
        with self.assertRaises((ValueError,RuntimeError)):
            A._speechcpp_settings(c)
        A._speechcpp_settings(dict(c,allow_cpu=True))

    def test_source_paths_and_playlist(self):
        (self.d/"input"/"b.wav").write_bytes(b"b")
        (self.d/"input"/"a.mp4").write_bytes(b"a")
        (self.d/"input"/"ignore.txt").write_bytes(b"t")
        actual=S.discover_jobs(dict(self.conf))
        expected=old["discover_jobs"](dict(self.conf))
        self.assertEqual([{k:j[k] for k in e} for j,e in zip(actual,expected)],expected)
        self.assertEqual([j["title"] for j in actual],["a.mp4","b.wav"])
        self.assertEqual(S.materialize_job(actual[0],self.d,self.conf),self.d/"input"/"a.mp4")
        for bad in ("../evil.wav","a/b.wav",".."):
            with self.assertRaises(ValueError):
                S.discover_jobs(dict(self.conf,input_mode="drive_single",specific_filename=bad))
        for url in ("file:///etc/passwd","http://127.0.0.1/a","http://localhost/x","https://u:password@example.com/file"):
            with self.assertRaises(ValueError): S._source_url(url)

    def test_outputs_srt_and_gemini(self):
        job={"stem":"fixture","title":"fixture","id":"url:https://example.com/test?secret=PRIVATE","url":"https://example.com/test?secret=PRIVATE"}
        result=dict(text="Hello world.",segments=[(0,.5,"Hello"),(.5,1,"world.")],language="en",
                    duration=1.4,warnings=[],model_id="fixture",precision="float16",timestamp_kind="coarse_clip")
        c=dict(self.conf,output_format="all")
        expected=old["make_srt"](result)
        self.assertEqual(expected,O.make_srt(result))
        paths=O.save_outputs(job,result,c)
        self.assertEqual(set(paths),{"txt","timed_txt","srt","metadata"})
        self.assertNotIn("PRIVATE",paths["metadata"].read_text("utf8"))
        original=paths["txt"].read_bytes()
        O.save_outputs(job,dict(result,text="changed"),c)
        self.assertEqual(paths["txt"].read_bytes(),original)
        gcfg=dict(c,gemini_enabled=True,gemini_mode="translate_srt",gemini_target_language="French")
        fake=NS(models=NS(generate_content=lambda **kwargs:NS(text=expected,candidates=[NS(finish_reason="STOP")])))
        self.assertTrue(O.run_gemini(job,result,gcfg,paths,client=fake).is_file())
        bad=NS(models=NS(generate_content=lambda **kwargs:NS(text=expected.replace("00:00:00,000","00:00:00,001"),candidates=[NS(finish_reason="STOP")])))
        with self.assertRaises((ValueError,RuntimeError)):
            O.run_gemini(job,result,dict(gcfg,overwrite=True),paths,client=bad)

    def test_real_pcm_and_timestamps(self):
        media=self.d/"input"/"synthetic.wav"
        subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-f","lavfi","-i",
                        "sine=frequency=600:sample_rate=16000:duration=65.25","-y",str(media)],check=True)
        for backend,limit in (("speechcpp",30),("kitsune",8),("granite",30),("nemo",30),("haas_fast_native",30)):
            calls=[]
            def infer(clip,mode):
                calls.append((len(clip),mode,clip.dtype)); return "test"
            engine=dict(backend=backend,model_id="fixture",model_preset="fixture",language="ja",precision="float32",
                        clip_transcribe=infer,max_clip_seconds=limit,timestamp_kind="coarse_clip",provider="fixture",warnings=[])
            result=A.transcribe_media(media,engine,dict(self.conf,need_timestamps=True,batch_seconds=180,use_vad_filter=False,
                                                        transcript_mode="clean"))
            self.assertEqual(sum(n for n,_,_ in calls),1044000)
            self.assertTrue(all(0<n<=limit*16000 and mode=="clean" and dtype==np.float32 for n,mode,dtype in calls))
            seg=result["segments"]
            self.assertAlmostEqual(seg[0][0],0)
            self.assertAlmostEqual(seg[-1][1],65.25)
            self.assertTrue(all(math.isclose(a[1],b[0],abs_tol=1e-7) for a,b in zip(seg,seg[1:])))
            self.assertEqual(result["timestamp_kind"],"coarse_clip")

    def test_worker_cleanup_runner(self):
        for f in ("one.wav","two.wav"):
            (self.d/"input"/f).write_bytes(b"fixture")
        closed=[]
        engine=dict(close=lambda:closed.append("close"))
        result=dict(text="x",segments=[(0,1,"x")],language="ja",duration=1,warnings=[],model_id="test",precision="float32",timestamp_kind="coarse_clip")
        def transcribe(path,*args):
            if path.name=="two.wav":raise RuntimeError("fixture")
            return result
        with patch.object(R,"load_engine",return_value=engine), patch.object(R,"transcribe_media",side_effect=transcribe), patch.object(R,"_media_duration",return_value=1):
            stats=R.run_unified(dict(self.conf,overwrite=True),install=False)
        self.assertEqual(stats["completed"],1)
        self.assertEqual(stats["failed"],1)
        self.assertEqual(closed,["close"])


    def test_launcher_all_groups_and_isolation(self):
        facts={"device":"cuda","python":"3.12.0","cuda":"12.6","protected":{"torch":"2.11.0+cu126"}}
        for preset in A.ASR_PRESETS:
            plan=L.dependency_plan(dict(self.conf,model_preset=preset),facts)
            self.assertEqual(plan["group"],L.PRESET_GROUP[preset])
            if preset=="haas-ja-v1.5":
                self.assertEqual(plan["ort"],["onnxruntime-gpu","1.26.0"])
            elif preset=="haas-ja-v1.5-int8" or preset.startswith(("whisper-","kotoba-")):
                self.assertEqual(plan["ort"],["onnxruntime","1.26.0"])
            else:
                self.assertIsNone(plan["ort"])
        plan=L.dependency_plan(dict(self.conf,use_vad_filter=True),dict(facts,cuda="13.0"))
        self.assertEqual(plan["ort"],["onnxruntime-gpu","1.32.0"])
        self.assertIn("faster-whisper==1.2.1",plan["no_deps"])
        self.assertNotIn("onnxruntime==1.26.0",plan["requirements"])
        traces=[]
        config_paths=[]
        def fake_worker(python,phase,config_path,result_path,env,**kwargs):
            traces.append(phase)
            config_paths.append(Path(config_path))
            self.assertTrue(Path(config_path).is_file())
            self.assertNotIn("FAKE_API_KEY",env)
            self.assertNotIn("GEMINI_API_KEY",env)
            self.assertNotIn("secret-value",Path(config_path).read_text(encoding="utf8"))
            if phase=="preflight":return facts
            if phase=="run":
                self.assertEqual(env.get("KOEFLUX_GEMINI_API_KEY"),"secret-value")
                return dict(completed=1,skipped=0,failed=0,gemini_failed=0)
            self.assertNotIn("KOEFLUX_GEMINI_API_KEY",env)
            return {}
        def fake_stream(command,env,**kwargs):
            if "venv" in command:
                traces.append("venv")
                self.assertIn("--system-site-packages",command)
                self.assertIn("--without-pip",command)
            else:
                traces.append("pip-provenance")
                self.assertIn("sysconfig.get_path",command[-1])
                self.assertIn("import sys,sysconfig,pathlib,pip",command[-1])
            self.assertNotIn("KOEFLUX_GEMINI_API_KEY",env)
        def fake_install(python,plan,facts,work,env):
            traces.append("install")
            self.assertTrue(Path(python).is_relative_to(work))
            self.assertNotEqual(str(python),sys.executable)
            self.assertNotIn("KOEFLUX_GEMINI_API_KEY",env)
        with patch.dict(os.environ,{"FAKE_API_KEY":"secret-value","GEMINI_API_KEY":"other"}), \
             patch.object(L,"_worker",side_effect=fake_worker), patch.object(L,"_stream",side_effect=fake_stream), patch.object(L,"_install_dependencies",side_effect=fake_install):
            result=L.launch(self.conf,plan_only=True)
            self.assertEqual(traces,["preflight"])
            self.assertFalse(result["media_processed"])
            self.assertFalse(result["installed"])
            traces.clear()
            result=L.launch(dict(self.conf,gemini_enabled=True),gemini_key="secret-value")
            self.assertEqual(traces,["preflight","venv","provenance","pip-provenance","install","verify","run"])
            self.assertEqual(result["completed"],1)
        self.assertTrue(all(not p.exists() for p in config_paths))
        self.assertFalse((self.d/"output").exists())

    def test_launcher_preflight_fail_closed(self):
        with patch.object(L,"_worker",side_effect=RuntimeError("bad preflight")), patch.object(L,"_stream",side_effect=AssertionError("venv ran")), patch.object(L,"_install_dependencies",side_effect=AssertionError("pip ran")):
            with self.assertRaises(RuntimeError):
                L.launch(self.conf)
        with patch.object(L,"_worker",side_effect=AssertionError("preflight ran")):
            with self.assertRaises(TypeError): L.launch(dict(self.conf,gemini_enabled=True),gemini_key=123)
            with self.assertRaises(ValueError): L.launch(dict(self.conf,gemini_key="secret"))
            with self.assertRaises(ValueError): L.launch(self.conf,gemini_key="secret",plan_only=True)

    def test_worker_real_preflight_contract_mock_cuda(self):
        class Tensor:
            device=NS(type="cuda",index=0)
            def __matmul__(self,other):return self
            def __getitem__(self,key):return self
            def item(self):return 2.0
        # Run actual device-validation code; only emulate CUDA arithmetic and Linux capability.
        with patch.object(fake_torch,"no_grad",contextlib.nullcontext,create=True), patch.object(fake_torch,"ones",return_value=Tensor(),create=True):
            with patch.object(W.sys,"platform","linux"), patch.object(W.shutil,"which",return_value="/mock/unzip"), patch.object(W.ctypes.util,"find_library",return_value="libvulkan.so"):
                for preset in A.ASR_PRESETS:
                    if preset.endswith("fast-experimental"):
                        continue  # platform/driver-specific helper tested independently by ASR agent.
                    c=dict(self.conf,model_preset=preset,allow_cpu=preset.endswith("-int8"))
                    actual=W._validate_device(c)
                    expected="cpu" if preset.endswith("-int8") else ("vulkan" if A.ASR_PRESETS[preset][0]=="speechcpp" else "cuda")
                    self.assertEqual(actual,expected,preset)
            with patch.object(fake_cuda,"is_available",return_value=False):
                with self.assertRaises(RuntimeError): W._validate_device(self.conf)
                self.assertEqual(W._validate_device(dict(self.conf,model_preset="haas-ja-v1.5-int8",allow_cpu=True)),"cpu")

    def test_worker_pops_secret_before_runner(self):
        config=self.d/"config.json"
        facts=self.d/"facts.json"
        plan=self.d/"plan.json"
        result=self.d/"result.json"
        config.write_text(json.dumps(dict(self.conf,gemini_enabled=True)),encoding="utf8")
        facts.write_text(json.dumps({"device":"cuda"}),encoding="utf8")
        plan.write_text("{}",encoding="utf8")
        def fake_run(conf,*,install,gemini_key):
            self.assertNotIn("KOEFLUX_GEMINI_API_KEY",os.environ)
            self.assertEqual(gemini_key,"private-fixture-key")
            self.assertFalse(install)
            return dict(completed=1,skipped=0,failed=0,gemini_failed=0)
        with patch.dict(os.environ,{"KOEFLUX_GEMINI_API_KEY":"private-fixture-key"}), patch.object(W,"_verify_provenance"), patch.object(W,"_validate_device",return_value="cuda"), patch.object(W,"_verify_dependencies"), patch.object(R,"run_unified",side_effect=fake_run):
            self.assertEqual(W.main(["run",str(config),str(result),"--facts",str(facts),"--plan",str(plan)]),0)
        self.assertNotIn("private-fixture-key",result.read_text(encoding="utf8"))
        self.assertEqual(json.loads(result.read_text(encoding="utf8"))["completed"],1)

    def test_missing_gemini_keeps_transcript(self):
        (self.d/"input"/"one.wav").write_bytes(b"fixture")
        engine=dict(close=lambda:None)
        result=dict(text="x",segments=[(0,1,"x")],language="ja",duration=1,warnings=[],model_id="test",precision="float32",timestamp_kind="coarse_clip")
        with patch.object(R,"load_engine",return_value=engine), patch.object(R,"transcribe_media",return_value=result), patch.object(R,"_media_duration",return_value=1), patch.object(R,"open_gemini_client",side_effect=AssertionError("no API key; must not contact Gemini")):
            stats=R.run_unified(dict(self.conf,overwrite=True,gemini_enabled=True),install=False,gemini_key=None)
        self.assertEqual(stats["completed"],1)
        self.assertEqual(stats["failed"],0)
        self.assertEqual(stats["gemini_failed"],1)
        self.assertTrue(list((self.d/"output").glob("*.txt")))
if __name__=="__main__":
    unittest.main(argv=[sys.argv[0]],verbosity=2)
