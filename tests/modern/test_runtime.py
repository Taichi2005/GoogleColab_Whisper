import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch, Mock

from koeflux_colab import launcher as L
from koeflux_colab import worker as W

BASE={"device":"cuda","python":[3,13,17],"cuda":"13.0","protected":{"torch":"2.14.1+cu130","numpy":"2.5.5"}}
STATS={"completed":1,"skipped":2,"failed":0,"gemini_failed":0}

def cfg(**kw):
    return dict(model_preset="haas-ja-v1.5",input_mode="drive_all",input_dir="/content/drive/in",
                output_dir="/content/drive/out",gemini_enabled=False,**kw)


class IsolationQA(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        self.work=None
    def _worker(self,python,phase,config_path,result_path,env,**kwargs):
        self.calls.append((phase,dict(env),json.loads(config_path.read_text("utf-8"))))
        self.work=config_path.parent
        if phase=="preflight": return BASE
        if phase=="run": return STATS
        return {"ok":True}
    def _launch(self, config, **kw):
        with patch.object(L.shutil,"which",return_value="/bin/mock"),patch.object(L,"_worker",side_effect=self._worker),patch.object(L,"_stream") as stream,patch.object(L,"_install_dependencies") as install:
            result=L.launch(config,**kw)
            return result,stream,install

    def test_all_twenty_presets_routing(self):
        self.assertEqual(len(L.PRESET_GROUP),20)
        for preset in L.PRESET_GROUP:
            plan=L.dependency_plan(dict(model_preset=preset,input_mode="drive_all"),BASE)
            self.assertTrue(plan["group"])
            if preset=="haas-ja-v1.5": self.assertEqual(plan["ort"],["onnxruntime-gpu","1.32.0"])
            if preset=="haas-ja-v1.5-int8": self.assertEqual(plan["ort"],["onnxruntime","1.26.0"])
    def test_ct2_cuda12_sidecar_only_linux_gpu_cuda13_whisper(self):
        with patch.object(L.sys,"platform","linux"),patch.object(L.platform,"machine",return_value="x86_64"):
            for model in L.PRESET_GROUP:
                plan=L.dependency_plan(dict(model_preset=model),BASE)
                self.assertEqual(bool(plan["ct2_cuda12"]),L.PRESET_GROUP[model]=="whisper")
            plan=L.dependency_plan(dict(model_preset="whisper-large-v3-turbo"),dict(BASE,cuda="12.6"))
            self.assertEqual(plan["ct2_cuda12"],[])
            plan=L.dependency_plan(dict(model_preset="whisper-large-v3-turbo"),dict(BASE,device="cpu"))
            self.assertEqual(plan["ct2_cuda12"],[])
            with patch.object(L.platform,"machine",return_value="aarch64"),self.assertRaises(RuntimeError):
                L.dependency_plan(dict(model_preset="whisper-large-v3-turbo"),BASE)
        with patch.object(L.sys,"platform","win32"):
            self.assertEqual(L.dependency_plan(dict(model_preset="whisper-large-v3-turbo"),BASE)["ct2_cuda12"],[])

    def test_ct2_sidecar_hashed_install_and_child_env(self):
        with patch.object(L.sys,"platform","linux"),patch.object(L.platform,"machine",return_value="x86_64"):
            plan=L.dependency_plan(dict(model_preset="whisper-large-v3-turbo"),BASE)
        with tempfile.TemporaryDirectory() as tmp,patch.object(L,"_pip") as pip:
            work=Path(tmp); python=work/"venv/bin/python"
            L._install_dependencies(python,plan,BASE,work,{})
            args=pip.call_args_list[-1].args[1]
            self.assertEqual(args[:2],["--target",work/"venv/ct2_cuda12"])
            self.assertIn("--require-hashes",args); self.assertIn("--no-deps",args); self.assertIn("--only-binary=:all:",args)
            pinned=Path(args[-1]).read_text()
            for name,version,digest in L.CT2_CUDA12_WHEELS:
                self.assertIn(f"{name}=={version} --hash=sha256:{digest}",pinned)
            target=work/"venv/ct2_cuda12"
            for rel in L.CT2_CUDA12_SONAMES:
                lib=target/rel; lib.parent.mkdir(parents=True,exist_ok=True); lib.write_bytes(b"fixture")
            dists=[types.SimpleNamespace(metadata={"Name":n},version=v) for n,v,_ in L.CT2_CUDA12_WHEELS]
            env={"LD_LIBRARY_PATH":"/base/lib"}
            with patch.object(L.md,"distributions",return_value=dists),patch.object(L,"_stream") as probe:
                child=L._ct2_worker_env(python,plan,work,env)
                self.assertEqual(env,{"LD_LIBRARY_PATH":"/base/lib"})
                self.assertEqual(child["LD_LIBRARY_PATH"],os.pathsep.join([str(target/"nvidia/cublas/lib"),str(target/"nvidia/cuda_runtime/lib"),"/base/lib"]))
                probe.assert_called_once()
                self.assertTrue(all(n in probe.call_args.args[0] for n in L.CT2_CUDA12_SONAMES))
                (target/L.CT2_CUDA12_SONAMES[-1]).unlink()
                with self.assertRaises(RuntimeError): L._ct2_worker_env(python,plan,work,env)
            with patch.object(L.md,"distributions",return_value=[]),self.assertRaises(RuntimeError):
                L._ct2_worker_env(python,plan,work,env)
            self.assertEqual(L._ct2_worker_env(python,dict(plan,ct2_cuda12=[]),work,env),env)
    def test_haas_vad_no_cpu_ort_wheel(self):
        plan=L.dependency_plan(dict(model_preset="haas-ja-v1.5",use_vad_filter=True),BASE)
        self.assertEqual(plan["no_deps"],["faster-whisper==1.2.1"])
        self.assertNotIn("faster-whisper==1.2.1",plan["requirements"])
        self.assertFalse(any(x.startswith("onnxruntime==") for x in plan["requirements"]))
        self.assertEqual(L.dependency_plan(dict(model_preset="haas-ja-v1.5"),dict(cuda="12.8"))["ort"],["onnxruntime-gpu","1.26.0"])
        with self.assertRaises(RuntimeError): L.dependency_plan(dict(model_preset="haas-ja-v1.5"),dict(cuda=None))
    def test_optional_dependency_routing(self):
        plan=L.dependency_plan(dict(model_preset="whisper-large-v3",input_mode="url_playlist",gemini_enabled=True),BASE)
        self.assertIn("faster-whisper==1.2.1",plan["requirements"])
        self.assertIn("yt-dlp[default]==2026.12.12",plan["requirements"])
        self.assertIn("google-genai==3.12.0",plan["requirements"])
        self.assertEqual(plan["ort"],["onnxruntime","1.26.0"])
    def test_plan_no_install_or_run_and_no_secret(self):
        result,stream,install=self._launch(cfg(),plan_only=True)
        self.assertEqual(result["mode"],"plan")
        self.assertEqual([x[0] for x in self.calls],["preflight"])
        self.assertFalse(result["installed"])
        stream.assert_not_called(); install.assert_not_called()
        self.assertFalse(self.work.exists())
    def test_run_provenance_before_install_verify_before_run(self):
        result,stream,install=self._launch(cfg())
        self.assertEqual(result,STATS)
        self.assertEqual([x[0] for x in self.calls],["preflight","provenance","verify","run"])
        self.assertEqual(stream.call_count, 2); install.assert_called_once()
        self.assertIn("--system-site-packages",stream.call_args_list[0].args[0])
        self.assertIn("--without-pip",stream.call_args_list[0].args[0])
        self.assertIn("sysconfig.get_path",stream.call_args_list[1].args[0][-1])
        self.assertIn("import sys,sysconfig,pathlib,pip",stream.call_args_list[1].args[0][-1])
        self.assertFalse(self.work.exists())
    def test_missing_inherited_pip_fails_closed(self):
        with patch.object(L.shutil,"which",return_value="/bin/mock"),patch.object(L,"_worker",side_effect=self._worker),patch.object(L,"_stream",side_effect=[None,RuntimeError("pip unavailable")]),patch.object(L,"_install_dependencies") as install:
            with self.assertRaises(RuntimeError): L.launch(cfg())
            self.assertEqual([x[0] for x in self.calls],["preflight","provenance"])
            install.assert_not_called()

    def test_optional_secret_only_run_no_config_leak(self):
        config=cfg(); config["gemini_enabled"]=True
        with patch.dict(os.environ,{"HF_TOKEN":"fake","API_KEY":"fake","PYTHONPATH":"fake"}):
            self._launch(config,gemini_key="test-fake-key")
        for phase,env,data in self.calls:
            self.assertEqual(env.get("KOEFLUX_GEMINI_API_KEY"),"test-fake-key" if phase=="run" else None)
            self.assertNotIn("HF_TOKEN",env)
            self.assertNotIn("API_KEY",env)
            self.assertNotIn("PYTHONPATH",env)
            self.assertNotIn("test-fake-key",json.dumps(data))
            self.assertEqual(env["HF_HUB_DISABLE_TELEMETRY"],"1")
    def test_enabled_missing_key_raw_asr_runs(self):
        config=cfg(); config["gemini_enabled"]=True
        result,_,_=self._launch(config)
        self.assertEqual(result,STATS)
        self.assertNotIn("KOEFLUX_GEMINI_API_KEY",self.calls[-1][1])
    def test_unknown_and_malformed_config_rejected(self):
        for kwargs in (dict(api_key="fake"),dict(allow_cpu=1),dict(batch_seconds=0),dict(beam_size=999),dict(gemini_mode="unknown")):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError,TypeError)):
                L._validate_config_dict(cfg(**kwargs))
    def test_preflight_failure_no_install(self):
        with patch.object(L.shutil,"which",return_value="/bin/mock"),patch.object(L,"_worker",side_effect=RuntimeError("GPU missing")),patch.object(L,"_stream") as stream,patch.object(L,"_install_dependencies") as install:
            with self.assertRaises(RuntimeError): L.launch(cfg())
            stream.assert_not_called(); install.assert_not_called()
    def test_install_plan_never_uninstall(self):
        plan=L.dependency_plan(dict(model_preset="haas-ja-v1.5",use_vad_filter=True),BASE)
        with tempfile.TemporaryDirectory() as tmp,patch.object(L,"_pip") as pip:
            L._install_dependencies(Path(tmp)/"venv/bin/python",plan,BASE,Path(tmp),{})
            commands=[str(c.args[1]) for c in pip.call_args_list]
            self.assertEqual(len(commands),3)
            self.assertTrue(any("onnxruntime-gpu==1.32.0" in c and "--no-deps" in c for c in commands))
            self.assertFalse(any("uninstall" in c or "onnxruntime==" in c for c in commands))
            self.assertIn("torch==2.14.1+cu130",(Path(tmp)/"constraints.txt").read_text())
    def test_worker_wrong_interpreter_rejects(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError): W._verify_provenance(BASE,Path(tmp)/"config.json")
    def test_worker_dual_ort_rejected(self):
        def dist(name): return types.SimpleNamespace(metadata={"Name":name},version="1.32.0")
        plan=L.dependency_plan(dict(model_preset="haas-ja-v1.5"),BASE)
        with patch.object(W.md,"distributions",return_value=[dist("onnxruntime"),dist("onnxruntime-gpu")]):
            with self.assertRaises(RuntimeError): W._verify_dependencies(plan,cfg())
    def test_worker_wrong_stats_rejected(self):
        def fake(*a,**k): return {"oops":True} if a[1]=="run" else self._worker(*a,**k)
        with patch.object(L.shutil,"which",return_value="/bin/mock"),patch.object(L,"_worker",side_effect=fake),patch.object(L,"_stream"),patch.object(L,"_install_dependencies"):
            with self.assertRaises(RuntimeError): L.launch(cfg())


if __name__=="__main__": unittest.main()
