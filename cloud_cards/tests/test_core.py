"""Offline core tests: real local FFmpeg + synthetic WAV; all ASR/GPU calls mock."""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import subprocess
import types
import unittest
import wave
from unittest.mock import patch
import numpy as np
from koeflux_cloud import core


class FakeCuda:
    def device(self,index):
        return contextlib.nullcontext()
    def empty_cache(self):
        pass


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.path=Path(self.temp.name)
        self.sample=self.path/"example.wav"
        # 35 seconds with repeating tone; all samples are synthetic (not speech).
        t=np.arange(35*core.SAMPLE_RATE)
        wave_pcm=(np.sin(t*2*np.pi*300/core.SAMPLE_RATE)*1000).astype("<i2")
        with wave.open(str(self.sample),"wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(core.SAMPLE_RATE)
            w.writeframes(wave_pcm.tobytes())

    def tearDown(self):
        self.temp.cleanup()

    def test_actual_ffmpeg_preserves_samples(self):
        chunks=list(core._pcm_chunks(self.sample,30))
        self.assertEqual(sum(len(c) for c in chunks),35*16000)
        self.assertTrue(all(0<len(c)<=30*16000 for c in chunks))
        self.assertTrue(all(c.dtype==np.float32 for c in chunks))

    def test_validation(self):
        for preset in core.MODELS:
            self.assertEqual(core._validate_request(self.sample,self.path/"o",preset,"ja",1)[2],"ja")
        for bad in ("http://example.invalid/a.wav","https://example.invalid/a.mp3"):
            with self.assertRaises(ValueError):
                core._validate_request(bad,self.path/"o","haas-ja-v1.5","ja",0)
        with self.assertRaises(ValueError): core._validate_request(self.sample,self.path/"o","haas-ja-v1.5","en",0)
        for index in (True,-1,"0",0.5):
            with self.assertRaises(ValueError):
                core._validate_request(self.sample,self.path/"o","haas-ja-v1.5","ja",index)

    def test_outputs_and_duplicate_runs(self):
        fake_torch=types.SimpleNamespace(cuda=FakeCuda())
        fake_engine=dict(infer=lambda clip,lang:"synthetic mock",kind="haas",
                         model_id="mock",model_revision="revision",runner_revision="runner",
                         precision="float16",provider="CUDAExecutionProvider",max_clip_seconds=30)
        with patch.dict(sys.modules,{"torch":fake_torch}), patch.object(core,"_cuda_device",side_effect=lambda i:f"cuda:{i}"), patch.object(core,"_get_engine",return_value=fake_engine):
            one=core.transcribe_file(self.sample,self.path/"out",device_index=0)
            two=core.transcribe_file(self.sample,self.path/"out",device_index=1)
        self.assertEqual(one["duration_seconds"],35)
        self.assertEqual(two["device_index"],1)
        self.assertEqual(two["device"],"cuda:1")
        self.assertEqual(one["segments"][0]["start"],0)
        self.assertEqual(one["segments"][-1]["end"],35)
        for a,b in zip(one["segments"],one["segments"][1:]):
            self.assertEqual(a["end"],b["start"])
        self.assertEqual(one["output_files"].keys(),{"txt","timed_txt","srt","json"})
        self.assertTrue(all(Path(p).is_file() for p in one["output_files"].values()))
        self.assertTrue(all(Path(p).is_file() for p in two["output_files"].values()))
        self.assertTrue(set(one["output_files"].values()).isdisjoint(two["output_files"].values()))
        self.assertEqual(json.loads(Path(one["output_files"]["json"]).read_text("utf8")),one)
        srt=Path(one["output_files"]["srt"]).read_text("utf8")
        self.assertIn("00:00:00,000 --> ",srt)
        self.assertEqual(one["timestamp_kind"],"coarse_clip")

    def test_device_specific_cache_and_evict(self):
        fake_torch=types.SimpleNamespace(cuda=FakeCuda())
        made=[]
        def loader(kind,repo,revision,index):
            made.append((kind,index))
            return dict(infer=lambda *a:"text")
        with patch.dict(sys.modules,{"torch":fake_torch}), patch.object(core,"_load_transformers",side_effect=loader), patch.object(core,"_ENGINE_CACHE",{}):
            a=core._get_engine("granite-turboctc",0)
            b=core._get_engine("granite-turboctc",1)
            self.assertIs(a,core._get_engine("granite-turboctc",0))
            self.assertIsNot(a,b)
            c=core._get_engine("whisper-large-v3-turbo",1)
            self.assertIsNot(b,c)
            self.assertIs(a,core._get_engine("granite-turboctc",0))
            self.assertEqual(len(core._ENGINE_CACHE),2)
        self.assertEqual(made,[("granite",0),("granite",1),("whisper",1)])

    def test_duration_limit_no_partial_output(self):
        fake_torch=types.SimpleNamespace(cuda=FakeCuda())
        fake_engine=dict(infer=lambda clip,lang:"mock",kind="haas",model_id="mock",
                         model_revision="revision",runner_revision="runner",precision="float16",
                         provider="CUDAExecutionProvider",max_clip_seconds=30)
        with patch.dict(sys.modules,{"torch":fake_torch}), patch.object(core,"_cuda_device",return_value="cuda:0"),patch.object(core,"_get_engine",return_value=fake_engine),patch.object(core,"MAX_AUDIO_SECONDS",10):
            with self.assertRaisesRegex(ValueError,"Decoded audio exceeds"):
                core.transcribe_file(self.sample,self.path/"duration_out")
        self.assertFalse((self.path/"duration_out").exists())

    def test_pinned_git_archive_ignores_worktree_injection(self):
        # Real local git only; invented fixture commit and mock lock, no network.
        repo=self.path/"repo"
        subprocess.check_call(["git","init","-q",str(repo)])
        (repo/"ondevice"/"onnx").mkdir(parents=True)
        (repo/"ondevice"/"__init__.py").write_text("",encoding="utf8")
        (repo/"ondevice"/"onnx"/"__init__.py").write_text("",encoding="utf8")
        runner_file=repo/"ondevice"/"onnx"/"run.py"
        runner_file.write_text("class OnnxTranscriber:"+chr(10)+"    marker='trusted-commit'"+chr(10),encoding="utf8")
        subprocess.check_call(["git","-C",str(repo),"add","ondevice"])
        subprocess.check_call(["git","-C",str(repo),"-c","user.name=KoeFlux fixture","-c","user.email=fixture@example.invalid","commit","-qm","fixture"])
        commit=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()
        root=self.path/"cache"; dest=root/"runners"/commit; dest.parent.mkdir(parents=True)
        repo.rename(dest)
        (dest/"ondevice"/"onnx"/"run.py").write_text("raise RuntimeError('untrusted worktree')"+chr(10),encoding="utf8")
        (dest/"ondevice"/"onnx"/"untracked.py").write_text("raise RuntimeError('untracked injection')"+chr(10),encoding="utf8")
        fake_filelock=types.SimpleNamespace(FileLock=lambda *args,**kw:contextlib.nullcontext())
        exports={}
        with patch.dict(sys.modules,{"filelock":fake_filelock}),patch.object(core,"HAAS_RUNNER_REV",commit),patch.object(core,"_RUNNER_EXPORTS",exports):
            cls=core._load_haas_runner(root)
            self.assertEqual(cls.marker,"trusted-commit")
            work,source,_=exports[os.getpid()]
            self.assertFalse((source/"ondevice"/"onnx"/"untracked.py").exists())
            self.assertEqual(core._load_haas_runner(root),cls)
            sys.path.remove(str(source))
            work.cleanup()

    def test_haas_provider_ordinal(self):
        class Session:
            def __init__(self,provider):self.provider=provider;self.disabled=False
            def disable_fallback(self):self.disabled=True
            def get_providers(self):return ["CUDAExecutionProvider","CPUExecutionProvider"]
            def get_provider_options(self):return {"CUDAExecutionProvider":self.provider[0][1]}
        class Model:
            def __init__(self,*args,**kwargs):self._enc_sess=None
            def _get_encoder(self):
                self._enc_sess=Session(self.providers);return self._enc_sess
        ort=types.SimpleNamespace(__version__="1.26.0",get_available_providers=lambda:["CPUExecutionProvider","CUDAExecutionProvider"])
        torch=types.SimpleNamespace(version=types.SimpleNamespace(cuda="12.6"))
        def get_version(name):return "1.26.0" if name=="onnxruntime-gpu" else None
        repo,rev=core.MODELS["haas-ja-v1.5"][1:3]
        with patch.dict(sys.modules,{"torch":torch,"onnxruntime":ort}), patch.object(core,"_get_version",side_effect=get_version),patch.object(core,"_load_haas_runner",return_value=Model),patch.object(core,"_haas_model_dir",return_value=self.path):
            engine=core._load_haas(repo,rev,1)
            self.assertEqual(engine["model"].providers[0][1]["device_id"],"1")
            self.assertTrue(engine["model"]._enc_sess.disabled)
            with patch.object(Session,"get_provider_options",return_value={"CUDAExecutionProvider":{"device_id":"0"}}):
                with self.assertRaises(RuntimeError):
                    core._load_haas(repo,rev,1)


if __name__=="__main__":
    unittest.main(verbosity=2)
