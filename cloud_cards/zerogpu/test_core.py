"""Offline regression tests: no model downloads, no CUDA, no account or deployment."""
import ast
import json
import zipfile
import importlib.util
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import soundfile as sf

import core


class FakeCUDA:
    def __init__(self, available=True, index=0):
        self.available, self.index, self.synced = available, index, False
    def is_available(self): return self.available
    def current_device(self): return self.index
    def synchronize(self): self.synced = True


class FakeTensor:
    def __init__(self, device="cuda", index=0, dtype="bf16"):
        self.device, self.dtype = NS(type=device, index=index), dtype
    def cpu(self): return FakeTensor("cpu")
    def sum(self): return NS(item=lambda: 3)


class FakeTorch:
    bfloat16 = "bf16"
    def __init__(self, available=True, index=0):
        self.cuda = FakeCUDA(available, index)
    def tensor(self, *args, **kwargs): return FakeTensor()
    def inference_mode(self):
        from contextlib import nullcontext
        return nullcontext()


class FakeInputs(dict):
    def to(self, device, dtype): self["placed"] = (device.type, dtype);return self


class FakeModel:
    dtype="bf16"
    def __init__(self, device="cuda", index=0, output_device="cuda"):
        self.device=NS(type=device,index=index)
        self._param=FakeTensor(device,index)
        self.output_device=output_device
        self.calls=0
    def parameters(self): return iter([self._param])
    def generate(self, **inputs):
        assert inputs["placed"] == ("cuda", "bf16")
        self.calls+=1
        return FakeTensor(self.output_device)


class FakeProcessor:
    def __init__(self): self.sizes=[]
    def __call__(self, clips, sampling_rate, device):
        assert sampling_rate==16000 and device.type=="cuda"
        assert len(clips)==1 and clips[0].dtype==np.float32
        self.sizes.append(len(clips[0]))
        return FakeInputs()
    def batch_decode(self, ids, skip_special_tokens=True):
        assert ids.device.type=="cpu" and skip_special_tokens
        return ["こんにちは。"]


class ZeroGPUCardTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.upload=self.root/"upload"; self.upload.mkdir()
        self.result=self.root/"result"; self.result.mkdir()
        self.wave=self.upload/"test.wav"
        x=np.sin(np.arange(8000,dtype=np.float32)*0.04)*0.1
        sf.write(self.wave,x,8000)
    def tearDown(self): self.tmp.cleanup()
    def test_audio_resample(self):
        x=core.load_upload(self.wave,self.upload)
        self.assertEqual(x.shape,(16000,))
        self.assertEqual(x.dtype,np.float32)
    def test_remote_or_outside_audio_rejected(self):
        outside=self.root/"outside.wav";sf.write(outside,np.zeros(16000),16000)
        for target in ("https://example.com/private.wav","file:///etc/passwd",outside,"test.wav",None):
            with self.subTest(target=target),self.assertRaises(core.UserInputError):
                core.load_upload(target,self.upload)
    def test_invalid_long_and_oversized(self):
        long=self.upload/"long.wav";sf.write(long,np.zeros(31*16000),16000)
        wrong=self.upload/"wrong.flac";wrong.write_bytes(self.wave.read_bytes())
        big=self.upload/"big.wav"
        with big.open("wb") as f:f.truncate(core.MAX_UPLOAD_BYTES+1)
        for path in (long,wrong,big):
            with self.subTest(path=path.name),self.assertRaises(core.UserInputError):
                core.load_upload(path,self.upload)
    def test_consent_precedes_gpu(self):
        calls=[]
        for consent in (False,1,"true",None):
            with self.assertRaises(core.UserInputError):
                core.process_request(self.wave,consent,self.upload,self.result,lambda x:calls.append(x))
        with self.assertRaises(core.UserInputError):
            core.process_request("https://example.com/audio.wav",True,self.upload,self.result,lambda x:calls.append(x))
        self.assertEqual(calls,[])
    def test_process_request_downloads_unique(self):
        for _ in range(2):
            txt,path=core.process_request(self.wave,True,self.upload,self.result,lambda x:[(0,len(x),"日本語")])
            self.assertEqual(txt,"日本語")
            with zipfile.ZipFile(path) as z:
                self.assertEqual(z.read("transcript.txt").decode("utf-8"),"日本語\n")
                self.assertEqual(z.read("subtitles.srt").decode("utf-8"),"1\n00:00:00,000 --> 00:00:01,000\n日本語\n\n")
                meta=json.loads(z.read("run.json"))
                self.assertEqual(meta["audio_duration_seconds"],1.0)
                self.assertNotIn("日本語",z.read("run.json").decode("utf8"))
            self.assertEqual(Path(path).parent,self.result)
        self.assertEqual(len(list(self.result.glob("*.zip"))),2)
    def test_invented_clip_interval_rejected(self):
        with self.assertRaises(ValueError):
            core.make_download([(10,16000,"不正")],16000,self.result)
    def test_download_expiry(self):
        p=Path(core.make_download([(0,16000,"一時")],16000,self.result,ttl=0.03)[1])
        deadline=time.monotonic()+1
        while p.exists() and time.monotonic()<deadline: time.sleep(.02)
        self.assertFalse(p.exists())
    def test_cuda_explicit_and_chunked(self):
        p,m,t=FakeProcessor(),FakeModel(),FakeTorch()
        audio=np.zeros(15*16000+100,dtype=np.float32)
        text=core.transcribe_on_cuda(audio,m,p,t)
        self.assertEqual(text,[(0,240000,"こんにちは。"),(240000,240100,"こんにちは。")])
        self.assertEqual(p.sizes,[15*16000,1600])
        self.assertTrue(t.cuda.synced)
        for model,torch in ((FakeModel("cpu"),FakeTorch()),
                            (FakeModel(index=1),FakeTorch(index=0)),
                            (FakeModel(),FakeTorch(False)),
                            (FakeModel(output_device="cpu"),FakeTorch())):
            with self.assertRaises(RuntimeError): core.transcribe_on_cuda(audio,model,FakeProcessor(),torch)
    def test_decorator_fixed_bounds_and_user_entry(self):
        source=Path(__file__).with_name("app.py").read_text(encoding="utf8")
        tree=ast.parse(source); compile(tree,"app.py","exec")
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="gpu_transcribe")
        decor=node.decorator_list[0]
        self.assertEqual(ast.unparse(decor.func),"spaces.GPU")
        params={k.arg:k.value.id for k in decor.keywords}
        self.assertEqual(params,{"duration":"GPU_DURATION_SECONDS","size":"GPU_SIZE"})
        self.assertEqual(core.GPU_DURATION_SECONDS,30)
        self.assertEqual(core.GPU_SIZE,"large")
        self.assertIn('submit_button.click(submit, inputs=[upload, consent]',source)
        self.assertIn('api_visibility="private"',source)
        self.assertIn('MODEL = AutoModelForCTC.from_pretrained(', source)
        self.assertIn('trust_remote_code=False, token=False).to("cuda").eval()',source)
        self.assertIn('delete_cache=(60, DOWNLOAD_TTL_SECONDS)',source)
        self.assertNotIn("share=True",source)


if __name__=="__main__":
    unittest.main()
