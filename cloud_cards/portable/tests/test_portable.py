import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

BASE = Path(__file__).resolve().parents[1]
NOTEBOOK = BASE / "notebooks" / "KoeFlux_ASR_Portable.ipynb"
DOC = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
CODE = ["".join(cell["source"]) for cell in DOC["cells"] if cell["cell_type"] == "code"]
NS = {}
exec(compile(CODE[1], str(NOTEBOOK), "exec"), NS)

class FakeTensor:
    def __init__(self,index,show=None):
        self.is_cuda=True
        self.device=SimpleNamespace(index=index)
        self.matrix=show or [[1.0,1.0],[1.0,1.0]]
    def __matmul__(self,other):
        return FakeTensor(self.device.index,[[2.0,2.0],[2.0,2.0]])
    def detach(self): return self
    def cpu(self): return self
    def tolist(self): return self.matrix

class FakeTorch:
    float16 = object()
    def __init__(self, available=True, capability=(7,5), count=1, name="T4", invalid=False):
        self.invalid=invalid
        self.cuda=SimpleNamespace(is_available=lambda:available,
            device_count=lambda:count,get_device_capability=lambda index:capability,
            get_device_name=lambda index:name,synchronize=lambda index:None)
    def no_grad(self): return contextlib.nullcontext()
    def ones(self, shape, device, dtype):
        if self.invalid: raise RuntimeError("fake CUDA failure")
        return FakeTensor(int(device.split(":")[1]))

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=str(BASE/"tests"))
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()
        self.input=self.root/"input_audio"
        self.input.mkdir()
        self.audio=self.input/"example.wav"
        self.audio.write_bytes(b"mock")
        self.calls=[]
    def dispatch(self,source,dest,**kwargs):
        self.calls.append((source,dest,kwargs))
        (dest/"test.txt").write_text("テスト",encoding="utf-8")
        return {"text":"テスト","outputs":{"txt":str(dest/"test.txt")}}
    def run_card(self, *args, **overrides):
        options={"provider":"local","private_root":str(self.root),"audio_relpath":"input_audio/example.wav",
                 "output_relpath":"output_transcripts","model_preset":"haas-ja-v1.5","language":"ja",
                 "device_index":0,"run_confirmed":True,"torch_module":FakeTorch(),"transcribe_fn":self.dispatch}
        options.update(overrides)
        return NS["run_portable"](**options)
    def test_schema_and_compile(self):
        self.assertEqual((DOC["nbformat"], DOC["nbformat_minor"]),(4,5))
        self.assertEqual(len({c["id"] for c in DOC["cells"]}),len(DOC["cells"]))
        for c in DOC["cells"]:
            self.assertIn(c["cell_type"], {"markdown","code"})
            self.assertIsInstance(c["metadata"],dict)
            self.assertIsInstance(c["source"],list)
            if c["cell_type"] == "code":
                self.assertIsNone(c["execution_count"])
                self.assertEqual(c["outputs"],[])
        try:
            import nbformat
        except ImportError:
            print("nbformat package unavailable: structural checks only")
        else:
            nbformat.validate(nbformat.read(str(NOTEBOOK),as_version=4))
        for source in CODE: compile(source,str(NOTEBOOK),"exec")
        self.assertTrue(all(cell.get("outputs",[]) == [] for cell in DOC["cells"]))
        self.assertFalse(any("google.colab" in item for item in CODE))
    def test_all_providers_models(self):
        for provider in NS["PROFILES"]:
            for model in NS["ALLOWED_MODELS"]:
                result=self.run_card(provider=provider,model_preset=model)
                self.assertEqual(result["result"]["text"],"テスト")
                self.assertTrue(Path(result["output_dir"]).is_relative_to(self.root))
                self.assertEqual(self.calls[-1][2]["model_preset"],model)
        self.assertEqual(len(self.calls),len(NS["PROFILES"])*4)
        self.assertEqual(len({entry[1] for entry in self.calls}),len(self.calls))
    def test_gate_and_bad_gpu(self):
        for kwargs in [
            {"run_confirmed":False},
            {"torch_module":FakeTorch(available=False)},
            {"torch_module":FakeTorch(capability=(5,2),name="M4000")},
            {"torch_module":FakeTorch(invalid=True)},
            {"device_index":1},
        ]:
            with self.assertRaises(RuntimeError): self.run_card(**kwargs)
        self.assertFalse(self.calls)
        self.assertFalse((self.root/"output_transcripts").exists())
    def test_invalid_paths_and_config(self):
        for kwargs in [
            {"provider":"bad"},{"model_preset":"bad"},{"language":"en"},{"device_index":-1},
            {"audio_relpath":"https://example.com/a.wav"},
            {"audio_relpath":"../foo.wav"},
            {"audio_relpath":str(self.audio)},
            {"audio_relpath":"input_audio"},
            {"output_relpath":"input_audio"},{"output_relpath":"../escape"},
            {"private_root":""},
        ]:
            with self.assertRaises(ValueError): self.run_card(**kwargs)
        self.assertFalse(self.calls)
    def test_symlink_escape(self):
        outside=self.root.parent/"nonexistent-outside.wav"
        link=self.input/"escape.wav"
        try: link.symlink_to(outside)
        except OSError: self.skipTest("OS does not support symlink in current user mode")
        with self.assertRaises((ValueError,FileNotFoundError)): self.run_card(audio_relpath="input_audio/escape.wav")
        self.assertFalse(self.calls)
    def test_invalid_core_response(self):
        with self.assertRaises(TypeError):
            self.run_card(transcribe_fn=lambda *a,**k: None)
    def test_bad_device_config(self):
        with self.assertRaises(ValueError): self.run_card(device_index=True)

if __name__ == "__main__":
    unittest.main(verbosity=2)
