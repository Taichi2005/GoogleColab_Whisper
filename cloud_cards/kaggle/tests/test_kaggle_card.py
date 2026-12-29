"""Offline, platform-independent dispatch tests; no actual GPU, network, or ASR."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nbformat

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "KoeFlux_ASR_Kaggle.ipynb"
nb = nbformat.read(NOTEBOOK, as_version=4)
nbformat.validate(nb)
scope = {}
for cell in nb.cells:
    if cell.cell_type == "code":
        compiled = compile(cell.source, cell.id, "exec")
        if cell.id != "execute":
            exec(compiled, scope)
compile(scope["WORKER_SOURCE"], "worker", "exec")
assert scope["RUN_BATCH"] is False
assert "google.colab" not in NOTEBOOK.read_text(encoding="utf-8")

class DispatchTests(unittest.TestCase):
    def test_opt_in(self):
        with patch.object(subprocess, "run", side_effect=AssertionError("must not launch")):
            self.assertIsNone(scope["run_kaggle_batch"]({"run": False}))

    def test_gpu_mapping(self):
        completed = subprocess.CompletedProcess([], 0, stdout='["T4 A","T4 B"]\n')
        with patch.object(subprocess, "run", return_value=completed):
            self.assertEqual(scope["_probe_gpus"]({"CUDA_VISIBLE_DEVICES":"7,3"}, 2),
                             [("7","T4 A"),("3","T4 B")])
            self.assertEqual(scope["_probe_gpus"]({}, 1), [("0","T4 A")])
            with self.assertRaises(RuntimeError):
                scope["_probe_gpus"]({"CUDA_VISIBLE_DEVICES":"0"}, 2)
        completed = subprocess.CompletedProcess([], 0, stdout='["T4"]\n')
        with patch.object(subprocess, "run", return_value=completed):
            self.assertEqual(scope["_probe_gpus"]({}, 2), [("0","T4")])
        completed = subprocess.CompletedProcess([], 0, stdout='[]\n')
        with patch.object(subprocess, "run", return_value=completed):
            with self.assertRaises(RuntimeError):
                scope["_probe_gpus"]({}, 2)

    def test_env(self):
        with patch.dict(os.environ, {"HF_TOKEN":"secret", "AWS_ACCESS_KEY_ID":"secret", "MY_TOKEN":"secret",
                                     "PIP_INDEX_URL":"https://example.invalid", "CUDA_VISIBLE_DEVICES":"4,7",
                                     "TRANSFORMERS_CACHE":"old", "HF_HUB_CACHE":"old"}):
            env = scope["_public_env"](False, Path("cache"))
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4,7")
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertEqual(env["HF_HOME"], "cache")
            self.assertEqual(env["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1")
            for key in ("HF_TOKEN","AWS_ACCESS_KEY_ID","MY_TOKEN","PIP_INDEX_URL","TRANSFORMERS_CACHE","HF_HUB_CACHE"):
                self.assertNotIn(key, env)

    def test_inputs_and_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "input"
            root.mkdir()
            (root / "z.wav").touch()
            (root / "a.mp3").touch()
            (root / "other.txt").touch()
            sub = root / "sub"
            sub.mkdir()
            (sub / "a.mp3").touch()
            self.assertEqual(len(scope["_discover_inputs"](root, False, root)), 2)
            files = scope["_discover_inputs"](root, True, root)
            self.assertEqual([f.relative_to(root).as_posix() for f in files], ["a.mp3","sub/a.mp3","z.wav"])
            with self.assertRaises(ValueError):
                scope["_discover_inputs"](Path(temp), True, root)
            output = Path(temp) / "out"
            output.mkdir()
            groups = scope["_plan_jobs"](files, output, 2)
            self.assertEqual([[j["index"] for j in g] for g in groups], [[0,2],[1]])
            self.assertEqual(len({j["output_dir"] for g in groups for j in g}), 3)
            one_output = Path(temp) / "outone"
            one_output.mkdir()
            self.assertEqual(len(scope["_plan_jobs"](files[:1], one_output, 2)), 1)

    def test_worker_crash_and_order(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            group=[{"index":0,"source":"a.wav","output_dir":"a"},{"index":2,"source":"b.wav","output_dir":"b"}]
            def mock_run(args, *, env, **kwargs):
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"],"7")
                self.assertEqual(Path(args[2]).name,"jobs-1.json")
                Path(args[3]).write_text('{"index":0,"status":"ok","outputs":{"txt":"a.txt"}}\n{broken',encoding="utf-8")
                return subprocess.CompletedProcess(args,9)
            with patch.object(subprocess, "run", side_effect=mock_run):
                result=scope["_run_worker"](group, 1,"7",{"model":"haas-ja-v1.5","language":"ja"},
                                            root/"worker.py",root,{})
            self.assertEqual([r["index"] for r in result],[0,2])
            self.assertEqual(result[0]["status"],"ok")
            self.assertEqual(result[1]["error_type"],"worker_exit_9")

    def test_worker_api(self):
        # Execute the real worker code with fake torch/core imports and a fake CUDA tensor.
        import types
        fake_torch=types.ModuleType("torch")
        fake_cuda=types.SimpleNamespace(is_available=lambda:True,device_count=lambda:1,set_device=lambda i: self.assertEqual(i,0))
        class Tensor:
            device=types.SimpleNamespace(type="cuda")
            def cpu(self): return [1.0]
        fake_torch.cuda=fake_cuda
        fake_torch.ones=lambda *args,**kwargs: Tensor()
        core=types.ModuleType("koeflux_cloud.core")
        pkg=types.ModuleType("koeflux_cloud")
        calls=[]
        def transcribe(inp,out,**kwargs):
            calls.append((inp,out,kwargs))
            if inp=="bad": raise RuntimeError("private detail")
            return {"text":"private transcript","outputs":{"txt":out+"/out.txt"}}
        core.transcribe_file=transcribe
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            config=root/"jobs.json"
            journal=root/"results.jsonl"
            config.write_text(json.dumps({"model_preset":"haas-ja-v1.5","language":"ja","slot":0,"jobs":[
                {"index":0,"source":"bad","output_dir":"a"},{"index":1,"source":"ok","output_dir":"b"}]}),encoding="utf-8")
            worker_scope={"__name__":"worker"}
            exec(compile(scope["WORKER_SOURCE"],"worker","exec"),worker_scope)
            with patch.dict(sys.modules,{"torch":fake_torch,"koeflux_cloud":pkg,"koeflux_cloud.core":core}):
                with patch.object(sys,"argv",["worker",str(config),str(journal)]):
                    worker_scope["main"]()
                self.assertEqual(calls[1][2]["device_index"],0)
                self.assertEqual(calls[1][2]["language"],"ja")
                self.assertNotIn("private",journal.read_text(encoding="utf-8"))
                statuses=[json.loads(line)["status"] for line in journal.read_text().splitlines()]
                self.assertEqual(statuses,["error","ok"])
                fake_cuda.device_count=lambda: 0
                with patch.object(sys,"argv",["worker",str(config),str(journal)]):
                    with self.assertRaises(RuntimeError): worker_scope["main"]()

if __name__=="__main__":
    unittest.main(verbosity=2)
