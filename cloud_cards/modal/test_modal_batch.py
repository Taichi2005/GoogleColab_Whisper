import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch, Mock

import modal_batch as m


class ModalCardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.input = self.root / "sample.wav"
        self.input.write_bytes(b"fake-audio-for-offline-mock")
        self.output = self.root / "out"
        self.base = ["--input", str(self.input), "--output-dir", str(self.output)]
        self.invoke = Mock(return_value=[{"ok": True, "artifacts": {"audio.txt": b"mock-transcript"}}])

    def tearDown(self):
        self.temp.cleanup()

    def cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return m.cli(self.base + list(args), invoke=self.invoke)

    def test_dry_plan_no_cloud_no_output(self):
        self.assertEqual(self.cli(), 0)
        self.invoke.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_require_both_confirmations(self):
        for args in (["--execute"], ["--execute", "--confirm-upload"], ["--execute", "--confirm-billing"]):
            with self.subTest(args=args):
                self.assertEqual(self.cli(*args), 2)
        self.invoke.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_execute_mock_new_folder_no_overwrite(self):
        controls = ("--execute", "--confirm-upload", "--confirm-billing")
        self.assertEqual(self.cli(*controls), 0)
        self.assertEqual(self.cli(*controls), 0)
        self.assertEqual(self.invoke.call_count, 2)
        for run in self.output.iterdir():
            self.assertEqual((run / "001" / "audio.txt").read_bytes(), b"mock-transcript")
            data = json.loads((run / "batch-summary.json").read_text("utf-8"))
            self.assertEqual(data["jobs"][0]["input_name"], self.input.name)
        self.assertEqual(len(list(self.output.iterdir())), 2)
        self.assertEqual(self.input.read_bytes(), b"fake-audio-for-offline-mock")
        self.assertEqual(self.invoke.call_args.args[0], [(".wav", b"fake-audio-for-offline-mock")])

    def test_reject_returned_traversal_before_output(self):
        self.invoke.return_value = [{"ok": True, "artifacts": {"../evil.txt": b"x"}}]
        self.assertEqual(self.cli("--execute", "--confirm-upload", "--confirm-billing"), 2)
        self.assertFalse(self.output.exists())

    def test_reject_oversize_duplicate_invalid_suffix(self):
        with self.assertRaises(ValueError):
            m.inspect_inputs([str(self.input), str(self.input)])
        other = self.root / "script.exe"
        other.write_bytes(b"x")
        with self.assertRaises(ValueError):
            m.inspect_inputs([str(other)])
        big = self.root / "big.wav"
        with big.open("wb") as f:
            f.truncate(m.MAX_FILE+1)
        with self.assertRaises(ValueError):
            m.inspect_inputs([str(big)])

    def test_failed_job_summary(self):
        self.invoke.return_value = [{"ok": False, "error": "RuntimeError"}]
        self.assertEqual(self.cli("--execute", "--confirm-upload", "--confirm-billing"), 1)
        summary = json.loads(next(self.output.glob("*/batch-summary.json")).read_text("utf-8"))
        self.assertFalse(summary["jobs"][0]["ok"])

    def test_gpu_probe_fail_closed(self):
        for bad in ("", "NVIDIA L40S", "Tesla T4", "NVIDIA L4\nNVIDIA L4"):
            with self.subTest(bad=bad), patch.object(m.subprocess, "run", return_value=types.SimpleNamespace(stdout=bad)):
                with self.assertRaises(RuntimeError):
                    m.validate_gpu("L4")
        with patch.object(m.subprocess, "run", return_value=types.SimpleNamespace(stdout="NVIDIA L4\n")):
            m.validate_gpu("L4")

    def test_remote_mock_success_and_no_cuda_rejected(self):
        package = types.ModuleType("koeflux_cloud")
        core = types.ModuleType("koeflux_cloud.core")
        def fake(src, output, **kw):
            self.assertEqual(src.read_bytes(), b"audio")
            nested = output / "run"
            nested.mkdir()
            files = {}
            for kind,suffix in {"txt":"txt","timed_txt":"txt","srt":"srt","json":"json"}.items():
                target = nested / f"{kind}.{suffix}"
                target.write_text("mock", encoding="utf-8")
                files[kind] = str(target)
            return {"device": "cuda:0", "output_files": files}
        core.transcribe_file = fake
        with patch.dict(sys.modules, {"koeflux_cloud": package, "koeflux_cloud.core": core}), patch.dict(os.environ, {}), patch.object(m, "validate_gpu"), patch.object(m, "bounded_media_duration", return_value=1):
            self.assertEqual(m.remote_batch([(".wav",b"audio")], "L4", "haas-ja-v1.5", "ja")[0]["artifacts"]["txt.txt"], b"mock")
            core.transcribe_file = lambda *a,**k: {"device":"cpu"}
            self.assertFalse(m.remote_batch([(".wav",b"audio")], "L4","haas-ja-v1.5","ja")[0]["ok"])

    def test_model_language_validation(self):
        self.assertEqual(self.cli("--language", "en"), 2)
        self.invoke.assert_not_called()
        self.assertEqual(self.cli("--model", "cohere2", "--language", "en"), 0)

    def test_bounded_decode_actual_wav(self):
        import shutil, wave
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not installed locally")
        source = self.root / "silence.wav"
        with wave.open(str(source), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(b"\x00\x00"*16000)
        self.assertAlmostEqual(m.bounded_media_duration(source, 2), 1.0)
        with self.assertRaises(ValueError):
            m.bounded_media_duration(source, 0.5)

    def test_remote_output_escape_rejected(self):
        out = self.root / "remote"
        out.mkdir()
        external = self.root / "outside.txt"
        external.write_bytes(b"private")
        files={"txt":str(external), "timed_txt":str(external), "srt":str(external), "json":str(external)}
        with self.assertRaises(RuntimeError):
            m.collect_outputs(out, files)

    def test_estimate(self):
        self.assertAlmostEqual(m.estimate("L4", 600)["estimated_hourly_usd"],
                               (0.000206+2*0.0000131+8*0.00000222)*3600, places=4)
        self.assertLess(m.estimate("T4", 600)["illustrative_compute_usd"], m.estimate("L4", 600)["illustrative_compute_usd"])
        self.assertEqual(m.estimate("L4", 600)["considered_seconds"], 902)

    def test_subprocess_offline_cli_no_sdk(self):
        proc = subprocess.run([sys.executable, "-B", str(Path(m.__file__)), *self.base],
                              capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("offline_plan", proc.stdout)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
