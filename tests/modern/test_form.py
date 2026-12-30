"""Test the pure form against original released notebook; no Drive, GPU or network."""
from __future__ import annotations
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import re
import unittest

HERE=Path(__file__).resolve().parent
FORM=(HERE.parent.parent/"src"/"koeflux_colab_ui"/"form.py").read_text(encoding="utf8")
ORIGINAL=Path(os.environ.get("KOEFLUX_ORIGINAL_NOTEBOOK",str(HERE.parent.parent/"notebooks"/"archive"/"Whisper_Cohere_Unified_legacy_2026.12.29.ipynb")))
N=json.loads(ORIGINAL.read_text(encoding="utf8"))
OLD=next("".join(c["source"]) for c in N["cells"] if "#@param" in "".join(c["source"]) and "model_preset =" in "".join(c["source"]))
def param_map(source):
    out={}
    for line in source.splitlines():
        if "#@param" not in line:
            continue
        before, spec=line.split("#@param",1)
        assign=ast.parse(before.strip()).body[0]
        out[assign.targets[0].id]=(ast.literal_eval(assign.value),spec.strip())
    return out

class FormTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output=io.StringIO()
        cls.ns={"launch":lambda *a,**k: (_ for _ in ()).throw(AssertionError("Unexpected launch")),
                "run_unified":lambda *a,**k: (_ for _ in ()).throw(AssertionError("Unexpected runner"))}
        with contextlib.redirect_stdout(cls.output):
            exec(compile(FORM,"form.py","exec"),cls.ns)
        cls.default=cls.ns["config"]
        cls.validate=staticmethod(cls.ns["prepare_form_config"])
    def test_original_params_unchanged(self):
        old=param_map(OLD); new=param_map(FORM)
        self.assertEqual(set(new),set(old)|{"plan_only","gemini_custom_model"})
        for k,v in old.items():
            if k != "gemini_model": self.assertEqual(new[k],v,k)
        self.assertEqual(new["plan_only"],(False,'{type:"boolean"}'))
        presets=ast.literal_eval(new["model_preset"][1])
        self.assertEqual(len(presets),20)
        self.assertEqual(len(ast.literal_eval(new["input_mode"][1])),4)
    def test_config_defaults_exact(self):
        old=param_map(OLD)
        old_ast=ast.parse(OLD)
        expected=next(n.value for n in old_ast.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="config" for t in n.targets))
        keys={k.arg for k in expected.keywords}
        self.assertEqual(set(self.default),keys)
        self.assertEqual(self.default,{**{k:old[k][0] for k in keys},"gemini_model":"gemini-helium"})
        self.assertTrue(self.ns["form_validated"])
        self.assertFalse(self.default["gemini_enabled"])
        self.assertFalse(self.default["allow_cpu"])
        self.assertFalse(self.default["overwrite"])
    def test_gemini_options_and_override(self):
        model_specs=param_map(FORM)
        self.assertEqual(ast.literal_eval(model_specs["gemini_model"][1]),["gemini-helium","gemini-4-neon","gemini-4-carbon","gemini-4-hydrogen","gemini-3.8-flash","gemini-3.5-flash-lite","gemini-flash-latest"])
        for model in ast.literal_eval(model_specs["gemini_model"][1]):
            cfg=self.validate(dict(self.default,gemini_enabled=True,gemini_model=model,gemini_custom_model="  "))
            self.assertEqual(cfg["gemini_model"],model)
            self.assertNotIn("gemini_custom_model",cfg)
        cfg=self.validate(dict(self.default,gemini_enabled=True,gemini_custom_model=" gemini-future-model "))
        self.assertEqual(cfg["gemini_model"],"gemini-future-model")
        self.assertNotIn("gemini_custom_model",cfg)
        self.assertEqual(self.validate(dict(self.default,gemini_model="gemini-flash-latest"))["gemini_model"],"gemini-flash-latest")
        with self.assertRaises(ValueError): self.validate(dict(self.default,gemini_custom_model=42))
    def test_all_models_selectable(self):
        for p in param_map(FORM)["model_preset"][1].strip("[]").replace('"','').split(","):
            with self.subTest(model=p):
                c=dict(self.default,model_preset=p)
                if p=="haas-ja-v1.5-int8": c["allow_cpu"]=True
                if p=="haas-ja-v1.5-fast-experimental": c["haas_fast_opt_in"]=True
                self.assertEqual(self.validate(c),c)
    def test_all_input_modes(self):
        for c in (self.default,dict(self.default,input_mode="drive_single",specific_filename="test.wav"),
                  dict(self.default,input_mode="url_single",authorized_url=True,video_url="https://example.com/a.wav"),
                  dict(self.default,input_mode="url_playlist",authorized_url=True,video_url="https://example.com/list",playlist_limit=3)):
            self.assertEqual(self.validate(c),c)
    def test_guards(self):
        bad=[
            dict(input_mode="drive_single",specific_filename="../secret.wav"),
            dict(input_mode="url_single",video_url="https://example.com/a.wav",authorized_url=False),
            dict(input_mode="url_single",video_url="http://127.0.0.1/a",authorized_url=True),
            dict(input_mode="url_single",video_url="https://a:b@example.com/a",authorized_url=True),
            dict(input_mode="url_playlist",video_url="https://example.com/list",authorized_url=True,playlist_limit=0),
            dict(input_mode="url_single",video_url="https://example.com/a.wav",authorized_url=True,max_download_mb=8193),
            dict(model_preset="haas-ja-v1.5-int8",allow_cpu=False),
            dict(model_preset="haas-ja-v1.5",language="en"),
            dict(model_preset="haas-ja-v1.5-fast-experimental",haas_fast_opt_in=False),
            dict(model_preset="kanaria-v1.0-q4k",precision="q8_0"),
            dict(use_vad_filter=True,vad_min_silence_duration_ms=99),
            dict(gemini_enabled=True,gemini_mode="custom",gemini_prompt=""),
            dict(output_dir=self.default["input_dir"]),
        ]
        for updates in bad:
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                self.validate(dict(self.default,**updates))
    def test_plan_only_no_sensitive_summary(self):
        c=self.validate(dict(self.default,input_mode="url_single",video_url="https://example.com/a.wav?token=ABCSECRET",authorized_url=True,gemini_enabled=True,gemini_mode="custom",gemini_prompt="private-text"))
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            self.ns["show_form_plan"](c,True)
        self.assertIn("実行しません",out.getvalue())
        self.assertNotIn("ABCSECRET",out.getvalue())
        self.assertNotIn("private-text",out.getvalue())
    def test_failed_form_invalidates_previous_config(self):
        edited=FORM.replace('input_mode = "drive_all" #@param','input_mode = "drive_single" #@param',1)
        self.assertNotEqual(edited,FORM)
        ns={"config":dict(self.default),"form_validated":True}
        with self.assertRaises(ValueError):
            exec(compile(edited,"edited.py","exec"),ns)
        self.assertIsNone(ns["config"])
        self.assertFalse(ns["form_validated"])

if __name__=="__main__":
    unittest.main()
