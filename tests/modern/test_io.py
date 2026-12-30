"""Offline integration tests of the extracted worker I/O module; no real API/media."""
import contextlib
import errno
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

# Import the staged modules as a package and stub only the ASR constant. The
# production package supplies the real ASR module (not imported by these tests).
HERE=Path(__file__).resolve().parent
pkg=types.ModuleType("test_worker_io");pkg.__path__=[str(HERE.parent.parent/"src"/"koeflux_colab")]
sys.modules[pkg.__name__]=pkg
fake_asr=types.ModuleType(pkg.__name__+".asr")
fake_asr.SPEECHCPP_MODELS={"speechcpp-demo":{}}
sys.modules[fake_asr.__name__]=fake_asr
s=importlib.import_module(pkg.__name__+".sources")
o=importlib.import_module(pkg.__name__+".outputs")


class IOTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.base=Path(self.temp.name)
        self.inp=self.base/"input";self.inp.mkdir()
        self.out=self.base/"output";self.gem=self.base/"gemini";self.down=self.base/"downloaded"
        self.cfg=dict(input_mode="drive_all",input_dir=str(self.inp),output_dir=str(self.out),
                      output_format="all",model_preset="haas-ja-v1.5",language="ja",
                      include_metadata=True,gemini_dir=str(self.gem),download_dir=str(self.down),
                      gemini_enabled=False)
        self.media=self.inp/"audio.wav";self.media.write_bytes(b"MOCK AUDIO")
        self.job=s.discover_jobs(self.cfg)[0]
        self.result={"text":"テストの文章です。","segments":[(0,2,"テスト"),(2,3,"文章です。")],
                     "duration":3.5,"language":"ja","warnings":[],"timestamp_kind":"coarse_clip"}
    def tearDown(self): self.temp.cleanup()
    def url_cfg(self, **kw):
        result=dict(self.cfg,input_mode="url_single",video_url="https://example.org/media.mp4?access=TOKEN",authorized_url=True)
        result.update(kw);return result
    def fake_ydl(self, callback):
        class YDL:
            def __init__(self,opts):self.opts=opts
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def extract_info(self,url,download=False):return callback(self.opts,url,download)
        return patch.dict(sys.modules,{"yt_dlp":types.SimpleNamespace(YoutubeDL=YDL)})
    def test_drive_order_alias_and_change(self):
        (self.inp/"AAA.MP3").write_bytes(b"a")
        (self.inp/"ignore.txt").write_bytes(b"b")
        self.assertEqual([j["title"] for j in s.discover_jobs(self.cfg)],["AAA.MP3","audio.wav"])
        cfg=dict(self.cfg,input_mode="drive_single",specific_filename="audio.wav")
        job=s.discover_jobs(cfg)[0]
        self.assertEqual(s.materialize_job(job,self.base/"work",cfg),self.media)
        self.media.write_bytes(b"changed")
        with self.assertRaises(ValueError):s.materialize_job(job,self.base/"work",cfg)
        for name in ["../audio.wav","C:\\audio.wav","/x","a:b","..","a\nb"]:
            with self.assertRaises(ValueError):s.discover_jobs(dict(cfg,specific_filename=name))
    def test_io_conflicts_and_network_paths(self):
        for change in (dict(output_dir=self.inp),dict(output_dir=self.inp/"sub"),
                       dict(output_dir=self.base),dict(gemini_enabled=True,gemini_dir=self.out),
                       dict(preserve_downloads=True,download_dir=self.inp),
                       dict(output_dir="https://example.org/"),dict(input_dir="//server/share")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                s.validate_io_config(dict(self.cfg,**change))
    def test_url_validation_and_consent(self):
        for u in ["file:///x","ftp://example.org/a","https://user:pw@example.org/a",
                  "http://127.0.0.1/x","http://[::1]/","http://169.254.169.254/",
                  "http://127.1/","http://0177.0.0.1/","http://0x7f000001/",
                  "http://2130706433/","http://foo.local/","http://evil.localhost/",
                  "http://foo.internal/","https://example.org:99999/a","https://foo%40bar.com/",
                  "https://example.org/a b","https://[bogus"]:
            with self.subTest(url=u),self.assertRaises(ValueError):s._source_url(u)
        self.assertEqual(s._source_url("https://example.org/a?z=1#frag"),"https://example.org/a?z=1")
        # No import/extract when confirmation is absent or truthy-but-not-bool.
        for flag in (False,"yes",None):
            with self.fake_ydl(lambda *x:self.fail("unauthorized extraction")):
                with self.assertRaises(ValueError):s.discover_jobs(self.url_cfg(authorized_url=flag))
    def test_url_single_and_playlist(self):
        def extract(opts,url,download):
            self.assertFalse(download);self.assertTrue(opts["quiet"]);self.assertTrue(opts["no_warnings"])
            self.assertIn("logger",opts);self.assertNotIn("cookiesfrombrowser",opts)
            return {"webpage_url":"https://example.org/media.mp4?token=SECRET","id":"y","extractor_key":"Vimeo","title":"Video"}
        with self.fake_ydl(extract),patch.object(s,"_source_js_runtimes",return_value={}):
            job=s.discover_jobs(self.url_cfg())[0]
        self.assertEqual(job["id"],"url:vimeo:y");self.assertEqual(job["title"],"Video")
        self.assertEqual(job["stem"],"Video-"+hashlib.sha256(b"url:vimeo:y").hexdigest()[:12])
        entries=[{"id":"123456789AB","url":"123456789AB","ie_key":"Youtube","title":"A"},
                 {"id":"123456789AB","url":"123456789AB","ie_key":"Youtube","title":"duplicate"},
                 None,{"id":"2","url":"http://127.0.0.1/a","ie_key":"Generic","title":"bad"},
                 {"id":"3","url":"https://example.org/audio.mp3","ie_key":"Vimeo","title":"B"}]
        with self.fake_ydl(lambda *x:{"entries":entries,"extractor_key":"Youtube"}),patch.object(s,"_source_js_runtimes",return_value={}):
            with contextlib.redirect_stdout(io.StringIO()):
                jobs=s.discover_jobs(self.url_cfg(input_mode="url_playlist",playlist_limit=5))
        self.assertEqual(len(jobs),2);self.assertEqual(jobs[0]["url"],"https://www.youtube.com/watch?v=123456789AB")
        self.assertEqual(jobs[1]["id"],"url:vimeo:3")
    def test_url_materialization_preserve_and_cleanup(self):
        job=s._url_source_job({"id":"x","extractor_key":"Vimeo","webpage_url":"https://example.org/a","title":"Sound"})
        def dl(opts,url,download):
            self.assertTrue(download)
            dest=Path(opts["outtmpl"].replace("%(ext)s","wav"))
            dest.write_bytes(b"FAKE DOWNLOADED")
            return {"id":"x"}
        cfg=self.url_cfg(preserve_downloads=True)
        with self.fake_ydl(dl),patch.object(s,"_source_js_runtimes",return_value={}):
            with contextlib.redirect_stdout(io.StringIO()):
                path=s.materialize_job(job,self.base/"work1",cfg)
                old=next(self.down.iterdir())
                old.write_bytes(b"EXISTING")
                path2=s.materialize_job(job,self.base/"work2",cfg)
        self.assertEqual(path.read_bytes(),b"FAKE DOWNLOADED");self.assertEqual(path2.read_bytes(),b"FAKE DOWNLOADED")
        self.assertEqual(old.read_bytes(),b"EXISTING")
        def fail(opts,url,download):
            Path(opts["outtmpl"].replace("%(ext)s","wav")).write_bytes(b"PARTIAL")
            raise RuntimeError("SECRET https://example.org/?token=SHOULD_NOT_LEAK")
        with self.fake_ydl(fail),patch.object(s,"_source_js_runtimes",return_value={}):
            with self.assertRaises(RuntimeError) as ctx:s.materialize_job(job,self.base/"work3",cfg)
        self.assertNotIn("SECRET",str(ctx.exception));self.assertEqual(list((self.base/"work3").iterdir()),[])
    def test_playlist_lazy_failure_sanitized(self):
        def broken():
            yield {"id":"123456789AB","url":"123456789AB","ie_key":"Youtube"}
            raise RuntimeError("SECRET")
        with self.fake_ydl(lambda *x:{"entries":broken()}),patch.object(s,"_source_js_runtimes",return_value={}):
            with self.assertRaises(RuntimeError) as ctx:s.discover_jobs(self.url_cfg(input_mode="url_playlist"))
        self.assertNotIn("SECRET",str(ctx.exception))
    def test_output_identity_legacy(self):
        # Compare exact original formula, including speechcpp device.
        for preset in ("haas-ja-v1.5","speechcpp-demo"):
            c=dict(self.cfg,model_preset=preset,speechcpp_device="vulkan")
            identity={k:c.get(k) for k in ("model_preset","precision","language","transcript_mode","use_vad_filter","vad_min_silence_duration_ms","beam_size","batch_seconds","legacy_header")}
            if preset=="speechcpp-demo":identity["speechcpp_device"]="vulkan"
            identity["source_size"]=self.job.get("size");identity["source_mtime"]=self.job["mtime_ns"]
            expected=self.job["stem"]+"."+preset+"."+hashlib.sha256(json.dumps(identity,sort_keys=True,default=str).encode()).hexdigest()[:10]
            self.assertEqual(o.output_stem(self.job,c),expected)
    def test_output_formats_and_complete_skip(self):
        paths=o.save_outputs(self.job,self.result,self.cfg)
        self.assertEqual(set(paths),{"txt","timed_txt","srt","metadata"})
        self.assertTrue(o.is_complete(self.job,self.cfg))
        self.assertIn("00:00:00,000 --> 00:00:02,000",paths["srt"].read_text("utf8"))
        self.assertIn("テスト",paths["txt"].read_text("utf8"))
        paths["txt"].write_text("EXISTING",encoding="utf8")
        o.save_outputs(self.job,self.result,self.cfg)
        self.assertEqual(paths["txt"].read_text("utf8"),"EXISTING")
        o.save_outputs(self.job,self.result,dict(self.cfg,overwrite=True))
        self.assertIn("テスト",paths["txt"].read_text("utf8"))
        self.assertFalse(o.is_complete(self.job,dict(self.cfg,overwrite=True)))
        for fmt, kinds in [("txt",{"txt"}),("srt",{"srt"}),("timed_txt",{"timed_txt"}),("both",{"txt","srt"})]:
            self.assertEqual(set(o.output_paths(self.job,dict(self.cfg,output_format=fmt,include_metadata=False))),kinds)
    def test_output_alignment_failure_preserves_raw(self):
        broken=dict(self.result,segments=[("bad",0,"x"),(0,0.0001,"tiny"),(-1,-.5,"negative")])
        with self.assertRaises(RuntimeError):o.save_outputs(self.job,broken,self.cfg)
        p=o.output_paths(self.job,self.cfg)
        self.assertTrue(p["txt"].is_file());self.assertFalse(p["srt"].exists());self.assertTrue(p["metadata"].is_file())
    def test_output_metadata_no_signed_url(self):
        job=s._url_source_job({"url":"https://example.org/PRIVATE_PATH_TOKEN?secret=SECRET","title":"See https://example.org/?token=SHOULD_NOT_LEAK"})
        meta=o._output_metadata(job,self.result,self.cfg)
        dumped=json.dumps(meta)
        self.assertNotIn("PRIVATE_PATH_TOKEN",dumped);self.assertNotIn("SECRET",dumped);self.assertNotIn("SHOULD_NOT_LEAK",dumped)
        self.assertEqual(meta["source_url"],"https://example.org");self.assertEqual(len(meta["source_url_sha256"]),64)
    def test_exclusive_hardlink_and_fuse_fallback(self):
        p=self.out/"safe.txt"
        self.assertTrue(o.output_atomic_write(p,"first"))
        self.assertFalse(o.output_atomic_write(p,"second"))
        self.assertEqual(p.read_text(),"first")
        q=self.out/"drive-fallback.txt"
        with patch.object(o.os,"link",side_effect=OSError(errno.ENOTSUP,"unsupported")):
            self.assertTrue(o.output_atomic_write(q,"new"))
        self.assertEqual(q.read_text(),"new")
        r=self.out/"race.txt"
        def race(src,dst):
            Path(dst).write_text("concurrent")
            raise FileExistsError()
        with patch.object(o.os,"link",side_effect=race):self.assertFalse(o.output_atomic_write(r,"mine"))
        self.assertEqual(r.read_text(),"concurrent")
        self.assertEqual(len(list(self.out.iterdir())),3)
    def test_bad_output_names_and_symlink(self):
        for stem in ["../x","a/b","a\\b","a:b","a\nb","x"*260]:
            with self.subTest(stem=stem),self.assertRaises(ValueError):o.output_stem(dict(self.job,stem=stem),self.cfg)
        self.out.mkdir()
        dest=self.out/"symlink"
        try:dest.symlink_to(self.media)
        except OSError:
            # Windows may deny creation; still exercise the fail-closed guard.
            with patch.object(Path, "is_symlink", return_value=True):
                with self.assertRaises(ValueError):o.output_atomic_write(dest,"do not touch",True)
        else:
            with self.assertRaises(ValueError):o.output_atomic_write(dest,"do not touch",True)
        self.assertEqual(self.media.read_bytes(),b"MOCK AUDIO")
    def test_gemini_explicit_env_or_argument(self):
        calls=[]
        def client(**kw):calls.append(kw);return types.SimpleNamespace()
        g=types.ModuleType("google")
        genai=types.ModuleType("google.genai")
        genai.Client=client
        genai.types=types.SimpleNamespace(HttpOptions=lambda **kw:kw)
        g.genai=genai
        with patch.dict(sys.modules,{"google":g,"google.genai":genai}),patch.dict(os.environ,{},clear=True):
            with self.assertRaises(RuntimeError):o.open_gemini_client()
            os.environ["GEMINI_API_KEY"]="WRONG_LEGACY"
            with self.assertRaises(RuntimeError):o.open_gemini_client()
            o.open_gemini_client(api_key="MOCK_KEY")
            self.assertEqual(calls[-1]["api_key"],"MOCK_KEY")
            os.environ["KOEFLUX_GEMINI_API_KEY"]="MOCK_ENV"
            o.open_gemini_client()
            self.assertEqual(calls[-1]["api_key"],"MOCK_ENV")
            with self.assertRaises(RuntimeError):o.open_gemini_client(api_key="x\nx")
    def test_gemini_modes_and_failure_preserves_raw(self):
        raw=o.save_outputs(self.job,self.result,self.cfg)["txt"]
        stored=raw.read_bytes()
        client=types.SimpleNamespace(models=types.SimpleNamespace(generate_content=lambda **kw:types.SimpleNamespace(text="summary",candidates=[types.SimpleNamespace(finish_reason="STOP")])))
        self.assertIsNone(o.run_gemini(self.job,self.result,self.cfg,client=client))
        c=dict(self.cfg,gemini_enabled=True,gemini_mode="summary")
        dest=o.run_gemini(self.job,self.result,c,client=client)
        for reason in ("MAX_TOKENS","SAFETY",None):
            partial=types.SimpleNamespace(models=types.SimpleNamespace(generate_content=lambda **kw:types.SimpleNamespace(text="partial",candidates=[types.SimpleNamespace(finish_reason=reason)])))
            original=dest.read_bytes()
            with self.assertRaises(RuntimeError): o.run_gemini(self.job,self.result,dict(c,overwrite=True),client=partial)
            self.assertEqual(dest.read_bytes(),original)

        self.assertEqual(dest.read_text("utf8"),"summary\n")
        c=dict(c,gemini_mode="custom",gemini_prompt="Summarize")
        self.assertTrue(o.run_gemini(self.job,self.result,c,client=client).is_file())
        c=dict(c,gemini_mode="translate",gemini_target_language="English")
        ok=types.SimpleNamespace(models=types.SimpleNamespace(generate_content=lambda **kw:types.SimpleNamespace(text=o.make_srt(self.result).replace("テスト","test"),candidates=[types.SimpleNamespace(finish_reason="STOP")])))
        self.assertTrue(o.run_gemini(self.job,self.result,c,client=ok).is_file())
        bad=types.SimpleNamespace(models=types.SimpleNamespace(generate_content=lambda **kw:types.SimpleNamespace(text="bad",candidates=[types.SimpleNamespace(finish_reason="STOP")])))
        with self.assertRaises((RuntimeError,ValueError)):o.run_gemini(self.job,self.result,dict(c,overwrite=True),client=bad)
        def fail(**kw):raise RuntimeError("SECRET")
        broken=types.SimpleNamespace(models=types.SimpleNamespace(generate_content=fail))
        with self.assertRaises(RuntimeError) as ctx:o.run_gemini(self.job,self.result,dict(c,overwrite=True),client=broken)
        self.assertNotIn("SECRET",str(ctx.exception));self.assertEqual(raw.read_bytes(),stored)


if __name__=="__main__":unittest.main(verbosity=2)
