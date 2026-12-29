import unittest, tempfile, wave, math, array, json, sys, contextlib, io, urllib.error, subprocess, hashlib
from pathlib import Path
from unittest.mock import patch
from dataclasses import replace
import cloud_asr_api as a

class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.src=self.root/"synthetic.wav"
        self.output=self.root/"out"
        self.c=a.Config("groq","whisper-large-v3-turbo",max_audio_seconds=90,max_requests=4)
        audio=array.array("h",(int(3000*math.sin(2*math.pi*440*i/16000)) for i in range(65*16000+15)))
        if sys.byteorder!="little":audio.byteswap()
        with wave.open(str(self.src),"wb") as out:
            out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000);out.writeframes(audio.tobytes())
        self.calls=[]
    def tearDown(self):self.temp.cleanup()
    def trans(self,url,body,content_type,token):
        self.calls.append((url,body,content_type))
        self.assertEqual(token,"MOCK-KEY")
        if "groq" in url:
            self.assertIn(b'name="model"\r\n\r\nwhisper-large-v3-turbo',body)
            self.assertIn(b'name="file"; filename="clip.wav"',body)
            self.assertIn(b'name="language"\r\n\r\nja',body)
            self.assertIn(b'name="response_format"\r\n\r\nverbose_json',body)
            return {"text":"test transcription","segments":[{"start":0,"end":1,"text":"test transcription"}]}
        obj=json.loads(body)
        self.assertEqual(obj["task"],"transcribe");self.assertEqual(obj["language"],"ja")
        import base64
        wav=base64.b64decode(obj["audio"],validate=True)
        self.assertEqual(wav[:4],b"RIFF")
        return {"success":True,"errors":[],"result":{"text":"test transcription"}}
    def sec(self,c):
        return ("MOCK-KEY","a"*32) if c.provider=="cloudflare" else ("MOCK-KEY",None)
    def runit(self,c,**kw):
        with contextlib.redirect_stdout(io.StringIO()):
            return a.run_card(c,self.src,self.output,transport=self.trans,secrets=self.sec,sleep=lambda _:None,**kw)
    def actual(self,c):return replace(c,execute=True,confirm_send_media=True,acknowledge_potential_cost=True)
    def test_dry_no_network_no_keys_no_outputs(self):
        with contextlib.redirect_stdout(io.StringIO()):
            plan=a.run_card(self.c,self.src,self.output,transport=lambda *x:self.fail("network"),secrets=lambda *x:self.fail("secret"))
        self.assertFalse(self.output.exists());self.assertAlmostEqual(plan["audio_seconds"],65+15/16000)
        self.assertEqual(plan["requests"],3)
        self.assertEqual(plan["clips"][0]["first_sample"],0)
        self.assertEqual(plan["clips"][-1]["last_sample"],65*16000+15)
        self.assertTrue(all(x["last_sample"]==y["first_sample"] for x,y in zip(plan["clips"],plan["clips"][1:])))
    def test_real_mock_groq_pacing_and_outputs(self):
        slept=[]
        with contextlib.redirect_stdout(io.StringIO()):
            meta=a.run_card(self.actual(self.c),self.src,self.output,transport=self.trans,secrets=self.sec,
                            sleep=slept.append,monotonic=lambda:0)
        self.assertEqual(len(self.calls),3);self.assertEqual(slept,[6.1,6.1]);self.assertEqual(meta["status"],"completed")
        p=next(self.output.iterdir())
        self.assertTrue((p/"transcript.txt").is_file());self.assertTrue((p/"timed.txt").is_file())
        self.assertTrue((p/"metadata.json").is_file());self.assertEqual(len(list(p.glob("*.attempt.json"))),3)
        self.assertEqual(len(list(p.glob("*.result.json"))),3)
        self.assertIn("00:00:00,000 -->", (p/"transcript.srt").read_text("utf8"))
        self.assertEqual(len(self.calls),3)
        with self.assertRaisesRegex(a.CardError,"already exists"):self.runit(self.actual(self.c))
        self.assertEqual(len(self.calls),3)
    def test_cloudflare_body_and_outputs(self):
        c=replace(self.c,provider="cloudflare",model="@cf/openai/whisper-large-v3-turbo")
        meta=self.runit(self.actual(c))
        self.assertEqual(self.calls[0][0],"https://api.cloudflare.com/client/v4/accounts/"+"a"*32+"/ai/run/@cf/openai/whisper-large-v3-turbo")
        self.assertGreater(meta["cloudflare_neurons_estimate"],0);self.assertEqual(meta["requests_succeeded"],3)
    def test_cap_and_confirmation_fail_closed(self):
        for c in [replace(self.c,max_audio_seconds=10),replace(self.c,max_requests=2),
                  replace(self.c,max_total_payload_bytes=1024),replace(self.c,max_estimated_cost_usd=0),
                  replace(self.c,execute=True),replace(self.c,execute=True,confirm_send_media=True),
                  replace(self.c,provider="other"),replace(self.c,language="invalid")]:
            with self.assertRaises(a.CardError):
                self.runit(c)
        self.assertEqual(self.calls,[]);self.assertFalse(self.output.exists())
        for url in ["https://example.invalid/audio.wav","file:///audio.wav","//server/foo.wav","\\\\server\\foo.wav"]:
            with self.assertRaises(a.CardError):a.local_input(url)
    def test_partial_stop_no_retry(self):
        for code in (429,413,500,401):
            with self.subTest(status=code):
                output=self.root/f"out-{code}"
                calls=[]
                def tx(*args):
                    calls.append(args)
                    if len(calls)==2:raise a.CardError(f"Provider HTTP {code}; stopped, no retry")
                    return {"text":"done"}
                with self.assertRaises(a.CardError),contextlib.redirect_stdout(io.StringIO()):
                    a.run_card(self.actual(self.c),self.src,output,transport=tx,secrets=self.sec,sleep=lambda _:None)
                self.assertEqual(len(calls),2)
                p=next(output.iterdir());m=json.loads((p/"partial-metadata.json").read_text("utf8"))
                self.assertEqual(m["requests_attempted"],2);self.assertEqual(m["requests_succeeded"],1)
                self.assertEqual(m["unattempted_requests"],1);self.assertTrue((p/"partial-transcript.srt").is_file())
                self.assertFalse((p/"transcript.srt").exists())
    def test_http_status_no_retry_no_body_leak(self):
        class Opener:
            def open(self,*args,**kw):
                raise urllib.error.HTTPError("https://private.mock/",429,"FAKE SECRET",{},io.BytesIO(b"FAKE SECRET"))
        with patch.object(a.urllib.request,"build_opener",return_value=Opener()) as m:
            with self.assertRaisesRegex(a.CardError,"HTTP 429") as ctx:
                a._http_request("https://api.groq.com/openai/v1/audio/transcriptions",b"x","application/json","FAKE-KEY")
            self.assertNotIn("FAKE",str(ctx.exception)); self.assertEqual(m.call_count,1)
        self.assertIsNone(a.NoRedirect().redirect_request(None,None,302,"",{},"https://invalid"))
    def test_invalid_provider_json(self):
        c=self.actual(self.c)
        with self.assertRaises(a.CardError),contextlib.redirect_stdout(io.StringIO()):
            a.run_card(c,self.src,self.output,transport=lambda *x:{"error":{"message":"SHOULD NOT LEAK"}},secrets=self.sec,sleep=lambda _:None)
        p=next(self.output.iterdir());m=json.loads((p/"partial-metadata.json").read_text("utf8"))
        self.assertNotIn("SHOULD NOT LEAK",m["error"])
        self.assertEqual(m["requests_attempted"],1)
    def test_cli_entrypoint_dry(self):
        args=[sys.executable,str(Path(a.__file__)),"--provider","groq","--model","whisper-large-v3-turbo",
              "--input",str(self.src),"--output-dir",str(self.output)]
        result=subprocess.run(args,capture_output=True,text=True,check=True)
        self.assertIn("DRY RUN",result.stdout);self.assertFalse(self.output.exists())

if __name__=="__main__": unittest.main(verbosity=2)
