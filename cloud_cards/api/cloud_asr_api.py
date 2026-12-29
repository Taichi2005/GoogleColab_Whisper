"""Fixed-model cloud ASR card. Standard library + local FFmpeg only.

Default is dry-run: no HTTP, no credentials loaded, no permanent output.
Actual requests require explicit consent and a local-file-only preflight.
"""
from __future__ import annotations
import argparse
import array
import base64
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

SR = 16000
SAMPLE_BYTES = 2
CLIP_SECONDS = 30
RAW_LIMITS = {"cloudflare": 1_000_000, "groq": 25_000_000}
MODELS = {
    "cloudflare": {"@cf/openai/whisper-large-v3-turbo": 0.000513 / 60},
    "groq": {"whisper-large-v3-turbo": 0.04 / 3600, "whisper-large-v3": 0.111 / 3600},
}
EXTENSIONS = {".wav",".mp3",".flac",".ogg",".opus",".m4a",".mp4",".mkv",".webm",
              ".aac",".wma",".mov",".aiff",".aif",".caf",".mp2",".mpeg",".mpg",".amr"}
FORMAT_WHITELIST = "wav,mp3,flac,ogg,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aac,asf,aiff,caf,mpeg,amr"
# Fixed boundary is generated independently of secrets/audio; verify no collision.
BOUNDARY = "----asr-card-97f21c08f2b644aab1cf9d17bb833636"
MAX_RESPONSE_BYTES = 2_000_000


class CardError(RuntimeError):
    """Only sanitized errors; provider response bodies are never emitted."""


@dataclass(frozen=True)
class Config:
    provider: str
    model: str
    language: str = "ja"
    max_audio_seconds: int = 600
    max_total_payload_bytes: int = 40_000_000
    max_requests: int = 30
    max_estimated_cost_usd: float = 0.10
    execute: bool = False
    confirm_send_media: bool = False
    acknowledge_potential_cost: bool = False


@dataclass(frozen=True)
class Clip:
    path: Path
    first: int
    last: int
    raw_bytes: int
    sha256: str
    @property
    def seconds(self): return (self.last-self.first)/SR


def validate(c: Config):
    if c.provider not in MODELS or c.model not in MODELS[c.provider]:
        raise CardError("Select one explicit supported provider/model pair.")
    if c.language != "auto" and not re.fullmatch(r"[a-z]{2}", c.language):
        raise CardError("Language must be auto or a two-letter lower-case language code.")
    ceiling_seconds = 1800 if c.provider == "groq" else 12_000
    ceiling_requests = 100 if c.provider == "groq" else 500
    if type(c.max_audio_seconds) is not int or not 1 <= c.max_audio_seconds <= ceiling_seconds:
        raise CardError(f"Audio limit must be 1..{ceiling_seconds} seconds per run.")
    if type(c.max_requests) is not int or not 1 <= c.max_requests <= ceiling_requests:
        raise CardError(f"Request limit must be 1..{ceiling_requests} per run.")
    if type(c.max_total_payload_bytes) is not int or not 1 <= c.max_total_payload_bytes <= 700_000_000:
        raise CardError("Total payload limit must be 1..700,000,000 bytes.")
    if not math.isfinite(c.max_estimated_cost_usd) or not 0 <= c.max_estimated_cost_usd <= 10:
        raise CardError("Estimate cap must be finite, $0..$10.")
    if c.execute is True and not (c.confirm_send_media is True and c.acknowledge_potential_cost is True):
        raise CardError("Actual sending requires both explicit media and possible-charge confirmations.")
    if type(c.execute) is not bool:
        raise CardError("execute must be boolean.")


def local_input(path) -> Path:
    raw = str(path)
    if "://" in raw or raw.startswith(("//","\\\\","file:","data:")):
        raise CardError("Only explicitly selected local audio/video files are allowed; no URLs or UNC paths.")
    p = Path(raw).expanduser().resolve(strict=True)
    if str(p).startswith(("//","\\\\")) or not p.is_file() or p.suffix.lower() not in EXTENSIONS:
        raise CardError("Input must be a local regular supported audio/video file.")
    return p


def _quiet_cut(pcm: bytes, target: int):
    """Cut before target at a low-energy 100ms window; retain all original samples."""
    n = len(pcm)//SAMPLE_BYTES
    if n < target:
        return n
    span = SR * 2
    window = SR // 10
    vals = array.array("h", pcm[(target-span)*2:target*2])
    if sys.byteorder != "little": vals.byteswap()
    best = min(range(0, len(vals)-window+1, window),
               key=lambda i: sum(v*v for v in vals[i:i+window]))
    return target-span+best+window//2


def _make_clip(pcm, first, dst):
    with wave.open(str(dst), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(SAMPLE_BYTES)
        out.setframerate(SR)
        out.writeframes(pcm)
    payload = dst.read_bytes()
    return Clip(dst,first,first+len(pcm)//2,len(payload),hashlib.sha256(payload).hexdigest())


def prepare(source: Path, work: Path, c: Config):
    """Decode once through FFmpeg, preflight every valid WAV clip before HTTP."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise CardError("FFmpeg is required for local audio decoding.")
    # Explicit protocol + demuxer allowlists reject URL fetching and playlist formats.
    args = [ffmpeg,"-nostdin","-hide_banner","-loglevel","error",
            "-protocol_whitelist","file,pipe","-format_whitelist",FORMAT_WHITELIST,
            "-i",str(source),"-map","0:a:0","-vn","-ac","1","-ar",str(SR),"-acodec","pcm_s16le",
            "-t",str(c.max_audio_seconds+1),"-f","s16le","pipe:1"]
    size = CLIP_SECONDS * SR * SAMPLE_BYTES
    pending = b""
    offset = 0
    clips = []
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            while True:
                buf = pending + proc.stdout.read(size-len(pending))
                if not buf: break
                if len(buf)%2:
                    raise CardError("Malformed PCM output.")
                pending = b""
                if len(buf)==size:
                    cut = _quiet_cut(buf, CLIP_SECONDS*SR)*2
                    pending, buf = buf[cut:], buf[:cut]
                total = offset+len(buf)//2
                if total > c.max_audio_seconds*SR:
                    raise CardError("Full source exceeds audio-seconds cap. No requests sent.")
                # Limit before writing more temporary data.
                if len(clips) >= c.max_requests:
                    raise CardError("Full source needs more requests than the cap. No requests sent.")
                clip = _make_clip(buf, offset, work/f"clip-{len(clips)+1:04d}.wav")
                if clip.raw_bytes > RAW_LIMITS[c.provider]:
                    raise CardError("A valid WAV exceeds the local provider byte cap.")
                clips.append(clip)
                offset = total
            if proc.wait()!=0:
                raise CardError("FFmpeg could not decode the complete local audio.")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if not clips:
        raise CardError("No audio samples found.")
    return clips


def multipart(payload: bytes, c: Config):
    boundary = BOUNDARY.encode("ascii")
    fields = [("model",c.model),("response_format","verbose_json"),
              ("timestamp_granularities[]","segment"),("temperature","0")]
    if c.language != "auto": fields.append(("language",c.language))
    if boundary in payload:
        raise CardError("Unexpected multipart boundary collision.")
    parts = []
    for key,value in fields:
        parts.append(b"--"+boundary+b'\r\nContent-Disposition: form-data; name="'+key.encode()+b'"\r\n\r\n'+value.encode()+b"\r\n")
    parts.append(b"--"+boundary+b'\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\nContent-Type: audio/wav\r\n\r\n'+payload+b"\r\n")
    parts.append(b"--"+boundary+b"--\r\n")
    return b"".join(parts), "multipart/form-data; boundary="+BOUNDARY


def request_body(payload: bytes, c: Config):
    if c.provider == "cloudflare":
        fields = {"audio":base64.b64encode(payload).decode("ascii"),"task":"transcribe",
                  "condition_on_previous_text":False}
        if c.language != "auto": fields["language"]=c.language
        return json.dumps(fields,separators=(",",":")).encode("utf8"),"application/json"
    return multipart(payload,c)


def plan_for(clips, c: Config):
    seconds = sum(x.seconds for x in clips)
    # Conservative integer-second accounting for request-based billing.
    bill_seconds = sum(max(10,math.ceil(x.seconds)) if c.provider=="groq" else math.ceil(x.seconds) for x in clips)
    payload_bytes = sum(len(request_body(x.path.read_bytes(),c)[0]) for x in clips)
    if len(clips)>c.max_requests or seconds>c.max_audio_seconds or payload_bytes>c.max_total_payload_bytes:
        raise CardError("Complete input exceeds configured request/audio/encoded-payload cap. No requests sent.")
    if c.provider=="groq" and bill_seconds>1800:
        raise CardError("Conservative Groq billed audio seconds exceed the public free-tier hourly reference (1,800 audio seconds = 30 audio minutes per clock hour). No requests sent.")
    neurons = sum(math.ceil(math.ceil(x.seconds)/60*46.63) for x in clips) if c.provider=="cloudflare" else None
    if neurons is not None and neurons>10_000:
        raise CardError("Cloudflare estimated neurons exceed the account free-day reference. No requests sent.")
    estimated_cost = round(bill_seconds*MODELS[c.provider][c.model],8)
    if estimated_cost > c.max_estimated_cost_usd:
        raise CardError("Conservative paid-rate estimate exceeds price cap. No requests sent.")
    return {"provider":c.provider,"model":c.model,"language":c.language,
            "audio_seconds":seconds,"billable_seconds_estimate":bill_seconds,
            "requests":len(clips),"raw_audio_bytes":sum(x.raw_bytes for x in clips),
            "encoded_payload_bytes":payload_bytes,"cloudflare_neurons_estimate":neurons,
            "paid_rate_usd_estimate":estimated_cost,
            "timestamp_kind":"actual_audio_clip_boundaries_not_word_timestamps",
            "quota_note":"Local per-run reference estimate, not provider balance, daily/hourly or other app usage. Account status, taxes, prices and rate limits can change; paid plans may charge. Check account limits and spending controls before sending.",
            "max_audio_seconds":c.max_audio_seconds,"max_requests":c.max_requests,
            "max_payload_bytes":c.max_total_payload_bytes,"max_estimated_cost_usd":c.max_estimated_cost_usd,
            "clips":[{"index":i,"first_sample":x.first,"last_sample":x.last,
                      "seconds":x.seconds,"sha256":x.sha256,"wav_bytes":x.raw_bytes}
                    for i,x in enumerate(clips,1)]}


def credential(name):
    value = os.environ.get(name)
    if value is None:
        try:
            from google.colab import userdata
            value=userdata.get(name)
        except Exception:
            value=None
    if not isinstance(value,str) or not value.strip() or "\n" in value or "\r" in value:
        raise CardError(f"Missing or invalid secret: {name}. Use environment or Colab Secrets.")
    return value.strip()


def provider_credentials(c):
    if c.provider=="cloudflare":
        account=credential("CLOUDFLARE_ACCOUNT_ID")
        if not re.fullmatch(r"[0-9a-fA-F]{32}",account):
            raise CardError("Invalid Cloudflare account identifier format.")
        return credential("CLOUDFLARE_API_TOKEN"), account
    return credential("GROQ_API_KEY"), None


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _http_request(url, body, content_type, token):
    # No redirects: never forward token/audio to another URL. No retries or SDK
    # retry behavior. No provider exception bodies, credentials, or URLs logged.
    req = urllib.request.Request(url, data=body, method="POST",
          headers={"Authorization":"Bearer "+token,"Content-Type":content_type,
                   "Accept":"application/json","User-Agent":"fixed-asr-card/1.0"})
    try:
        # No environment-configured proxies: send only to the exact official HTTPS host.
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect())
        with opener.open(req,timeout=120) as resp:
            if not 200<=resp.status<300:
                raise CardError(f"Provider HTTP {resp.status}; stopped, no retry.")
            raw=resp.read(MAX_RESPONSE_BYTES+1)
    except urllib.error.HTTPError as e:
        raise CardError(f"Provider HTTP {e.code}; stopped, no retry or fallback. Charge may have occurred.") from None
    except (urllib.error.URLError,TimeoutError, OSError, ValueError):
        raise CardError("Provider network/timeout error; stopped, no retry or fallback. Charge may have occurred.") from None
    if len(raw)>MAX_RESPONSE_BYTES:
        raise CardError("Provider response exceeded safe size; stopped. Charge may have occurred.")
    try:
        return json.loads(raw)
    except (ValueError,UnicodeDecodeError):
        raise CardError("Invalid provider JSON; stopped. Charge may have occurred.") from None


def transcribe_one(clip, c, creds, transport=_http_request):
    token,account=creds
    payload=clip.path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=clip.sha256:
        raise CardError("Prepared clip changed; stopped.")
    body,content_type=request_body(payload,c)
    if c.provider=="cloudflare":
        url="https://api.cloudflare.com/client/v4/accounts/"+account+"/ai/run/"+c.model
    else:
        url="https://api.groq.com/openai/v1/audio/transcriptions"
    obj=transport(url,body,content_type,token)
    if not isinstance(obj,dict):
        raise CardError("Unexpected provider response; stopped.")
    if c.provider=="cloudflare":
        if obj.get("success") is not True or obj.get("errors"):
            raise CardError("Cloudflare rejected the request; stopped, no retry or fallback.")
        result=obj.get("result")
    else:
        if obj.get("error") is not None:
            raise CardError("Groq rejected the request; stopped, no retry or fallback.")
        result=obj
    if not isinstance(result,dict) or not isinstance(result.get("text"),str):
        raise CardError("Provider did not return a valid transcription; stopped.")
    # Both providers expose segment data; this card deliberately uses real client
    # clip intervals only. No model-derived word alignment is invented.
    return result["text"].strip()


def _stamp(sample,srt=False):
    millis=sample*1000//SR
    hh,ms=divmod(millis,3_600_000); mm,ms=divmod(ms,60_000); ss,ms=divmod(ms,1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d}{',' if srt else '.'}{ms:03d}"


def _write_exclusive(path,content):
    with path.open("x",encoding="utf8",newline="\n") as f:
        f.write(content)


def _outputs(out, rows, meta, *, partial):
    prefix="partial-" if partial else ""
    _write_exclusive(out/(prefix+"transcript.txt"),"\n".join(x["text"] for x in rows if x["text"])+"\n")
    timed="".join(f'[{_stamp(x["first"])} - {_stamp(x["last"])}] {x["text"]}\n' for x in rows if x["text"])
    _write_exclusive(out/(prefix+"timed.txt"),timed)
    srt=[]; idx=0
    for x in rows:
        if not x["text"] or x["last"]<=x["first"]: continue
        idx+=1
        # SRT millisecond display must be a positive interval even for <1ms tail;
        # omit that cue, not fabricate a longer boundary.
        if x["last"]*1000//SR <= x["first"]*1000//SR:
            idx-=1
            continue
        srt_body="\n".join(line for line in x["text"].splitlines() if line.strip())
        srt.append(f'{idx}\n{_stamp(x["first"],True)} --> {_stamp(x["last"],True)}\n{srt_body}\n')
    _write_exclusive(out/(prefix+"transcript.srt"),"\n".join(srt))
    _write_exclusive(out/(prefix+"metadata.json"),json.dumps(meta,ensure_ascii=False,indent=2)+"\n")


def run_card(c: Config, source, output_dir, *, transport=_http_request,
             secrets=provider_credentials, sleep=time.sleep, monotonic=time.monotonic):
    validate(c)
    source=local_input(source)
    with tempfile.TemporaryDirectory(prefix="asr-card-private-") as tmp:
        clips=prepare(source,Path(tmp),c)
        plan=plan_for(clips,c)
        # Plan is printed before any credential access or network.
        print(json.dumps({k:v for k,v in plan.items() if k!="clips"},ensure_ascii=False,indent=2))
        if not c.execute:
            print("DRY RUN: no audio sent, no API credentials read, no output files created.")
            return plan
        # No automatic fallback: selected provider/model and plan cannot change.
        if not c.confirm_send_media or not c.acknowledge_potential_cost:
            raise CardError("Both confirmations required.")
        creds=secrets(c)
        # Fixed same-source/model fingerprint; refuse a repeated/partial run in
        # this output directory, even when the earlier response was lost.
        h=hashlib.sha256()
        for x in clips: h.update(bytes.fromhex(x.sha256))
        fingerprint=h.hexdigest()[:16]
        model_slug=re.sub(r"[^a-zA-Z0-9._-]+","-",c.model).strip("-")
        stem=re.sub(r"[^a-zA-Z0-9._-]+","-",source.stem).strip(".-")[:48] or "audio"
        root=Path(output_dir).expanduser().resolve()
        root.mkdir(parents=True,exist_ok=True)
        out=root/f"{stem}-{c.provider}-{model_slug}-{fingerprint}"
        try: out.mkdir(exist_ok=False)
        except FileExistsError:
            raise CardError("Output run already exists (possibly partial or charged). Refusing automatic resend/overwrite.") from None
        _write_exclusive(out/"plan.json",json.dumps(plan,ensure_ascii=False,indent=2)+"\n")
        rows=[]; attempts=0; status="completed"; last_started=None
        error=None
        try:
            for i,x in enumerate(clips,1):
                # Keep <=10 Groq starts per rolling minute within this process.
                if c.provider=="groq" and last_started is not None:
                    delta=6.1-(monotonic()-last_started)
                    if delta>0:sleep(delta)
                last_started=monotonic()
                attempts+=1
                # Record attempted request BEFORE sending: ambiguity after failure
                # is retained, and never automatically retried.
                _write_exclusive(out/f"request-{i:04d}.attempt.json",
                    json.dumps({"index":i,"first_sample":x.first,"last_sample":x.last,
                                "attempt_utc":datetime.now(timezone.utc).isoformat(),
                                "status":"attempted_may_be_charged"},indent=2)+"\n")
                text=transcribe_one(x,c,creds,transport)
                row={"first":x.first,"last":x.last,"text":text}
                _write_exclusive(out/f"request-{i:04d}.result.json",json.dumps(row,ensure_ascii=False)+"\n")
                rows.append(row)
        except (Exception,KeyboardInterrupt) as exc:
            status="stopped_partial"
            error=str(exc) if isinstance(exc,CardError) else "Interrupted or local processing failure; last attempted request may have been charged. No automatic retry."
        meta={**plan,"status":status,"requests_attempted":attempts,"requests_succeeded":len(rows),
              "unattempted_requests":len(clips)-attempts,
              "completed_audio_seconds":sum((x["last"]-x["first"])/SR for x in rows),
              "attempted_audio_seconds":sum(x.seconds for x in clips[:attempts]),
              "potential_charge_note":"Any attempted request, including HTTP errors/timeouts, may consume quota or cost. No retry or provider fallback.",
              "error":error}
        _outputs(out,rows,meta,partial=status!="completed")
        if error:
            raise CardError("Stopped. Partial output and request ledger preserved. "+error)
        print("Completed. TXT, timed TXT, SRT and metadata saved in the new run folder.")
        return meta


def main(argv=None):
    parser=argparse.ArgumentParser(description="Fixed cloud Whisper transcription. Dry-run by default.")
    parser.add_argument("--provider",choices=sorted(MODELS),required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--input",required=True,help="One local file you are authorized to send")
    parser.add_argument("--output-dir",default="cloud_asr_outputs")
    parser.add_argument("--language",default="ja")
    parser.add_argument("--max-audio-seconds",type=int,default=600)
    parser.add_argument("--max-total-payload-bytes",type=int,default=40_000_000)
    parser.add_argument("--max-requests",type=int,default=30)
    parser.add_argument("--max-estimated-cost-usd",type=float,default=0.10)
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--confirm-send-media",action="store_true")
    parser.add_argument("--acknowledge-potential-cost",action="store_true")
    args=parser.parse_args(argv)
    options=vars(args).copy(); source=options.pop("input"); out=options.pop("output_dir")
    try:
        run_card(Config(**options),source,out)
    except (CardError,OSError):
        exc=sys.exc_info()[1]
        print(str(exc) if isinstance(exc,CardError) else "Local I/O failed. No automatic retry.",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())
