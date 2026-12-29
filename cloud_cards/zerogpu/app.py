"""KoeFlux ASR / ZeroGPU demo. Upload only, no CPU inference fallback."""
from __future__ import annotations

import atexit
import os
from pathlib import Path
import shutil
import tempfile

# Scope all Gradio media cache and generated files to this process's temp directory.
# There are no user API credentials, URL fetching fields, or persistent volumes.
ROOT = Path(tempfile.mkdtemp(prefix="koeflux-zero-"))
UPLOAD_ROOT = ROOT / "gradio"
RESULT_ROOT = ROOT / "results"
UPLOAD_ROOT.mkdir(mode=0o700)
RESULT_ROOT.mkdir(mode=0o700)
os.environ["GRADIO_TEMP_DIR"] = str(UPLOAD_ROOT)
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
atexit.register(lambda: shutil.rmtree(ROOT, ignore_errors=True))

# Import spaces before torch/model initialization so the ZeroGPU CUDA emulation
# mechanism is in place. Real CUDA becomes available inside @spaces.GPU.
import spaces
import gradio as gr
import torch
from transformers import AutoModelForCTC, AutoProcessor

from core import (MODEL_ID, MODEL_REVISION, SAMPLE_RATE, GPU_DURATION_SECONDS, GPU_SIZE,
                  MAX_UPLOAD_BYTES, DOWNLOAD_TTL_SECONDS, UserInputError,
                  process_request, transcribe_on_cuda)

# Official ZeroGPU lifecycle: global root-module load to cuda, not moving one
# model to the GPU for every request. No CPU fallback if the Space is misconfigured.
PROCESSOR = AutoProcessor.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False, token=False)
if int(PROCESSOR.feature_extractor.sampling_rate) != SAMPLE_RATE:
    raise RuntimeError("Unexpected model sampling rate.")
MODEL = AutoModelForCTC.from_pretrained(
    MODEL_ID, revision=MODEL_REVISION, dtype=torch.bfloat16, use_safetensors=True,
    trust_remote_code=False, token=False).to("cuda").eval()


@spaces.GPU(duration=GPU_DURATION_SECONDS, size=GPU_SIZE)
def gpu_transcribe(audio):
    return transcribe_on_cuda(audio, MODEL, PROCESSOR, torch)


def submit(upload, consent):
    try:
        text, result = process_request(upload, consent, UPLOAD_ROOT, RESULT_ROOT, gpu_transcribe)
        return text, result
    except UserInputError as error:
        raise gr.Error(str(error)) from None
    except Exception:
        # No uploaded filename, transcription, or backend exception is logged or returned.
        # ZeroGPU quota/device failures and model errors must stop, not fall back to CPU.
        raise gr.Error("GPU割り当て、残り時間、または推論に問題が発生しました。時間を置いて再試行してください。CPUへの切替は行いません。") from None


with gr.Blocks(title="KoeFlux ASR | ZeroGPU", analytics_enabled=False,
               delete_cache=(60, DOWNLOAD_TTL_SECONDS)) as demo:
    gr.Markdown("# KoeFlux ASR · ZeroGPU Edition\n"
                "**Granite Speech 5.0 TurboCTC** · 日本語優先の短時間デモ\n\n"
                "WAV / FLAC / MP3、20 MiB・30秒まで。1回のGPU予約上限は30秒（48 GB相当の large）。"
                "無料ログインユーザーは原則1日5分のGPU利用枠。実際の残枠・待ち時間はHugging Faceが管理します。\n\n"
                "公開Spaceへのファイル選択はホストに音声を送信します。機密・個人情報を含まない音声だけを選んでください。"
                "このデモはモデルが言語を自動判定します。出力はTXT・時刻付きTXT・SRT・実行情報JSONのZIPです。時刻は音声の区間境界です（単語単位ではありません）。")
    consent = gr.Checkbox(label="非機密音声をSpaceへ送信することを理解しました", value=False)
    upload = gr.File(label="音声ファイル（同意後に選択）", interactive=False, type="filepath",
                     file_count="single", file_types=[".wav", ".flac", ".mp3"])
    consent.change(lambda value: gr.update(interactive=value is True, value=None),
                   inputs=consent, outputs=upload, queue=False, api_visibility="private")
    submit_button = gr.Button("書き起こし", variant="primary")
    text = gr.Textbox(label="文字起こし", lines=8, interactive=False)
    download = gr.File(label="ZIP ダウンロード（約10分で失効）", interactive=False)
    submit_button.click(submit, inputs=[upload, consent], outputs=[text, download],
                        concurrency_limit=1, api_visibility="private")
    gr.Markdown("※ GPU推論は実際のZeroGPU上では未検証です。"
                "動作確認用テンプレートであり、長時間処理・常時稼働API用ではありません。")

demo.queue(default_concurrency_limit=1, max_size=8, api_open=False)

if __name__ == "__main__":
    demo.launch(share=False, show_error=False, max_file_size=MAX_UPLOAD_BYTES,
                footer_links=[], allowed_paths=[])
