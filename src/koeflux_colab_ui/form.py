#@title 🎛️ ②｜設定フォーム（基本＋詳細） {display-mode:"form"}
# 失敗時に前回の設定で実行しないよう無効化する。
config = None
form_validated = False
#@markdown ## 🚀 基本設定
#@markdown **通常はここだけ。** 初期値：Drive一括 / Haas FP16 / 日本語 / TXT＋SRT。
#@markdown 設定を確認するだけなら plan_only をON（最後の実行セルも処理しません）。設定を変更したら必ずこのセルの ▶ を押し直してから、最後の実行セルへ進んでください。
plan_only = False #@param {type:"boolean"}
#@markdown ### 1｜何を文字起こしする？
#@markdown drive_all＝指定フォルダ内を一括、drive_single＝1本、url_single＝URL1本、url_playlist＝プレイリスト。
input_mode = "drive_all" #@param ["drive_all","drive_single","url_single","url_playlist"]
#@markdown **Drive 1本の場合**：ファイル名だけ（例 meeting.wav）。全件の場合は空欄でOK。
specific_filename = "" #@param {type:"string"}
#@markdown **URLの場合だけ**：URLを入力し、許可済みの音声・動画であることを確認後チェック。URLモード以外は空欄でOK。
video_url = "" #@param {type:"string"}
authorized_url = False #@param {type:"boolean"}
#@markdown プレイリストのみ最大件数（1～500）。個別URL・Drive入力には使いません。
playlist_limit = 50 #@param {type:"integer"}
#@markdown ### 2｜どのモデルと言語で？
#@markdown **迷ったら haas-ja-v1.5 / ja**。細かな字幕タイミングなら cohere2、速度重視の候補は whisper-large-v3-turbo / granite-turboctc。日本語専用モデルは ja を選択。
model_preset = "haas-ja-v1.5" #@param ["haas-ja-v1.5","haas-ja-v1.5-int8","cohere2","cohere2-nano","whisper-large-v3-turbo","whisper-large-v3","kotoba-whisper-v2.0","haas-ja-v1.5-q6k","klab-asr-v1.0-f16","klab-asr-v1.0-q4k","kanaria-v1.0-q4k","kanaria-v1.0-q8","granite-turboctc","kitsune-p0.3b","kitsune-p0.1b","kitsune-p0.05b","kitsune-t0.6b","parakeet-ja","parakeet-ja-dialogue","haas-ja-v1.5-fast-experimental"]
language = "ja" #@param ["ja","auto","en","zh","ko","fr","de","es","it","pt","el","nl","pl","vi","ar"] {allow-input:true}
#@markdown ### 3｜どの形式で保存する？
#@markdown both＝TXT＋SRT（初期値）、all＝TXT＋SRT＋時刻付きTXT、txt／srt／timed_txt は単独形式。上書きは原則OFF。
output_format = "both" #@param ["txt","srt","both","timed_txt","all"]
overwrite = False #@param {type:"boolean"}
#@markdown ---
#@markdown ## ⚙️ 高度な設定（通常は変更不要）
#@markdown ### A｜Google Drive・保存オプション
#@markdown 従来のフォルダ階層を保持しています。必要な場合のみパスを変更してください（入力と出力は別フォルダ）。
input_dir = "/content/drive/MyDrive/Colab/Whisper_Transcripts/input_audio" #@param {type:"string"}
output_dir = "/content/drive/MyDrive/Colab/Whisper_Transcripts/output_transcripts" #@param {type:"string"}
include_metadata = True #@param {type:"boolean"}
legacy_header = False #@param {type:"boolean"}
#@markdown ### B｜認識の詳細・速度／メモリ
#@markdown precision＝auto を推奨。batch_seconds は処理単位で、モデルによってさらに短い区間へ分割されます。
#@markdown clean は対応モデルの整文モード、verbatim は発話を忠実に近づけるモード。VADは無音区間を除くため認識結果が変わる場合があります。
#@markdown beam_size は対応モデルのみ。GPUが使えない場合にCPUを許可するには allow_cpu を明示的にON。
precision = "auto" #@param ["auto","float16","bfloat16","float32","int8_float16","int8","q6_k","q4_k","q8_0"]
batch_seconds = 60 #@param {type:"slider", min:10, max:180, step:5}
transcript_mode = "verbatim" #@param ["verbatim","clean"]
use_vad_filter = False #@param {type:"boolean"}
vad_min_silence_duration_ms = 500 #@param {type:"slider", min:100, max:2000, step:100}
beam_size = 1 #@param {type:"slider", min:1, max:10, step:1}
allow_cpu = False #@param {type:"boolean"}
#@markdown ### C｜軽量・特殊エンジン
#@markdown GGUF（Haas Q6 / KLab / Kanaria）は speech.cpp。VulkanはCUDAと異なり、CPUは明示選択＋allow_cpu が必要。KLabは非商用研究用途、Kitsuneは非商用用途限定。
#@markdown KitsuneはCTC/Seq2Seq（T4ではauto／FP32）。Granite・Parakeetは録音済み音声向け。追加の時刻出力は実音声区間単位（単語時刻ではありません）。
#@markdown Haasネイティブ高速版は試験機能。Linux Python 3.13・uv・SM80以上のネイティブBF16 GPU・ドライバ580以上が必要でT4不可。明示許可が必要です。
speechcpp_device = "vulkan" #@param ["vulkan","cpu"]
haas_fast_opt_in = False #@param {type:"boolean"}
#@markdown ### D｜URLダウンロード管理
#@markdown 通常は一時音声を自動削除。保持する場合だけ preserve_downloads をON。容量上限は1～8192 MiB（初期値1024）。
max_download_mb = 1024 #@param {type:"integer"}
preserve_downloads = False #@param {type:"boolean"}
download_dir = "/content/drive/MyDrive/Colab/Whisper_Transcripts/downloaded_audio" #@param {type:"string"}
#@markdown ### E｜Gemini後処理（任意・初期OFF）
#@markdown **ONにすると文字起こし本文をGoogle Gemini APIへ送信します（料金が発生する場合あり）。** 要約、翻訳、カスタム指示から選択。翻訳はSRTの番号と時刻を保ちます。
#@markdown APIキーはColabの鍵マークで GEMINI_API_KEY を登録。Notebookにはキーを書かないでください。
gemini_enabled = False #@param {type:"boolean"}
gemini_mode = "summary" #@param ["summary","translate","custom"]
#@markdown モデルの既定値は **Gemini Helium**。Neon・Carbonは有料API枠のみ。Hydrogen・3.8 Flash・3.5 Flash-Lite・Heliumは無料枠もありますが、利用可否・上限・料金はAPIキーのプロジェクトによります。
#@markdown `gemini-flash-latest` は自動更新される別名です。固定モデルIDを推奨します。`gemini_custom_model` が空欄でなければ選択欄より優先します。エラー時に別モデルへ自動変更しません。
#@markdown 無料枠では送信内容がGoogleのサービス改善に使われる場合があります。機密情報を送信しないでください。[モデル一覧](https://aistudio.google.com/docs/models)・[料金](https://aistudio.google.com/docs/pricing)
gemini_model = "gemini-helium" #@param ["gemini-helium","gemini-4-neon","gemini-4-carbon","gemini-4-hydrogen","gemini-3.8-flash","gemini-3.5-flash-lite","gemini-flash-latest"]
gemini_custom_model = "" #@param {type:"string"}
gemini_target_language = "日本語" #@param {type:"string"}
gemini_prompt = "" #@param {type:"string"}
gemini_dir = "/content/drive/MyDrive/Colab/Whisper_Transcripts/gemini_outputs" #@param {type:"string"}

# --- Pure configuration validation (no IO, no engine/Drive/Gemini/URL calls) ---
import ipaddress as _form_ipaddress
import posixpath as _form_posixpath
from urllib.parse import urlsplit as _form_urlsplit

_FORM_MODELS = (
    "haas-ja-v1.5","haas-ja-v1.5-int8","cohere2","cohere2-nano",
    "whisper-large-v3-turbo","whisper-large-v3","kotoba-whisper-v2.0",
    "haas-ja-v1.5-q6k","klab-asr-v1.0-f16","klab-asr-v1.0-q4k",
    "kanaria-v1.0-q4k","kanaria-v1.0-q8","granite-turboctc",
    "kitsune-p0.3b","kitsune-p0.1b","kitsune-p0.05b","kitsune-t0.6b",
    "parakeet-ja","parakeet-ja-dialogue","haas-ja-v1.5-fast-experimental",
)
_FORM_GGUF = {
    "haas-ja-v1.5-q6k": "q6_k", "klab-asr-v1.0-f16": "float16",
    "klab-asr-v1.0-q4k": "q4_k", "kanaria-v1.0-q4k": "q4_k",
    "kanaria-v1.0-q8": "q8_0",
}
_FORM_OUTPUTS = {
    "txt": "TXT", "srt": "SRT", "both": "TXT + SRT",
    "timed_txt": "時刻付きTXT", "all": "TXT + SRT + 時刻付きTXT",
}
_FORM_MODES = {
    "drive_all":"Drive一括", "drive_single":"Drive 1ファイル",
    "url_single":"URL 1本", "url_playlist":"プレイリスト",
}


def _form_validate_public_url(value):
    """Syntax-only check. No DNS, requests, download, or URL logging."""
    value = str(value or "").strip()
    if not value or any(ord(ch)<32 or ch.isspace() for ch in value) or "\\" in value:
        raise ValueError("video_url に空白・制御文字のないURLを入力してください。")
    try:
        p = _form_urlsplit(value)
        host = (p.hostname or "").lower().rstrip(".")
        _ = p.port
    except ValueError:
        raise ValueError("video_url のURL形式が不正です。") from None
    if p.scheme.lower() not in {"http","https"} or not host:
        raise ValueError("video_url は http:// または https:// で指定してください。")
    if p.username is not None or p.password is not None:
        raise ValueError("認証情報を含むURLは指定できません。")
    if host in {"localhost","localhost.localdomain"} or host.endswith(".local"):
        raise ValueError("ローカルネットワークのURLは指定できません。")
    try:
        addr = _form_ipaddress.ip_address(host)
    except ValueError:
        return
    if not addr.is_global:
        raise ValueError("非公開ネットワークのURLは指定できません。")


def _form_int_range(config, key, low, high):
    value = config[key]
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} は {low}〜{high} の整数にしてください。")


def prepare_form_config(draft):
    """Return a shallow copy with the exact existing config fields unchanged."""
    c = dict(draft)
    # Form-only override; never add a new field to the backend configuration.
    override = c.pop("gemini_custom_model", "")
    if not isinstance(override, str):
        raise ValueError("GeminiのモデルIDは文字列で指定してください。")
    if override.strip():
        c["gemini_model"] = override.strip()
    mode, preset, precision = c["input_mode"], c["model_preset"], c["precision"]
    if mode not in _FORM_MODES or preset not in _FORM_MODELS or c["output_format"] not in _FORM_OUTPUTS:
        raise ValueError("入力モード・モデル・出力形式を確認してください。")
    for key in ("authorized_url","include_metadata","legacy_header","overwrite","gemini_enabled",
                "use_vad_filter","allow_cpu","haas_fast_opt_in","preserve_downloads"):
        if type(c[key]) is not bool:
            raise ValueError(f"{key} はチェックボックスで指定してください。")
    for key in ("input_dir","output_dir"):
        if not isinstance(c[key],str) or not c[key].strip() or "\x00" in c[key]:
            raise ValueError(f"{key} にフォルダを指定してください。")
    def norm(value):
        return _form_posixpath.normpath(str(value).strip())
    if norm(c["input_dir"]) == norm(c["output_dir"]):
        raise ValueError("入力と出力には別のフォルダを指定してください。")
    if mode == "drive_single":
        name = str(c["specific_filename"] or "").strip()
        if not name or name in {".",".."} or any(ch in name for ch in "/\\:") or any(ord(ch)<32 for ch in name):
            raise ValueError("specific_filename はパスではなくファイル名だけを指定してください。")
    if mode.startswith("url_"):
        if c["authorized_url"] is not True:
            raise ValueError("許可された動画・音声の場合のみ authorized_url をONにしてください。")
        _form_validate_public_url(c["video_url"])
        _form_int_range(c,"max_download_mb",1,8192)
        if mode == "url_playlist":
            _form_int_range(c,"playlist_limit",1,500)
        if c["preserve_downloads"] and not str(c["download_dir"] or "").strip():
            raise ValueError("音声を保持する場合は download_dir を指定してください。")
    _form_int_range(c,"batch_seconds",10,180)
    _form_int_range(c,"vad_min_silence_duration_ms",100,2000)
    _form_int_range(c,"beam_size",1,10)
    if c["transcript_mode"] not in {"verbatim","clean"}:
        raise ValueError("transcript_mode を確認してください。")
    if c["speechcpp_device"] not in {"vulkan","cpu"}:
        raise ValueError("speechcpp_device を確認してください。")
    allowed_precisions = {"auto","float16","bfloat16","float32","int8_float16","int8","q6_k","q4_k","q8_0"}
    if precision not in allowed_precisions:
        raise ValueError("precision を確認してください。")
    lang = str(c["language"] or "").strip().lower()
    if lang != "auto" and not (len(lang)==2 and lang.isascii() and lang.isalpha()):
        raise ValueError("language は2文字の言語コード、または auto を指定してください。")
    ja_only = preset.startswith(("haas-","klab-","kanaria-","kitsune-","parakeet-","kotoba-"))
    if ja_only and lang != "ja":
        raise ValueError("このモデルは日本語専用です。language=ja を選んでください。")
    if preset == "haas-ja-v1.5":
        model_precision = {"auto","float16"}
    elif preset == "haas-ja-v1.5-int8":
        model_precision = {"auto","int8"}
        if c["allow_cpu"] is not True:
            raise ValueError("Haas INT8 はCPU専用です。allow_cpu をONにしてください。")
    elif preset in _FORM_GGUF:
        model_precision = {"auto",_FORM_GGUF[preset]}
        if c["speechcpp_device"] == "cpu" and c["allow_cpu"] is not True:
            raise ValueError("GGUFのCPU利用には allow_cpu=ON が必要です。")
    elif preset.startswith("kitsune-"):
        model_precision = {"auto","float32","bfloat16"}
    elif preset.startswith("parakeet-"):
        model_precision = {"auto","float32"}
    elif preset == "granite-turboctc":
        model_precision = {"auto","float32","float16","bfloat16"}
        if lang not in {"auto","ja","en","fr","de","es","pt","it"}:
            raise ValueError("Graniteは日本語・英語・仏語・独語・西語・葡語・伊語（自動判定）に対応します。")
    elif preset.startswith("cohere"):
        model_precision = {"auto","float16","bfloat16","float32"}
        if lang not in {"auto","en","fr","de","it","es","pt","el","nl","pl","zh","ja","ko","vi","ar"}:
            raise ValueError("Cohereの対応言語を language から選んでください。")
    elif preset == "haas-ja-v1.5-fast-experimental":
        model_precision = {"auto","bfloat16"}
        if not c["haas_fast_opt_in"] or c["use_vad_filter"] or c["beam_size"] != 1:
            raise ValueError("Haas高速実験版は明示許可ON・VAD OFF・beam_size=1 が必要です。")
    else:
        model_precision = allowed_precisions - {"q6_k","q4_k","q8_0"}
    if precision not in model_precision:
        raise ValueError("選択したモデルと precision の組み合わせが不正です。迷った場合は auto に戻してください。")
    if c["gemini_enabled"]:
        if c["gemini_mode"] not in {"summary","translate","custom"} or not str(c["gemini_model"] or "").strip():
            raise ValueError("Geminiのモードとモデルを指定してください。")
        if not str(c["gemini_dir"] or "").strip() or norm(c["gemini_dir"]) in {norm(c["input_dir"]),norm(c["output_dir"])}:
            raise ValueError("Gemini出力専用フォルダを指定してください。")
        if c["gemini_mode"] == "translate" and not str(c["gemini_target_language"] or "").strip():
            raise ValueError("翻訳先言語を指定してください。")
        if c["gemini_mode"] == "custom" and not str(c["gemini_prompt"] or "").strip():
            raise ValueError("カスタム指示を入力してください。")
    return c


def show_form_plan(c, plan_only=False):
    """Non-sensitive summary only; no path enumeration, URL, prompt, credentials or media."""
    print("✅ 設定確認完了")
    print("─" * 42)
    print(f"入力   : {_FORM_MODES[c['input_mode']]}")
    print(f"モデル : {c['model_preset']} / 言語 {c['language']} / 精度 {c['precision']}")
    print(f"出力   : {_FORM_OUTPUTS[c['output_format']]} / メタデータ {'ON' if c['include_metadata'] else 'OFF'}")
    print(f"上書き : {'ON' if c['overwrite'] else 'OFF（保存済みスキップ）'}")
    print(f"Gemini : {'ON（本文を外部APIへ送信）' if c['gemini_enabled'] else 'OFF'}")
    if c["input_mode"] == "url_playlist":
        print(f"最大件数: {c['playlist_limit']}")
    if c["model_preset"].startswith("klab-"):
        print("ライセンス: 非商用研究用途限定 (CC BY-NC 4.0)")
    elif c["model_preset"].startswith("kitsune-"):
        print("ライセンス: 非商用用途限定 (CC BY-NC 4.0)")
    print("─" * 42)
    print("確認モード: 実行しません。" if plan_only is True else "次の実行セルで処理を開始します。")

_form_draft = dict(input_mode=input_mode, input_dir=input_dir, specific_filename=specific_filename,
    video_url=video_url, authorized_url=authorized_url, playlist_limit=playlist_limit,
    model_preset=model_preset, language=language, output_format=output_format, output_dir=output_dir,
    include_metadata=include_metadata, legacy_header=legacy_header, overwrite=overwrite,
    gemini_enabled=gemini_enabled, gemini_mode=gemini_mode, gemini_model=gemini_model,
    gemini_custom_model=gemini_custom_model,
    gemini_target_language=gemini_target_language, gemini_prompt=gemini_prompt, gemini_dir=gemini_dir,
    precision=precision, batch_seconds=batch_seconds, transcript_mode=transcript_mode,
    use_vad_filter=use_vad_filter, vad_min_silence_duration_ms=vad_min_silence_duration_ms,
    beam_size=beam_size, allow_cpu=allow_cpu, max_download_mb=max_download_mb,
    speechcpp_device=speechcpp_device, haas_fast_opt_in=haas_fast_opt_in,
    preserve_downloads=preserve_downloads, download_dir=download_dir)
if type(plan_only) is not bool:
    raise ValueError("plan_only はチェックボックスで指定してください。")
config = prepare_form_config(_form_draft)
form_validated = True
show_form_plan(config, plan_only)
