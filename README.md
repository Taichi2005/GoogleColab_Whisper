<div align="center">

<img src="docs/assets/hero.svg" alt="KoeFlux ASR — 日本語書き起こしを、もっと自由に。" width="100%">

# KoeFlux ASR — Japanese Speech-to-Text

日本語音声認識・文字起こし（ASR）から字幕・AI 後処理まで。<br>
Haas・Cohere・Whisper などGPU/CPU 20の選択肢と、TPU専用7の選択肢をGoogle Colabから。

[![GPU / CPU Edition](https://img.shields.io/badge/Colab-GPU%20%2F%20CPU-1e8e3e?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/Whisper_Cohere_Unified.ipynb)
[![TPU Edition](https://img.shields.io/badge/Colab-TPU%20Edition-5367e8?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/KoeFlux_ASR_TPU.ipynb)
[![Latest release](https://img.shields.io/github/v/release/Taichi2005/koeflux-asr?display_name=tag&include_prereleases&style=flat)](https://github.com/Taichi2005/koeflux-asr/releases)
[![MIT](https://img.shields.io/github/license/Taichi2005/koeflux-asr?style=flat)](LICENSE)

[English](#overview-english) · [Modern GPU Edition](#modern-gpu-edition) · [ランタイム選択](#無料ランタイムの選び方) · [TPU専用版](#tpu専用版) · [長時間講義の実測](#長時間講義の実測) · [クイックスタート](#クイックスタート) · [モデル選択](#モデル選択) · [機能一覧](#機能一覧) · [検証結果](#検証結果) · [過去のノートブック](#過去のノートブック)

</div>

---

## Overview (English)

> **2026-12-30 · Real lecture benchmark:** On a Colab v5e-1 TPU, Granite TurboCTC transcribed eight Japanese lecture recordings (11 h 13 min 39 s total) in 6 min 7 s across two Drive batches (~110× real time, measured wall time; cache-dependent). All seven TPU presets were tested on real lecture excerpts; three engines were tested on a complete lecture. Forty non-empty ASR output files were verified, and eight Gemini post-processing outputs were saved using a free-tier API project. Four lectures remained unsummarized after HTTP 503 errors. See [long-form benchmark](#長時間講義の実測). No human-verified real-lecture CER, same-condition T4 comparison, TPU URL test or v6e-1 hardware test is claimed.

**KoeFlux ASR** is a Japanese-first automatic speech recognition (ASR) and speech-to-text notebook for Google Colab. It is a practical Whisper alternative for transcribing Japanese audio and video, with 20 selectable GPU/CPU model/runtime presets and a separate 7-preset TPU edition, including Haas-ja v1.5, Cohere Transcribe 2, Whisper, KLab ASR, Kanaria, Kitsune, IBM Granite TurboCTC and NVIDIA Parakeet. Use Google Drive or permitted URL sources, generate TXT, timed TXT, SRT subtitles and JSON processing metadata, and optionally summarize or translate results with Gemini. Speech recognition itself does not require a paid API key.

**Quick start:** [Open in Google Colab](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/Whisper_Cohere_Unified.ipynb), select a GPU runtime, run source setup, choose and run the settings form, then run transcription (Drive mounts only if required). Haas ONNX FP16 is the Japanese-first default. Use T4 + Haas FP16 for practical Japanese transcription; try the v5e-1 TPU edition for experimental inference and Granite TurboCTC for high-throughput Japanese lecture transcription or Cohere Transcribe 2 when recognition quality is prioritized (based on the limited real-lecture comparison below, without a human reference transcript). CPU/GPU requirements and individual model licenses apply; the additional experimental presets have limited verification and are not all tested end-to-end in Colab.

Formerly known as **GoogleColab_Whisper** / GoogleColab Whisper. The earlier rebrand changed headings and badges; Modern GPU uses modular code with isolated backends while retaining all 20 presets. Existing notebook filenames, Google Drive folder structure, releases and commit history are retained.

## 日本語の文字起こしに、もう迷わない

KoeFlux ASR（旧 GoogleColab_Whisper）は、**Haas-ja v1.5 ONNX FP16** を標準モデルにした日本語優先の書き起こしツールです。最新版では、日本語専用モデル、Cohere、Whisper を用途に合わせて切り替えられます。音声認識そのものに有料 API キーは不要です。ファイルを入れ、モデルを選び、セルを実行するだけ。

| 日本語精度重視 | 一つの操作画面 | 既存データとの互換性 |
| :--- | :--- | :--- |
| Haas FP16 を初期選択。合計20種類のモデル・実行方式を選択可能。 | 4つの入力モード、4つの出力形式、任意の Gemini 処理を統合。 | 従来の Google Drive フォルダとノートブックを維持。入力ファイルは変更しない。 |

**[GPU版を開く ↗](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/Whisper_Cohere_Unified.ipynb)** · **[TPU版を開く ↗](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/KoeFlux_ASR_TPU.ipynb)** · [GPU版リリース](https://github.com/Taichi2005/koeflux-asr/releases) · [TPU版を含む最新r3リリース](https://github.com/Taichi2005/koeflux-asr/releases/tag/modern-gpu-2026.12.30-r3)

> **NEW · TPU実講義ベンチマーク（2026-12-30）**<br> v5e-1で8本・総計11時間13分の日本語講義を6分07秒で書き起こし。全7モデルの講義区間比較、3モデルの長時間処理、Gemini無料枠の8成果物を検証しました。キャッシュ状態などの条件を含む[詳しい実測表](#長時間講義の実測)。

## Modern GPU Edition

<img src="docs/assets/modern-hero.svg" alt="KoeFlux ASR Modern GPU Edition" width="100%">

[![Open Modern in Colab](https://img.shields.io/badge/Colab-Modern%20GPU-41b9a6?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/Whisper_Cohere_Unified.ipynb)
[![Legacy GPU / CPU](https://img.shields.io/badge/Colab-Legacy%20GPU%20%2F%20CPU-68737e?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/archive/Whisper_Cohere_Unified_legacy_2026.12.29.ipynb)
[![TPU Edition](https://img.shields.io/badge/Colab-TPU-5367e8?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/KoeFlux_ASR_TPU.ipynb)

**T4実機検証済みのModern GPU版**を従来の統合版URLに反映しました。旧版は完全一致で保管しています。

|  | Modern GPU（現行） | 旧GPU/CPU（保管） | TPU専用版 |
| :--- | :--- | :--- | :--- |
| モデル | 20プリセット | 20プリセット | 7プリセット |
| 初期選択 | Haas FP16 | Haas FP16 | Granite TurboCTC TPU |
| 検証 | 57件のオフラインQA・T4短音声の実機検証（詳細下記） | 既存実測記録 | v5e-1実機・7/7モデル成功 |

### Modern GPUの特色

- T4での実行を対象にしたCUDA実演算チェック。GPU要件を満たさない場合は停止します。
- モデルの依存関係を必要に応じてバックエンド別のワーカー環境に隔離し、Colabの基盤Python環境を変更しない構成。
- 上から実行する新しいColab Form、再現性を高める独立パッケージと自己完結型ノートブック。
- 既存のDrive階層・入力・出力設定、任意のGemini処理（初期値は無効）を維持。既定はGemini Helium、7選択肢＋任意モデルIDを指定できます。
- CUDA 13のLinux x86_64でWhisper系を選ぶ場合のみ、CTranslate2 4.9.5用のCUDA 12.8ライブラリを隔離環境内に準備します（初回ダウンロード約595 MB、他のバックエンド・基盤PyTorchを変更しません）。
- 意図しないCPUへの自動切替を避け、CPU対応プリセットは明示許可した場合のみ利用。

[Modern GPUの利用ガイド](docs/modern-colab-guide.md) · [Release / 配布ファイル](https://github.com/Taichi2005/koeflux-asr/releases/tag/modern-gpu-2026.12.30-r3) · [QA記録](docs/modern-qa.md)

> [!NOTE]
> T4・日本語合成音声16.15秒1件で、r2実機のHaas FP16、Cohere 2、Granite TurboCTC、Cohere Nanoを確認。CUDA 13でのWhisper系の初回エラーはCUDA 12互換ライブラリ不足と確認し、一時修正でWhisper Turbo・large-v3・Kotobaを処理できました。現行r3そのものでもWhisper TurboはT4で成功（認識・保存0.92秒、ピーク955 MiB、4形式出力）。さらに同じr3でHaas FP16の68.36秒合成音声（三分割、4形式出力）と再実行スキップ・出力ハッシュ一致を確認しました。VADを有効にした同音声でも16発話区間・全16文・4形式出力を確認しました。Kitsune P-0.3Bも短音声で処理・4形式出力を確認しましたが、分割境界での誤認識・余分な末尾発話がありました。現在のT4にはVulkan ICDがなく、GGUFのVulkan推論は未確認です。Parakeet jaはColab Python 3.13の内側NeMo環境構築（ensurepip）で失敗し、認識未確認です。[QA記録](docs/modern-qa.md)。TPUの長時間講義の追加実測は下記を参照。T4での実際の長時間講義・URL入力は未検証です。

> **公開後のGemini実API検証（2026-12-30）**：無料枠の `gemini-3.8-flash` で合成音声の要約をエンドツーエンドで保存できました。同じ版の後処理関数とSDKで英語字幕翻訳（4区間の連番・時刻一致）とカスタム指示の保存を確認。翻訳の初回統合試行は失敗し、元の4出力は保持されました。`gemini-helium` はモデル情報取得に成功した一方、生成時にHTTP 503（混雑）が発生しました。その後の長時間講義ではHeliumも生成に成功し、一方で複数モデルのHTTP 503を確認しました。詳細は[長時間講義の実測](#長時間講義の実測)。Geminiは初期OFFのままです。[追加QA記録](docs/modern-qa.md#post-release-gemini-api-smoke-2026-12-30)

## 無料ランタイムの選び方

<img src="docs/assets/runtime-comparison.svg" alt="T4 GPUとv5e-1 TPUの公式性能・おすすめモデルと検証状況の比較" width="100%">

**日本語の文字起こしをすぐ始めるなら、T4＋Haas FP16を推奨します。** v5e-1も実機で全7モデルが動作しました。Granite TurboCTCを既定のまま試せます。

| 比較項目 | Tesla T4 GPU | TPU v5e-1 |
| :--- | :--- | :--- |
| 16ビット理論演算性能 | FP16 65 TFLOPS | BF16 197 TFLOPS |
| メモリ | 16 GB GDDR6 | 16 GiB HBM |
| メモリ帯域幅（公称） | 約320 GB/s | 800 GB/s |
| ランタイム | CUDA / ONNX Runtime / CTranslate2 等 | TorchTPU / BF16 |
| KoeFlux での実機検証 | r3 Haas FP16 / Whisper Turbo / Kitsune P-0.3B、r2・暫定修正の追加記録あり | r3 全7プリセット成功、Graniteで実講義8本・約11時間を処理 |
| 無料枠でのおすすめ | **まずはこちら** | **TPUが割り当てられたらこちら** |

理論演算性能は約3.0倍、帯域幅は約2.5倍ですが、FP16とBF16のピーク値の比較にすぎません。モデル、バッチ、入出力、コンパイルやデコードにより実際の速度は変わります。Colabの無料・有料枠とも割当は空き状況に依存し、無料枠での利用を保証するものではありません。

| 目的 | T4 GPU版 | v5e-1 TPU版 |
| :--- | :--- | :--- |
| まず使う・バランス | **`haas-ja-v1.5`** (FP16、既定) | **`granite-turboctc-tpu`** (BF16、既定・実機確認済み) |
| 日本語精度を重視 | `haas-ja-v1.5` | `cohere2-tpu`（講義の定性比較で有力） |
| 短時間で大量処理する候補 | `granite-turboctc` / `whisper-large-v3-turbo` | `granite-turboctc-tpu`（8本の長時間講義で実測済み） |
| 詳細なタイムスタンプ | `cohere2` | TPU版はクリップ境界単位 |

T4のHaas ONNX FP16は、エンコーダーをCUDAで実行し、公式NumPyデコーダーをCPUで処理します。T4上の前版実測では同じ16.15秒の合成日本語音声でHaasが0.78秒、Cohereが2.94秒（認識・保存、モデル準備除外）。これは短い1音源の確認で、他モデルや長時間音声の順位ではありません。Granite TurboCTCは470Mの非自己回帰CTCで並列処理の有力候補のため、TPU版の既定値に採用しました。言語は自動認識します。v5e-1実機で全7モデルが動作しましたが、T4/TPU間の同条件実測比較は未実施で、最速・最高精度を保証しません。Whisper Turboも選択可能です。

**初期設定:** GPU/CPU版を含むGPU向け12本は `accelerator: GPU` / `gpuType: T4`。TPU専用版は `accelerator: TPU` で、v5e-1を推奨するものの機種固定は確認されていません。有料枠ではH100・G4・A100・L4やv6e-1を手動選択できます（利用可否はプラン・空き状況による。全機種・全モデルの実機検証は未実施）。

出典：[NVIDIA T4公式仕様](https://www.nvidia.com/ja-jp/data-center/tesla-t4/) · [Google TPU公式仕様](https://docs.cloud.google.com/compute/docs/tpus/tpu-machines) · [Colab公式FAQ](https://research.google.com/colaboratory/faq.html?hl=ja) · [Haas ONNXモデルカード](https://huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX) · [Granite公式モデルカード](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)

[ランタイムとモデルの選択ガイド（ダウンロード可能）](docs/runtime-guide.md)

## TPU専用版

<img src="docs/assets/tpu-hero.svg" alt="KoeFlux ASR TPU Edition" width="100%">

TPU Edition はTPU専用ノートブックです。既存のGPU/CPU統合版を変更せず、別の入口を追加しました。

|  | GPU / CPU Edition | TPU Edition |
| :--- | :--- | :--- |
| Colab | [開く](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/Whisper_Cohere_Unified.ipynb) | [開く](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/KoeFlux_ASR_TPU.ipynb) |
| 選択肢 | 20プリセット | 7プリセット |
| 標準 | Haas-ja v1.5 ONNX FP16 | Granite TurboCTC TPU |
| ランタイム | CUDA GPU / 一部CPU | TPU v5e-1 / v6e-1（可視1デバイス） |
| 検証状況 | 下記GPU/CPU実測記録 | 独立QA＋v5e-1実機で7/7成功、合成36出力・実講義40出力検証済み |

### TPU版のモデル

| プリセット | モデルライセンス |
| :--- | :--- |
| whisper-large-v3-turbo-tpu | [MIT](https://huggingface.co/openai/whisper-large-v3-turbo) |
| whisper-large-v3-tpu | [Apache-2.0](https://huggingface.co/openai/whisper-large-v3) |
| **granite-turboctc-tpu（標準）** | [Apache-2.0](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) |
| kitsune-p0.3b-tpu | [CC BY-NC 4.0](https://huggingface.co/Multy123/kitsune-transcribe-p0.3b-ja) |
| kitsune-p0.1b-tpu | [CC BY-NC 4.0](https://huggingface.co/Multy123/kitsune-transcribe-p0.1b-ja) |
| kitsune-p0.05b-tpu | [CC BY-NC 4.0](https://huggingface.co/Multy123/kitsune-transcribe-p0.05b-ja) |
| cohere2-tpu | [Apache-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) |

Kitsuneは非商用利用に限られます。Haas ONNX、GGUF/speech.cpp、CUDA専用高速推論などはTPU版には含めません。JAXも併用しません。

### v5e-1 TPU 実機ベンチマーク（2026-12-30）

| 全プリセット | Granite 長めの音声 | 出力検証 |
| :---: | :---: | :---: |
| **7 / 7 成功** | **304.704 秒 → 21.48 秒** | **36 / 36 非空ファイル** |

同一の13.248秒・日本語合成音声（4文）を、リリースr3そのもののTPU版で測定しました。

| モデル | 準備（秒） | 認識・保存（秒） | 正規化CER | 結果 |
| :--- | ---: | ---: | ---: | :--- |
| Granite TurboCTC（既定） | 19.76 | 3.94 | 0.00% | ✅ 4形式出力 |
| Kitsune P-0.3B | 10.70 | 6.23 | 1.69% | ✅ 4形式出力 |
| Kitsune P-0.1B | 6.64 | 0.50 | 1.69% | ✅ 4形式出力 |
| Kitsune P-0.05B | 5.24 | 0.27 | 8.47% | ✅ 4形式出力 |
| Whisper large-v3-turbo | 22.07 | 8.86 | 0.00% | ✅ 4形式出力 |
| Whisper large-v3 | 39.36 | 3.21 | 0.00% | ✅ 4形式出力 |
| Cohere Transcribe 2 | 56.42 | 11.02 | 0.00% | ✅ 4形式出力 |

Graniteは66.240秒（3クリップ）を9.66秒、304.704秒（12クリップ、92文）を21.48秒で認識・保存。後者は準備を含む計測25.52秒、認識・保存の実時間比は約14.2倍です。既存出力を上書きしない再実行も4ファイルのSHA-256一致で確認しました。

> [!IMPORTANT]
> 実測は合成音声の限定的なスモーク試験です。CERは句読点・空白・数字表記を正規化した文字誤り率で、精度の一般評価ではありません。モデル準備・初回コンパイル・キャッシュ状態の違いがあり、表は定常速度の順位ではありません。この合成音声の結果は初期スモーク試験として残しています。長時間講義・Drive入力・追加Gemini処理は後述の実講義検証を参照してください。TPU URL入力とv6e-1は未検証です。

[全測定条件・結果・SHA-256・制約を確認する](docs/modern-qa.md#post-release-tpu-v5e-1-hardware-qa-2026-12-30) · [検証対象のr3リリース](https://github.com/Taichi2005/koeflux-asr/releases/tag/modern-gpu-2026.12.30-r3)

### 長時間講義の実測

**2026-12-30 · リリース r3 / Google Colab v5e-1 実機 / BF16**

| 総音声時間 | Granite 一括処理 | 実時間比 | ASR出力 |
| :---: | :---: | :---: | :---: |
| **11時間13分39秒** | **6分07秒** | **約110倍速** | **40 / 40 非空** |

実際の日本語講義8本（約62〜109分）をGoogle Driveから読み込み、既定のGranite TurboCTCで処理しました。追加2モデルでも同じ講義1本を最後まで処理。認識は `tpu:0` / BF16、CPUへの認識フォールバックなし。音声抽出・ファイル入出力等の前後処理にはCPUも使用します。

#### 長時間バッチ処理

| 検証 | ファイル数 | 音声合計 | 計測時間 | 実時間比 |
| :--- | ---: | ---: | ---: | ---: |
| 初回バッチ | 3 | 4時間14分15.576秒 | 242.74秒 | 62.85× |
| 追加バッチ | 5 | 6時間59分22.992秒 | 124.60秒 | 201.95× |
| **合計** | **8** | **11時間13分38.568秒** | **367.34秒** | **110.03×** |

追加バッチでは既存3件を上書きせずスキップし、新規5件すべて成功。8件×4形式の32ファイルと追加2モデル×4形式（合計40ファイル）を確認。TXT/SRTの正規化本文一致、字幕時刻の単調性、処理メタデータ、既存出力のSHA-256不変を確認しました。

> [!NOTE]
> 計測時間は2回のバッチ実測の合算です。モデル準備・TPUコンパイル・キャッシュ状態・Drive I/Oの影響を受けます。平均値を90分に単純換算すると約49秒ですが、初回実行や別音源での実績・所要時間を保証するものではありません。Gemini後処理の時間は含みません。

#### 同一の約62分の講義で3モデルを比較

| モデル | 実測時間 | 計測範囲 | 実時間比 | 用途の目安 |
| :--- | ---: | :--- | ---: | :--- |
| **Granite TurboCTC** | **17.75秒** | 準備済み・認識＋保存 | 209.2× | 既定・高速な一括処理 |
| Kitsune P-0.1B | 1分50.02秒 | 単体処理・準備込み | 33.76× | 小型・速度優先候補 |
| Cohere Transcribe 2 | 12分03.66秒 | 単体処理・準備込み | 5.13× | 文脈・固有語の精度優先候補 |

比較対象の音声長は約3,714秒。全3モデルで4形式の保存に成功。Graniteの準備時間はこの行に含まれないため、厳密な同条件エンドツーエンドの速度順位ではありません。

#### 全7モデル・24区間の実講義比較

8本から各3箇所（10%・50%・90%付近）、計24区間・643.95秒を抽出。Graniteの全長出力を基準候補とし、追加6モデルで144/144推論成功、計168モデル・区間の出力を比較しました。

| モデル | 準備（秒） | 24区間の推論（秒） | Cohereとの文字列差* | 観察 |
| :--- | ---: | ---: | ---: | :--- |
| Granite TurboCTC | — | — | 25.31% | 全長出力を利用、速度・精度のバランス |
| Cohere Transcribe 2 | 11.92 | 149.36 | 基準 | 文脈・専門用語が自然な例が多い |
| Whisper large-v3-turbo | 4.81 | 61.57 | 51.02% | 一部で長い語句反復を観察 |
| Whisper large-v3 | 9.46 | 148.61 | 28.47% | 文脈の誤認識例あり |
| Kitsune P-0.3B | 2.78 | 63.77 | 29.95% | 小型・一部省略あり |
| Kitsune P-0.1B | 0.81 | 6.24 | 34.71% | 高速、発話の省略例あり |
| Kitsune P-0.05B | 0.67 | 3.50 | 44.30% | 最小構成、発話の省略例あり |

\* **CER（正解文字誤り率）ではありません。** Cohereの正規化出力2,691文字を比較基準とした編集距離の割合で、Cohere自体にも誤認識があります。Graniteの区間推論は別途計時していません。各モデルの準備・コンパイル状態が異なります。人手で正解を書き起こした評価データは使用していないため、正確な認識率や最高精度の断定はできません。講義の文脈や用語の定性的な比較から、速度重視ならGranite、精度優先ならCohereを推奨します。

#### Gemini 無料枠での後処理実測

保存済み文字起こしに対してr3のGemini後処理関数を直接実行。認識処理とは計測を分離しています。同じ講義の要約で3モデルを比較し、別の講義・カスタム指示・字幕翻訳も試験しました。

| モデル | 同じ講義の要約 | その他の成功 | 結果 |
| :--- | ---: | :--- | :--- |
| **Gemini Helium（既定）** | **60.25秒** | 別3講義の要約・詳細ノート・字幕翻訳 | 6件成功 / 1件 HTTP 503 |
| Gemini Hydrogen | 39.02秒 | — | 1件成功 / 1件 HTTP 503 |
| Gemini 3.5 Flash-Lite | 4.96秒 | — | 1件成功 / 1件 HTTP 503 |
| Gemini 3.8 Flash | — | — | 1件 HTTP 503 |

<details>
<summary>Gemini 成功8件の内訳・計測値</summary>

| 処理 | 時間（秒） | 入力トークン | 出力トークン |
| :--- | ---: | ---: | ---: |
| Helium・講義A 要約 | 60.25 | 8,848 | 1,416 |
| Hydrogen・講義A 要約 | 39.02 | 8,848 | 1,296 |
| Flash-Lite・講義A 要約 | 4.96 | 9,486 | 937 |
| Helium・講義A 詳細ノート | 79.27 | 8,891 | 6,215 |
| Helium・英語字幕翻訳（6区間） | 45.61 | 688 | 674 |
| Helium・講義B 要約 | 61.57 | 11,058 | 1,684 |
| Helium・講義C 要約 | 154.26 | 11,919 | 1,727 |
| Helium・講義D 要約 | 16.73 | 5,715 | 1,014 |

</details>

**実講義4本の全長要約を保存。** 計8成果物は非空で、6区間の英語字幕は連番・時刻一致を確認しました。4本はAPIのHTTP 503発生後に追加要約を中止したため未生成です。503はサービス側の利用不可を示すもので、TPU故障や無料枠超過を断定するものではありません。認識済みの40出力は全件保持。すべて無料枠のプロジェクトでの試験であり、可用性や将来の無料提供を保証するものではありません。

| おすすめ設定 | プリセット | Gemini |
| :--- | :--- | :--- |
| **普段の講義・大量処理** | `granite-turboctc-tpu`（既定） | Helium（必要時のみON） |
| **専門用語・精度を優先** | `cohere2-tpu` | Helium（必要時のみON） |
| **短い要約を高速に生成** | Granite / Cohere | Flash-Lite（混雑時を除く） |

検証対象：[r3固定リリース](https://github.com/Taichi2005/koeflux-asr/releases/tag/modern-gpu-2026.12.30-r3)・コミット `bbd8ced77aacde90e82888eb7615fb75e9992159`、TPU Notebook SHA-256 `d7a3c45b3c5fe8a99cadedce896063b126a6aa7a814f845c1b3dcd01b5ba8902`。実際の講義音声・文字起こし本文・APIキーは公開しません。モデルの正解基準に基づく精度評価、TPUのURL入力、v6e-1、同一条件のT4対TPU速度比較は未検証です。

### TPU版の使い方

1. [TPU版を開く](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/KoeFlux_ASR_TPU.ipynb)。
2. ランタイムの設定でTPU v5e-1またはv6e-1を選び、接続します。
3. 環境確認セルで実際のTPUテンソル演算が成功することを確認。失敗した場合は停止し、CPU/GPUへの自動切り替えはしません。
4. Driveをマウントし、入力、モデル、出力を選択して実行。

既存の `MyDrive/Colab/Whisper_Transcripts/` 階層と4入力モードを維持。TXT、時刻付きTXT、SRT、JSON（処理メタデータ）、全形式出力の5選択と任意のGeminiを利用できます。TPU版のタイムスタンプは認識クリップの実際の境界に基づくため、単語単位ではありません。faster-whisperのVAD・ビーム探索へのフォールバックは行いません。Gemini選択フォームもGPU版と同じ7モデル＋任意ID（既定Helium・初期OFF）です。v5e-1で全7プリセットの認識とローカル4形式保存、実講義のDrive単体・一括処理を確認済みです。保存済み認識結果へのGemini後処理関数も実APIで確認しました（本番フォームからの統合工程ではなく直接実行）。URL入力、v6e-1は未検証です。

<details>
<summary>TPU環境・ハードウェア・検証条件</summary>

- [Colab 2026-12-07ランタイム](https://research.google.com/colaboratory/runtime-version-faq.html)を前提：torch 2.14.1 / torch-tpu 0.2.0 / libtpu 0.0.50 / NumPy 2.4.6、Transformers 5.27.1。推論はBF16。
- v5eはBF16理論197 TFLOPs・HBM16 GiB/チップ、v6eは918 TFLOPs・32 GiB/チップ（[Google公式仕様](https://docs.cloud.google.com/compute/docs/tpus/tpu-machines)）。理論値は音声認識の実測速度やColabの割当を保証しません。
- TPUの初回コンパイル・モデル取得と認識時間は別です。モデルや入力形状で変わります。
- 独立QA：互換性6/6、7モデル・ハードウェアのモック試験、実FFmpegで65.25秒の音声と分割22ケースを検証。ソース処理前にもTPUを再確認します。追加のv5e-1実機試験は上記の表を参照してください。下記のT4・CPUテストはGPU/CPU版の記録であり、TPUの速度や精度を示しません。
- [Colab公式FAQ](https://research.google.com/colaboratory/faq.html?hl=ja) / [Google CloudネイティブTorchTPU](https://docs.cloud.google.com/tpu/docs/pytorch-on-tpu?hl=ja)

</details>

## クイックスタート

<img src="docs/assets/workflow.svg" alt="Google Drive または URL から入力し、Colab でモデルを選択して文字起こしを実行し、TXT・字幕・JSON を保存" width="100%">

1. 上の **Open in Colab** から最新版を開きます。
2. Colab の「ランタイム」→「ランタイムのタイプを変更」から T4 GPU を選択します（TPU版は上の専用手順を参照）。
3. ソース準備セル①を実行します。
4. 設定フォーム②で入力・モデル・出力形式を選び、フォームを実行します。
5. 実行セル③を実行します。必要な場合だけDriveに接続し、文字起こしと保存を確認します。

> [!TIP]
> 日本語の認識精度を重視するなら、最初は標準モデルのままで十分です。多言語や細かなタイムスタンプが必要なら Cohere Transcribe 2 を選択してください。

### Google Drive の配置

KoeFluxへの名称変更ではノートブックの見出し・冒頭バッジ・ドキュメントを整備しました。Modern GPU版は内部コードを刷新し、20選択肢・既定パス・従来のノートブックURL・既存リリースを保持しています。すでにフォルダがある場合、そのまま利用できます。

```text
MyDrive/
└── Colab/
    └── Whisper_Transcripts/
        ├── input_audio/         ← 音声・動画をここに入れる
        ├── output_transcripts/  ← 文字起こしの出力
        └── gemini_outputs/      ← 任意の AI 後処理
```

元の音声・動画を編集することはありません。既存出力は標準設定では上書きせず、複数ファイルの処理時も個別のエラーを確認できます。

## モデル選択

### 従来7種類の比較（参考）

<img src="docs/assets/model-comparison.svg" alt="Haas-ja 開発元報告の asr-ja-bench v2 CER: 原版5.11%、ONNX FP16 5.12%、ONNX INT8 5.13%、Cohere Transcribe 2 5.84%、Whisper large-v3 7.12%、Kotoba-v2 7.93%、Cohere Transcribe 2.0 nano 8.12%、Whisper large-v3-turbo 8.79%。CERは低いほど良い" width="100%">

| モデル | おすすめ用途 | 実行条件 |
| :--- | :--- | :--- |
| **Haas-ja v1.5 FP16**　初期選択 | 日本語、認識精度重視 | CUDA GPU |
| Haas-ja v1.5 INT8 | 日本語、より小型の公式重み | CPU 利用の明示的許可 |
| Cohere Transcribe 2（2B） | 多言語・細かなタイムスタンプ | 対応する推論設定 |
| Cohere Transcribe 2 Nano | Cohere の軽量モデル | 対応する推論設定 |
| Whisper large-v3-turbo | Whisper 系の高速モデル | 対応する推論設定 |
| Whisper large-v3 | Whisper 系の高精度モデル | 対応する推論設定 |
| Kotoba-Whisper v2.0 | 日本語向け Whisper 系 | 対応する推論設定 |

<details>
<summary>精度の根拠と比較条件を確認する</summary>

| モデル | asr-ja-bench v2 CER |
| :--- | ---: |
| Haas-ja v1.5 原版 | 5.11% |
| **Haas-ja v1.5 ONNX FP16** | **5.12%** |
| Haas-ja v1.5 ONNX INT8 | 5.13% |
| Cohere Transcribe 2 | 5.84% |
| Whisper large-v3 | 7.12% |
| Kotoba-v2（ベンチマーク表記） | 7.93% |
| Cohere Transcribe 2.0 nano | 8.12% |
| Whisper large-v3-turbo | 8.79% |

出典：[公式 ONNX モデルカード](https://huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX) / [Haas-ja 原版](https://huggingface.co/third-intelligence/Haas-ja-v1.5) / [公式 CER 比較グラフ](https://huggingface.co/third-intelligence/Haas-ja-v1.5/resolve/main/assets/cer_bars.png)。CER は文字誤り率で、低いほど良い指標です。開発元の同一ベンチマークにおける報告値であり、本ノートブックの実測値ではありません。異なるベンチマークの数値は混在させていません。この比較は開発元が掲載したモデルの範囲に限られ、世界中のすべてのモデルの順位を示すものではありません。すべての音声での優位性を保証しません。

</details>

> [!IMPORTANT]
> Haas は日本語専用です。FP16（`haas-ja-v1.5`）は CUDA GPU 専用で、CPU へ自動切り替えしません。INT8（`haas-ja-v1.5-int8`）は CPU 専用で、CPU 利用を明示的に許可してください。Haas は最大30秒の認識区間の実際の境界から時間情報を生成するため、単語単位の精密なアラインメントではありません。

### 新しい高速・軽量プリセット（13種類）

従来の7種類に加え、合計20種類のモデル・実行方式から選べるようになりました。標準の Haas FP16 は維持。追加モデルは静的・モック検証済みで、Kanaria Q4_K、KLab Q4_K、Haas Q6_KのLinux CPU直接推論と、Granite TurboCTCのCPU直接推論も確認しました。旧版での追加プリセット全体のColab実機推論は未確認です。一部は現行・前版で追加検証済みです（[QA記録](docs/modern-qa.md)）。

<details open>
<summary>モデル・実行方式・使用条件</summary>

| プリセット | 特徴・実行方式 | モデルライセンス |
| :--- | :--- | :--- |
| `haas-ja-v1.5-q6k` | Haas GGUF Q6_K、約536 MB | [Apache-2.0](https://huggingface.co/sakasegawa/Haas-ja-v1.5-GGUF) |
| `klab-asr-v1.0-f16` | 日本語、GGUF F16、句読点なし | [CC BY-NC 4.0・非商用研究のみ](https://huggingface.co/TUT-SLP-lab/KLab-ASR-v1.0) |
| `klab-asr-v1.0-q4k` | KLab 量子化版、speech.cpp | [CC BY-NC 4.0・非商用研究のみ](https://huggingface.co/sakasegawa/KLab-ASR-v1.0-GGUF) |
| `kanaria-v1.0-q4k` | 日本語262M、量子化GGUF | [Apache-2.0 / 上流MIT部分](https://huggingface.co/sakasegawa/kanaria-GGUF) |
| `kanaria-v1.0-q8` | Kanaria GGUF Q8_0 | [Apache-2.0 / 上流MIT部分](https://huggingface.co/Parakeet-Inc/kanaria) |
| `kitsune-p0.3b` | 309M CTC、日本語 | [CC BY-NC 4.0](https://huggingface.co/Multy123/kitsune-transcribe-p0.3b-ja) |
| `kitsune-p0.1b` | 98M CTC、さらに軽量 | [CC BY-NC 4.0](https://huggingface.co/Multy123/kitsune-transcribe-p0.1b-ja) |
| `kitsune-p0.05b` | 52M CTC、軽さ優先 | [CC BY-NC 4.0](https://huggingface.co/Multy123/kitsune-transcribe-p0.05b-ja) |
| `kitsune-t0.6b` | 617M encoder-decoder | [CC BY-NC 4.0](https://huggingface.co/Multy123/kitsune-transcribe-t0.6b-ja) |
| `granite-turboctc` | 470M CTC、日本語を含む7言語 | [Apache-2.0](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc) |
| `parakeet-ja` | NVIDIA 日本語 TDT-CTC、NeMoワーカー | [CC BY 4.0](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja) |
| `parakeet-ja-dialogue` | DeNA 日本語対話向け、NeMoワーカー | [CC BY 4.0](https://huggingface.co/dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue) |
| `haas-ja-v1.5-fast-experimental` | Haas Native Fast 実験的・T4非対応 | [Apache-2.0](https://huggingface.co/third-intelligence/Haas-ja-v1.5) |

</details>

> [!IMPORTANT]
> 追加モデルは録音済み音声用です。タイムスタンプは認識区間単位であり、単語単位ではありません。細かな時刻情報にはCohere 2を使用してください。KLabは非商用研究用途に限られ、Kitsuneは非商用利用に限られます。各モデルの利用条件を守ってください。

- **GGUF / speech.cpp:** Vulkanデバイスを確認するか、CPUを明示的に許可・選択。CPUへの自動切替なし。
- **Kitsune:** T4ではFP32、対応GPUではネイティブBF16。小型モデルは認識精度とのトレードオフがあります。
- **Granite / Parakeet:** 録音済み入力用。Parakeetは別のNeMoワーカーを使用。
- **Haas Native Fast（実験的）:** 明示opt-in、SM80以上、ネイティブBF16、Linux、Python3.13、uv、NVIDIAドライバー580以上が必要。T4では拒否され、自動ONNX切替は行いません。
- **未実装:** Nemotron 3.5 ASR Streaming のParakeet Inc.日本語版とDeNA日本語対話版は含めていません。DeNAの`parakeet-ja-dialogue`は別モデルで、ライブマイク機能ではありません。

<details>
<summary>開発元報告の速度・精度（参考値、Colab実測と別）</summary>

- [Haas Native Fast](https://huggingface.co/third-intelligence/Haas-ja-v1.5): H200、batch 512で23,217 RTFx。GPU世代・ウォームアップに依存。
- [Haas GGUF Q6_K](https://huggingface.co/sakasegawa/Haas-ja-v1.5-GGUF): L40S/Vulkan、asr-ja-bench v1.1でstrict CER 5.18%。上図v2.0と別条件。
- [KLab ASR](https://huggingface.co/TUT-SLP-lab/KLab-ASR-v1.0): RTX6000 Ada BF16ネイティブ推論5,376 RTFx、v1.1 strict CER 6.07%。GGUF実測ではない。
- [Kanaria](https://huggingface.co/Parakeet-Inc/kanaria): 開発元CPU測定はi9-12900KのP-core4個、sherpa-onnx 2.0.3。
- [Kitsune開発元比較](https://huggingface.co/Multy123/kitsune-transcribe-ja): RTX5090 BF16、最大400秒のバッチ、研究途中チェックポイントの速度測定。M4 CERは4データセット平均で別指標。

| Kitsune | M4 CER | RTFx（RTX5090・バッチ） |
| :--- | ---: | ---: |
| T-0.6B | 9.42% | 763 |
| P-0.3B | 9.73% | 5,848 |
| P-0.1B | 11.45% | 9,544 |
| P-0.05B | 16.35% | 11,800 |

RTFxは音声長を推論時間で割った倍率で、個別ファイルの待ち時間とは異なります。条件が異なる報告値は直接ランキングしません。

</details>

## 機能一覧

### 入力方法

| モード | 使いどころ |
| :--- | :--- |
| Drive 一括 | フォルダ内の音声・動画をまとめて書き起こす |
| Drive 単体 | 指定ファイルだけを処理 |
| 単一 URL | 取得が許可された音声・動画の URL を処理 |
| プレイリスト | 取得が許可された複数の動画を順次処理 |

### 出力形式

| 形式 | 用途 |
| :--- | :--- |
| **TXT** | 読みやすい本文・検索・メモ |
| 時刻付き TXT | 会話・講義・音声の箇所を探す |
| SRT | 動画編集や字幕表示 |
| JSON | 処理メタデータ（文字起こし本文なし）・外部ツールとの連携 |

### 設定と後処理

- 言語：日本語が標準。Haas 以外はモデルが対応する言語・自動検出を選択。
- 長時間音声：区間に分け、元の音声の時間軸を維持。Haas は最大30秒の区間で処理。
- 精度・量子化設定：Haas FP16 は auto / float16、INT8 は auto / int8 を利用。他モデルは対応設定を変更可能。
- VAD・無音区間・ビーム探索など：対応するモデルのみで使用可能。
- Gemini：要約・字幕翻訳・カスタム処理。初期値は無効で、有効にした場合だけ文字起こし本文をGoogle Gemini APIへ送信します。任意IDを入力した場合は選択欄より優先し、別モデルへの自動フォールバックは行いません。

| Gemini選択肢 | API ID | 位置づけ・無料枠 |
| :--- | :--- | :--- |
| **Helium（既定）** | `gemini-helium` | 新しい汎用モデル・無料枠あり* |
| Neon | `gemini-4-neon` | 高度な分析・有料のみ |
| Carbon | `gemini-4-carbon` | 複雑な推論・有料のみ |
| Hydrogen | `gemini-4-hydrogen` | 汎用・無料枠あり* |
| 3.8 Flash | `gemini-3.8-flash` | 安定Flash・無料枠あり* |
| 3.5 Flash-Lite | `gemini-3.5-flash-lite` | 大量処理向け・無料枠あり* |
| Flash最新別名 | `gemini-flash-latest` | 自動更新別名・利用枠は実モデル等に依存 |

* 無料枠・利用可否・料金はAPIキーのプロジェクトの条件に従います。無料利用は保証しません。固定IDを推奨。公式[モデル一覧](https://aistudio.google.com/docs/models)・[料金](https://aistudio.google.com/docs/pricing)（2026-12-30確認）。

## 検証結果

過去の名称変更版はドキュメント・見出し・バッジの更新でした。以下の実行結果は[高速モデル拡張版のリリース](https://github.com/Taichi2005/koeflux-asr/releases/tag/unified-speed-2026.12.29)の検証記録です（前版配布Notebook SHA-256: `661de7ad2fba21505901237f4aaec5a2490fba44a419e3135c9dfe29c83592a8`）。Modern GPU版の実測は上記のQA記録を、現行r3の長時間講義とGemini実API検証は[長時間講義の実測](#長時間講義の実測)を参照してください。


### 今回の拡張版の直接ワーカー実測

固定した speech.cpp v0.20.3 と Kanaria Q4_K のモデル・バイナリSHAを照合し、Linux CPUで[公開日本語音声サンプル](https://huggingface.co/datasets/japanese-asr/ja_asr.common_voice_8_0/resolve/main/sample.flac) 6.984秒を使って直接推論を確認しました。worker protocol 4のCPU準備成功、モデルロード6.866秒、CPU 2スレッドで認識4.429秒、日本語出力、正常終了（exit 0）。KLab Q4_K も同じ6.984秒音声で、モデル346,903,552バイト・SHAを確認し、worker protocol 4のCPU動作成功、モデルロード12.004秒、CPU 2スレッドで認識7.396秒、日本語出力（仕様どおり句読点なし）、正常終了（exit 0）を確認しました。Haas Q6_Kも同一音声でモデル536,358,176バイト・SHAを照合し、固定ワーカーのprotocol 4 CPU準備成功、起動7.375秒、CPU 2スレッドでverbatim認識4.699秒、intended再認識2.738秒（同一の日本語出力）、正常終了（exit 0）を確認しました。これらはワーカー単体のスモークテストであり、Colabでの統合Notebook全セル実行、認識精度の評価、または一般的な速度ベンチマークではありません。

**Granite TurboCTCのCPU直接推論:** 公式モデルリビジョン b8e0718e5b6d70b2e079add8a07c7689c95b89f1、safetensors 946,311,576バイト、Transformers 5.27.1 / Torch 2.9.1+CPU、FP32・2スレッド。公開Julius日本語音声2.0625秒に対して、準備12.59秒、直接推論2.9244秒（初回）/ 2.1089秒（再実行）、両回の期待内容との意味上の一致、正常終了（exit 0）を確認しました。独立したCPUスモークテストであり、Colab統合NotebookやGPU動作の検証ではありません。


旧版での追加13プリセットは静的検証・モック検証済みです。一部の追加プリセットは現行・前版でColab実機確認済み（[QA記録](docs/modern-qa.md)）。以下は**前版（Haas対応版）**の独立QA・Colab実機GPU検証記録です。

| 前版 Haas ノートブック / Tesla T4 | 結果 |
| :--- | ---: |
| テスト音声（合成日本語） | 16.15 秒 |
| モデル準備（キャッシュ済み） | 11.91 秒 |
| 認識・保存 | 0.78 秒 |
| ファイル処理 | 成功1 / 失敗0 |
| Drive 保存と再読み込み | TXT・時刻付き TXT・SRT・JSON |
| 独立 QA | 既存機能 11/11、Haas 固有4件、実ファイル回帰 合格 |

2026-12-29、前版の GitHub 上の [検証対象コミット](https://github.com/Taichi2005/koeflux-asr/commit/2f4fe78d0be995da54999827ff148edabdf92250) のノートブックを SHA-256 照合し、Colab Tesla T4 で全コードセルを実行しました。標準 Haas FP16 のまま単体入力と全形式出力のみ変更しています。エンコーダーは CUDA、公式ネイティブデコーダーは CPU で処理されました。

<details>
<summary>詳細な実測結果と再現性情報</summary>

- 前版 Notebook SHA-256: `1edc1d7d72435d376c52ebd10c2874b8b31ecf33f269a96309fd63eec1ff52d3`
- Drive から再読み込み：TXT 217 B、時刻付き TXT 247 B、SRT 249 B（実音声区間 0–16.154 秒の1クリップ）、JSON 844 B。期待内容と意味上の一致を確認。
- 先行する公式モデル単体検証：CUDA 13・ONNX Runtime GPU 1.32、キャッシュ済み準備3.12秒、直接推論0.527秒。初回に Hugging Face シンボリックリンクのパス解決で失敗しましたが、ファイル実体化処理の修正後に成功しました。直接推論でファイル保存は行っていません。
- 前版の Cohere 統合版：同日 T4 で合成日本語音声16.2秒、キャッシュ済み準備17.47秒、認識・保存2.94秒、4形式の Drive 保存を確認。独立 QA 11/11、入力収集回帰6/6 合格。
- Cohere 独立版の先行試験：同じ長さの合成音声を4.66秒、初回モデル準備53.19秒（別計測）で処理し、TXT/SRT の Drive 保存を確認。

[前版 Haas のリリース詳細](https://github.com/Taichi2005/koeflux-asr/releases/tag/unified-haas-2026.12.29) · [さらに前の統合版検証記録](https://github.com/Taichi2005/koeflux-asr/releases/tag/unified-2026.12.29)

</details>

> [!NOTE]
> 前版の短い合成音声1件の実測です。一般的な認識速度・すべてのモデルの速度比較・実際の利用環境での処理時間を保証するものではありません。URL、Gemini、他モデルの最新 Colab 実機検証はこの計測には含まれていません。

## 知っておきたいこと

- **GPU・容量**：初回はモデル取得が必要です。Colab の GPU 割当、利用時間、ネットワーク速度は保証されません。
- **URL**：権利者の許可があり、利用規約上取得可能なコンテンツだけを対象にしてください。サービスの仕様やアクセス制限により取得できない場合があります。認証・アクセス制限の回避機能ではありません。
- **Gemini**：利用する場合のみ Colab シークレットに `GEMINI_API_KEY` を登録してください。無料枠の送信内容はGoogleのサービス改善に使われる場合があります。機密情報を送信する前に[利用規約](https://aistudio.google.com/docs/terms)・料金条件を確認してください。正常終了しない応答や時刻・連番が変化した字幕は保存せず、認識結果を保持する設計です。
- **Haas の実行環境**：FP16 は CUDA 12 用 ORT GPU 1.26.0 または CUDA 13 用 GPU 1.32.0、INT8 は ORT CPU 1.26.0。公式 NumPy CPU デコーダーを使用します。

## 過去のノートブック

従来版・独立版も削除していません。必要なら、今までの使い方に戻せます。

<details>
<summary>全13本のノートブック一覧を表示</summary>


| Notebook | 用途 |
| :--- | :--- |
| [Haas × Cohere × Whisper Unified（最新版）](notebooks/Whisper_Cohere_Unified.ipynb) | 4つの入力モード、モデル選択、TXT/SRT、Gemini |
| [KoeFlux ASR TPU Edition（TPU専用版）](notebooks/KoeFlux_ASR_TPU.ipynb) | TPU専用・7選択肢・Drive/URL |
| [Cohere Transcribe 2 Japanese（独立版）](notebooks/Cohere_Transcribe_2_Japanese.ipynb) | 日本語認識精度優先、Drive一括処理 |
| [【完成版】高性能文字起こし実行スクリプト_(モデル・量子化_選択肢追加版)](notebooks/%E3%80%90%E5%AE%8C%E6%88%90%E7%89%88%E3%80%91%E9%AB%98%E6%80%A7%E8%83%BD%E6%96%87%E5%AD%97%E8%B5%B7%E3%81%93%E3%81%97%E5%AE%9F%E8%A1%8C%E3%82%B9%E3%82%AF%E3%83%AA%E3%83%97%E3%83%88_%28%E3%83%A2%E3%83%87%E3%83%AB%E3%83%BB%E9%87%8F%E5%AD%90%E5%8C%96_%E9%81%B8%E6%8A%9E%E8%82%A2%E8%BF%BD%E5%8A%A0%E7%89%88%29.ipynb) | Whisper系モデル・量子化選択、Drive一括処理 |
| [【完成版】動画URLから高精度文字起こし＆Gemini処理実行（プレイリスト対応版）](notebooks/%E3%80%90%E5%AE%8C%E6%88%90%E7%89%88%E3%80%91%E5%8B%95%E7%94%BBURL%E3%81%8B%E3%82%89%E9%AB%98%E7%B2%BE%E5%BA%A6%E6%96%87%E5%AD%97%E8%B5%B7%E3%81%93%E3%81%97%EF%BC%86Gemini%E5%87%A6%E7%90%86%E5%AE%9F%E8%A1%8C%EF%BC%88%E3%83%97%E3%83%AC%E3%82%A4%E3%83%AA%E3%82%B9%E3%83%88%E5%AF%BE%E5%BF%9C%E7%89%88%EF%BC%89.ipynb) | YouTube動画・プレイリスト |
| [【安定版】動画URLから高精度文字起こし実行スクリプト](notebooks/%E3%80%90%E5%AE%89%E5%AE%9A%E7%89%88%E3%80%91%E5%8B%95%E7%94%BBURL%E3%81%8B%E3%82%89%E9%AB%98%E7%B2%BE%E5%BA%A6%E6%96%87%E5%AD%97%E8%B5%B7%E3%81%93%E3%81%97%E5%AE%9F%E8%A1%8C%E3%82%B9%E3%82%AF%E3%83%AA%E3%83%97%E3%83%88.ipynb) | シンプルなURL入力 |
| [高性能文字起こし実行スクリプト_(large_v3_turbo対応版)](notebooks/%E9%AB%98%E6%80%A7%E8%83%BD%E6%96%87%E5%AD%97%E8%B5%B7%E3%81%93%E3%81%97%E5%AE%9F%E8%A1%8C%E3%82%B9%E3%82%AF%E3%83%AA%E3%83%97%E3%83%88_%28large_v3_turbo%E5%AF%BE%E5%BF%9C%E7%89%88%29.ipynb) | large-v3-turbo特化 |
| [高性能文字起こし実行スクリプト_(動画ファイル自動対応版)](notebooks/%E9%AB%98%E6%80%A7%E8%83%BD%E6%96%87%E5%AD%97%E8%B5%B7%E3%81%93%E3%81%97%E5%AE%9F%E8%A1%8C%E3%82%B9%E3%82%AF%E3%83%AA%E3%83%97%E3%83%88_%28%E5%8B%95%E7%94%BB%E3%83%95%E3%82%A1%E3%82%A4%E3%83%AB%E8%87%AA%E5%8B%95%E5%AF%BE%E5%BF%9C%E7%89%88%29.ipynb) | 動画からの音声抽出 |
| [高性能・多機能_文字起こし実行スクリプト](notebooks/%E9%AB%98%E6%80%A7%E8%83%BD%E3%83%BB%E5%A4%9A%E6%A9%9F%E8%83%BD_%E6%96%87%E5%AD%97%E8%B5%B7%E3%81%93%E3%81%97%E5%AE%9F%E8%A1%8C%E3%82%B9%E3%82%AF%E3%83%AA%E3%83%97%E3%83%88.ipynb) | 多機能版 |
| [動画URLから高精度文字起こし実行スクリプト](notebooks/%E5%8B%95%E7%94%BBURL%E3%81%8B%E3%82%89%E9%AB%98%E7%B2%BE%E5%BA%A6%E6%96%87%E5%AD%97%E8%B5%B7%E3%81%93%E3%81%97%E5%AE%9F%E8%A1%8C%E3%82%B9%E3%82%AF%E3%83%AA%E3%83%97%E3%83%88.ipynb) | URL入力の初期版 |
| [文字起こしコード](notebooks/%E6%96%87%E5%AD%97%E8%B5%B7%E3%81%93%E3%81%97%E3%82%B3%E3%83%BC%E3%83%89.ipynb) | 基本版 |
| [【旧版】高性能文字起こし実行スクリプト_(モデル・量子化_選択肢追加版)](notebooks/%E3%80%90%E6%97%A7%E7%89%88%E3%80%91%E9%AB%98%E6%80%A7%E8%83%BD%E6%96%87%E5%AD%97%E8%B5%B7%E3%81%93%E3%81%97%E5%AE%9F%E8%A1%8C%E3%82%B9%E3%82%AF%E3%83%AA%E3%83%97%E3%83%88_%28%E3%83%A2%E3%83%87%E3%83%AB%E3%83%BB%E9%87%8F%E5%AD%90%E5%8C%96_%E9%81%B8%E6%8A%9E%E8%82%A2%E8%BF%BD%E5%8A%A0%E7%89%88%29.ipynb) | 旧版・ローカル一括 |
| [【旧版】動画URLから高精度文字起こし実行スクリプト](notebooks/%E3%80%90%E6%97%A7%E7%89%88%E3%80%91%E5%8B%95%E7%94%BBURL%E3%81%8B%E3%82%89%E9%AB%98%E7%B2%BE%E5%BA%A6%E6%96%87%E5%AD%97%E8%B5%B7%E3%81%93%E3%81%97%E5%AE%9F%E8%A1%8C%E3%82%B9%E3%82%AF%E3%83%AA%E3%83%97%E3%83%88.ipynb) | 旧版・URL入力 |


</details>

過去の使い方は [USAGE.md](USAGE.md) を参照してください。旧ノートブックは作成当時の依存関係を使用しており、現在の Colab 環境では調整が必要になる場合があります。

[旧統合版のリリース](https://github.com/Taichi2005/koeflux-asr/releases/tag/unified-2026.12.29) ｜ [Cohere 独立版](notebooks/Cohere_Transcribe_2_Japanese.ipynb)

## 技術・ライセンス

<details>
<summary>使用技術・固定リビジョン</summary>

- [Haas-ja v1.5 公式原版](https://huggingface.co/third-intelligence/Haas-ja-v1.5) / [公式 ONNX 重み（リビジョン固定）](https://huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX/tree/c456bae7792f550169e40c6141ce311f112795c7)
- Haas 上流推論コード：コミット `e8764a8b01a3db66b1260eb43b424c3a3536828a`
- [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) / [論文](https://arxiv.org/html/2612.19230v1) / [Transformers](https://huggingface.co/docs/transformers/model_doc/cohere_asr_v2)
- [OpenAI Whisper](https://github.com/openai/whisper) / [faster-whisper](https://github.com/guillaumekln/faster-whisper)
- [FFmpeg](https://ffmpeg.org/) / [yt-dlp](https://github.com/yt-dlp/yt-dlp) / [Google Gemini](https://ai.google.dev/)

</details>

ソースコードは [MIT License](LICENSE)。KLab / Kitsune は CC BY-NC 4.0（KLabは非商用研究用途のみ、Kitsuneは非商用利用のみ）、Kanaria は上流MITの帰属、Parakeet はCC BY 4.0の帰属条件に従ってください。モデル・外部ライブラリには各提供元のライセンスが適用されます。モデルの重み・API キー・利用者の音声はリリースに同梱しません。

[Issues](https://github.com/Taichi2005/koeflux-asr/issues) に不具合を報告する際は、再現手順、ノートブック名、ランタイム・GPU、エラーメッセージを記載してください。API キーや個人情報、機密の文字起こし結果は掲載しないでください。

---

<div align="center">

**書き起こしを、もっと身近に。**

[Open in Colab](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/Whisper_Cohere_Unified.ipynb) · [Releases](https://github.com/Taichi2005/koeflux-asr/releases) · [Taichi2005](https://github.com/Taichi2005)

</div>
