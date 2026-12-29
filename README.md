<div align="center">

# 🎙️ GoogleColab Whisper

**日本語を、もっと正確に。音声・動画から文字起こしへ。**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Taichi2005/GoogleColab_Whisper/blob/main/notebooks/Cohere_Transcribe_2_Japanese.ipynb)
[![Release](https://img.shields.io/github/v/release/Taichi2005/GoogleColab_Whisper?display_name=tag&include_prereleases)](https://github.com/Taichi2005/GoogleColab_Whisper/releases)
[![License](https://img.shields.io/github/license/Taichi2005/GoogleColab_Whisper)](LICENSE)

**Google Colab · Japanese-first ASR · Google Drive · TXT / SRT**

[最新版を開く](https://colab.research.google.com/github/Taichi2005/GoogleColab_Whisper/blob/main/notebooks/Cohere_Transcribe_2_Japanese.ipynb) · [リリース一覧](https://github.com/Taichi2005/GoogleColab_Whisper/releases) · [既存Notebook](notebooks/)

</div>

---

## 最新版｜Cohere Transcribe 2 Japanese

2026年12月、Whisperシリーズに加えて日本語の認識精度を優先した新世代の文字起こしノートブックを追加しました。Cohere Labs の **Cohere Transcribe 2（2B）** をColab内で実行し、デフォルトで日本語を明示指定します。文字起こし本体にCohereのAPIキーは不要です。

| 機能 | 概要 |
| :--- | :--- |
| 🇯🇵 日本語優先 | `CohereLabs/cohere-transcribe-2.0`、言語 `ja` |
| 📂 一括処理 | Google Drive上の音声・動画ファイル、FFmpegによる音声抽出 |
| ⏱️ タイムスタンプ | モデルのアラインメントを利用した字幕用SRT、日本語の時刻はトークン単位 |
| 📝 保存 | TXT・SRT出力、Google Driveに保存 |
| ✨ AI後処理 | オプションのGemini（要約・SRT翻訳・カスタム）、初期状態では無効 |
| 🛡️ 元ファイル保全 | 入力音声・動画を編集せず、ファイルごとに処理結果とエラーを確認 |

### 日本語認識精度を優先したモデル選定

| モデル（公開重み） | 日本語FLEURS CER ↓ |
| :--- | ---: |
| **Cohere Transcribe 2（2B）** | **2.28%** |
| Cohere Transcribe 2 Nano | 4.17% |
| Whisper large-v3-turbo | 4.27% |
| Whisper large-v3 | 4.61% |
| Qwen3-ASR 1.7B | 5.28% |

出典：[Cohere Transcribe 2 論文・Table 2](https://arxiv.org/html/2612.19230v1) / [公式モデルカード](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)。CERは文字誤り率で低いほど良好。この評価の比較対象の公開重みモデルでは最良の結果です。同評価の商用API Qwen3.1 ASR Flash は0.89%とさらに低いCERですが、今回の選定はColab上で無料の公開重みを用いて実行できるモデルが対象です。会議・方言・雑音環境など全用途での最高精度を保証するものではありません。Colabの性能・利用可否もGPU割り当てや音声により異なります。

> [!NOTE]
> 2026-12-29：Colab Tesla T4で日本語合成音声16.2秒を4.66秒で推論し、TXT・SRTのDrive保存を確認しました（初回モデル取得・読み込み53.19秒は別）。初回プレリリースとして、長時間実音声・Gemini実APIは未検証です。

## 使い方

1. [新NotebookをColabで開く](https://colab.research.google.com/github/Taichi2005/GoogleColab_Whisper/blob/main/notebooks/Cohere_Transcribe_2_Japanese.ipynb)。
2. ランタイムのタイプをGPUに設定し、最初の環境構築セルを実行します。Python 3.11以上が必要です。初回は約4.3GBのモデルを取得します。
3. Google Driveのマウントを許可し、設定欄の入力・出力フォルダ、出力形式を確認します。
4. 入力フォルダへ音声または動画を置き、文字起こしを実行。完了したファイルは出力フォルダに保存されます。

既定のDriveフォルダ：

```text
MyDrive/Colab/Whisper_Transcripts/
├── input_audio/          # 入力
├── output_transcripts/   # 文字起こし
└── gemini_outputs/       # 任意のAI後処理
```

> [!TIP]
> T4などのGPUを推奨します。Colabの無料GPUは確約されません。メモリ不足の場合はランタイムを再起動し、長時間音声の分割設定を見直してください。

> [!IMPORTANT]
> Gemini後処理を使う場合のみ、Colabのシークレットに `GEMINI_API_KEY` を設定し、そのNotebookからのアクセスを許可してください。文字起こし結果がGeminiへ送られます。機密音声では送信前に確認してください。APIキーをコード上に直書きしないでください。

## ノートブックを選ぶ

| Notebook | 用途 |
| :--- | :--- |
| [Cohere Transcribe 2 Japanese（NEW）](notebooks/Cohere_Transcribe_2_Japanese.ipynb) | 日本語認識精度優先、Drive一括処理 |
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

従来のWhisperノートブックはそのまま残っています。過去版の使い方は [USAGE.md](USAGE.md) を参照してください。既存ノートブックは各作成時点の依存関係に基づいており、現在のColab環境では再調整が必要な場合があります。

## 技術情報・ライセンス

再現性のため、Transformers `5.27.1` と Google Gen AI SDK `3.12.0` を固定し、モデルはリビジョン `e7a14c47621a0b2f905fe22e42f601ac0e218201` を指定します。Colabの既存PyTorch環境を利用します。

- 音声認識：[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) / [Transformers](https://huggingface.co/docs/transformers/model_doc/cohere_asr_v2)
- 旧版：[OpenAI Whisper](https://github.com/openai/whisper) / [faster-whisper](https://github.com/guillaumekln/faster-whisper)
- 音声・動画：[FFmpeg](https://ffmpeg.org/)、AI後処理：[Google Gemini](https://ai.google.dev/)
- ノートブックのソースコード：[MIT License](LICENSE)。Cohereのモデル重みはApache 2.0、ほかの関連モデルやライブラリにはそれぞれのライセンスが適用されます。モデル重みはリリースに同梱しません。

不具合・提案は [Issues](https://github.com/Taichi2005/GoogleColab_Whisper/issues) へ。エラー、Notebook名、Colabランタイム・GPUと再現手順を添えてください。APIキーや個人情報、機密文字起こしは掲載しないでください。

---

<div align="center">

Made by [Taichi2005](https://github.com/Taichi2005) · [GitHub Releases](https://github.com/Taichi2005/GoogleColab_Whisper/releases)

</div>
