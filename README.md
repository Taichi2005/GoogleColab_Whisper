<div align="center">

# GoogleColab Whisper

**音声・動画の文字起こしを、一つのノートブックで。**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Taichi2005/GoogleColab_Whisper/blob/main/notebooks/Whisper_Cohere_Unified.ipynb)
[![Release](https://img.shields.io/github/v/release/Taichi2005/GoogleColab_Whisper?display_name=tag&include_prereleases)](https://github.com/Taichi2005/GoogleColab_Whisper/releases)
[![MIT License](https://img.shields.io/github/license/Taichi2005/GoogleColab_Whisper)](LICENSE)

**Haas-ja v1.5 ｜ Cohere Transcribe 2 ｜ Whisper ｜ Google Drive ｜ TXT / SRT / JSON ｜ Gemini（任意）**

[Colab で始める](https://colab.research.google.com/github/Taichi2005/GoogleColab_Whisper/blob/main/notebooks/Whisper_Cohere_Unified.ipynb) ・ [最新版リリース](https://github.com/Taichi2005/GoogleColab_Whisper/releases/tag/unified-haas-2026.12.29) ・ [従来の統合版](https://github.com/Taichi2005/GoogleColab_Whisper/releases/tag/unified-2026.12.29)

</div>

---

## 最新版｜Haas × Cohere × Whisper Unified

日本語の書き起こしを最優先に、**Haas-ja v1.5 ONNX FP16** を標準モデルとした統合ノートブックです。日本語専用の Haas、細かなタイムスタンプや多言語に対応する Cohere、高速・軽量な Whisper 系を、上から順にセルを実行するだけで選べます。

| 入力モード | 用途 |
| :--- | :--- |
| Drive 一括 | フォルダ内の音声・動画をまとめて処理 |
| Drive 単体 | 指定したファイルだけ処理 |
| 単一 URL | 許可された音声・動画 URL を処理 |
| プレイリスト | 複数の動画をまとめて処理 |

認識モデルは Colab のランタイムで動作するため、文字起こし用 API キーは不要です。Gemini を明示的に有効にした場合のみ、文字起こし結果を Gemini API へ送信します。

## モデルを選ぶ

| プリセット | 向いている用途 | 比較値 |
| :--- | :--- | ---: |
| **Haas-ja v1.5 ONNX FP16（標準）** | 日本語の認識精度を優先 | 5.12% |
| Haas-ja v1.5 ONNX INT8 | 日本語、より小型の公式 ONNX 重み（CPU 専用） | 5.13% |
| Cohere Transcribe 2（2B） | 多言語、細かなタイムスタンプを重視 | 5.84% |
| Cohere Transcribe 2 Nano | 軽量な Cohere 系 | — |
| Whisper large-v3-turbo | Whisper 系高速モデル | — |
| Whisper large-v3 | Whisper 系高精度モデル | — |
| Kotoba-Whisper v2.0 | 日本語向け Whisper 系 | — |

**比較値の根拠：** [Haas-ja-v1.5 ONNX の公式モデルカード](https://huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX) が掲載する日本語 ASR ベンチマーク（asr-ja-bench v2）の CER（文字誤り率、低いほど良い）です。原版 [Haas-ja-v1.5](https://huggingface.co/third-intelligence/Haas-ja-v1.5) は 5.11%、公式 ONNX FP16 は 5.12%、INT8 は 5.13%、Cohere Transcribe 2 は同ベンチマークで 5.84% と報告されています。開発元による測定値であり、本ノートブックの実測値でも、あらゆる日本語音声での優位性の保証でもありません。異なるベンチマークの数値を一列に混在させていません。

> [!IMPORTANT]
> Haas は日本語専用です。標準 FP16（haas-ja-v1.5）は CUDA GPU 専用、INT8（haas-ja-v1.5-int8）は CPU 専用で、CPU 利用を明示的に許可した場合のみ実行できます。Haas の時間情報は実際に認識した音声チャンクの境界に基づくため、単語や短い発話ごとの厳密な字幕位置ではありません。細かなタイムスタンプや多言語の書き起こしを重視する場合は Cohere Transcribe 2 を選択してください。Haas の Colab T4 上での速度優位性は、実測で確認するまで主張しません。

## クイックスタート

1. [最新の統合ノートブックを Colab で開く](https://colab.research.google.com/github/Taichi2005/GoogleColab_Whisper/blob/main/notebooks/Whisper_Cohere_Unified.ipynb)。
2. GPU ランタイムを選択し、環境構築・Google Drive マウントを実行。
3. 入力モードを選び、Drive の音声・動画、または処理する URL を指定。
4. モデル・設定・出力形式を確認して書き起こしを実行。日本語なら標準の Haas FP16 から試せます。
5. 実行ログと Drive の生成ファイルを確認。

既定の Drive 階層は従来版と共通です：

    MyDrive/Colab/Whisper_Transcripts/
    ├── input_audio/          # 音声・動画ファイル
    ├── output_transcripts/   # 文字起こし
    └── gemini_outputs/       # 任意の AI 後処理

元の音声・動画は変更しません。既存出力は標準設定で上書きしません。初回はモデルを取得するため、ネットワーク接続と空き容量が必要です。Haas FP16 では CUDA GPU の実行状態を確認し、CPU への自動切り替えは行いません。INT8 を選ぶ場合は CPU 利用を明示的に許可してください。Colab の GPU 割当や利用可能時間は保証されません。

### 標準設定・詳細機能

| 設定 | 内容 |
| :--- | :--- |
| モデル | Haas FP16 を標準に、Haas INT8・Cohere 2 系・Whisper 系から選択 |
| 言語 | 日本語が標準。Haas 以外はモデルが対応する言語や自動検出も選択可 |
| 精度・量子化 | Haas FP16 は auto / float16、INT8 は auto / int8 を選択。他のモデルは対応する設定で調整 |
| 長時間音声 | 音声を分割して処理。Haas は最大30秒区間に制限し、原音声の時間軸を維持 |
| 出力 | プレーン TXT、時刻付き TXT、SRT、JSON |
| モデル固有の設定 | VAD・無音区間・ビーム探索などは対応モデルのみ |
| AI 後処理 | Gemini による要約・字幕翻訳・カスタム処理（標準は無効） |

### 再現性とモデル出典

- [公式 ONNX モデル](https://huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX/tree/c456bae7792f550169e40c6141ce311f112795c7) の重み・リビジョンを固定して取得します。
- Haas の推論コードは上流コミット e8764a8b01a3db66b1260eb43b424c3a3536828a に固定しています。推論時に公式ネイティブ CPU デコーダーを使用します。FP16 の実行環境は CUDA 12 用 ONNX Runtime GPU 1.26.0 または CUDA 13 用 1.32.0、INT8 は CPU 用 1.26.0 を使用します。
- [Cohere Transcribe 2 論文](https://arxiv.org/html/2612.19230v1) と [公式モデルカード](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) も参照してください。
- モデルの重みはリポジトリおよびリリースアセットには同梱していません。

## URL と Gemini の注意事項

- URL 入力は権利者の許可があり、利用規約上取得可能なコンテンツだけを対象としてください。
- URL の取得可否は配信サービスの仕様・アクセス状況・Colab 環境に依存します。認証・アクセス制限の回避機能ではありません。
- Gemini を利用する場合のみ、Colab のシークレットに GEMINI_API_KEY を登録し、ノートブックからのアクセスを許可してください。秘密情報をセルに直接記載しないでください。
- Gemini へ送信する前に機密情報の有無を確認してください。API の利用料金や制約があり、SRT 翻訳では時間軸・連番の検証も行います。

## 検証状況

今回の Haas 対応版の検証詳細は [最新版リリース](https://github.com/Taichi2005/GoogleColab_Whisper/releases/tag/unified-haas-2026.12.29) を参照してください。

**今回の独立 QA / Colab 検証**

- 既存機能の独立 QA は 11/11 合格、Haas 固有の追加検証4件および実ファイルのハードリンク・コピー回帰テストも合格（検証対象 Notebook の SHA-256: 1edc1d7d72435d376c52ebd10c2874b8b31ecf33f269a96309fd63eec1ff52d3）。
- Colab Tesla T4・CUDA 13・ONNX Runtime GPU 1.32 で公式モデルの直接推論を検証。初回は Hugging Face キャッシュのシンボリックリンクによるパス解決で失敗し、実体化処理を修正後に CUDA プロバイダーを確認しました。
- キャッシュ済み準備 3.12 秒、16.15 秒の合成日本語音声の直接推論 0.527 秒。内容が期待した文と意味上完全に一致することを確認しました。ただし直接推論試験では出力ファイルを保存しておらず、一般的な性能ベンチマークや本ノートブック全セルの実行結果ではありません。
- 完成版ノートブック全セルも、GitHub コミット 2f4fe78d0be995da54999827ff148edabdf92250 の配布ファイルを SHA-256 照合して Colab T4 上で検証・合格しました。Haas FP16 を初期選択のまま、合成日本語音声 16.15 秒の Drive 単体入力・4形式出力のみ変更。キャッシュ済み準備 11.91 秒、認識・保存 0.78 秒、成功1 / 失敗0です。Drive から TXT（217B）、時刻付き TXT（247B）、SRT（249B、実音声区間 0–16.154秒の1クリップ）、JSON（844B）を再読込し、同じ期待内容と意味上の一致を確認しました。エンコーダーは CUDA、公式ネイティブデコーダーは CPU で実行。短い合成音声の実測であり、一般的な速度比較を保証しません。

**前版の実測（Cohere を標準とした統合版、今回の Haas 実測ではありません）**

2026-12-29、Colab Tesla T4（FP16）で合成日本語音声 16.2 秒を処理し、キャッシュ済みモデルの準備 17.47 秒、認識・保存 2.94 秒、成功 1 / 失敗 0。TXT、時刻付き TXT、SRT、JSON の Drive 保存を確認しました。前版独立 QA は 11/11、入力収集回帰テストは 6/6 合格しました。先行の Cohere 独立版は、同じ長さの音声を 4.66 秒、モデル初回取得・読み込みを別途 53.19 秒で確認しています。他のモデルや環境に同じ速度を保証する値ではありません。前版の [リリースと検証詳細](https://github.com/Taichi2005/GoogleColab_Whisper/releases/tag/unified-2026.12.29) を引き続き参照できます。

## 既存ノートブック

旧版を含め、すべての既存 Notebook は維持しています。従来の使い方が必要な場合はそのまま利用できます。

| Notebook | 用途 |
| :--- | :--- |
| [Haas × Cohere × Whisper Unified（最新版）](notebooks/Whisper_Cohere_Unified.ipynb) | 4つの入力モード、モデル選択、TXT/SRT、Gemini |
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

旧版の使い方は [USAGE.md](USAGE.md) を参照してください。既存ノートブックは各作成時点の依存関係に基づいており、現在の Colab 環境では再調整が必要な場合があります。

## 技術情報・ライセンス

- [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) / [Transformers](https://huggingface.co/docs/transformers/model_doc/cohere_asr_v2)
- [OpenAI Whisper](https://github.com/openai/whisper) / [faster-whisper](https://github.com/guillaumekln/faster-whisper)
- [FFmpeg](https://ffmpeg.org/) / [yt-dlp](https://github.com/yt-dlp/yt-dlp) / [Google Gemini](https://ai.google.dev/)

ノートブックのソースコードは [MIT License](LICENSE)。モデル・各ライブラリにはそれぞれのライセンスが適用されます。モデル重みはリリースに同梱しません。

[Issues](https://github.com/Taichi2005/GoogleColab_Whisper/issues) では再現手順、Notebook名、ランタイム・GPU、エラーメッセージをお知らせください。APIキー、個人情報、機密の文字起こしは掲載しないでください。

---

<div align="center">

Made by [Taichi2005](https://github.com/Taichi2005) · [GitHub Releases](https://github.com/Taichi2005/GoogleColab_Whisper/releases)

</div>
