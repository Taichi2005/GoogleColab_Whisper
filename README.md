<div align="center">

# GoogleColab Whisper

**音声・動画の文字起こしを、ひとつのノートブックで。**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Taichi2005/GoogleColab_Whisper/blob/main/notebooks/Whisper_Cohere_Unified.ipynb)
[![Release](https://img.shields.io/github/v/release/Taichi2005/GoogleColab_Whisper?display_name=tag&include_prereleases)](https://github.com/Taichi2005/GoogleColab_Whisper/releases)
[![MIT License](https://img.shields.io/github/license/Taichi2005/GoogleColab_Whisper)](LICENSE)

**Cohere Transcribe 2 ｜ Whisper ｜ Google Drive ｜ TXT / SRT ｜ Gemini（任意）**

[統合版を開く](https://colab.research.google.com/github/Taichi2005/GoogleColab_Whisper/blob/main/notebooks/Whisper_Cohere_Unified.ipynb) · [リリース](https://github.com/Taichi2005/GoogleColab_Whisper/releases) · [既存ノートブック](#既存ノートブック)

</div>

---

## 最新版｜Whisper × Cohere Unified

従来の用途別ノートブックをひとつにまとめた統合版です。日本語の認識精度を重視した **Cohere Transcribe 2（2B）** を標準に、必要に応じて高速・軽量モデルや Whisper 系へ切り替えられます。

### 使いたい機能を選ぶだけ

| 何を文字起こしする？ | 入力モード |
| :--- | :--- |
| Google Drive の音声・動画をまとめて | Drive 一括 |
| 特定の音声・動画だけ | Drive 単体（ファイル名指定） |
| 動画・音声の URL | 単一 URL |
| 複数の動画を順番に | プレイリスト |

同じ処理画面で、モデル・言語・字幕・AI後処理を選択できます。認識モデルは Colab のランタイムで動作し、Cohere API キーは不要です。Gemini を明示的に有効化した場合のみ、文字起こし結果が Gemini API に送信されます。

## クイックスタート

1. [統合版を Colab で開く](https://colab.research.google.com/github/Taichi2005/GoogleColab_Whisper/blob/main/notebooks/Whisper_Cohere_Unified.ipynb)。
2. GPU ランタイムを選択し、環境構築・Driveマウントのセルを実行します。
3. 入力モードを選択。Drive なら音声・動画ファイルを入力フォルダに置き、URL なら対象の URL を指定します。
4. モデル・出力形式を確認して文字起こしを実行。（日本語高精度モデル・TXTとSRT・標準設定で利用できます）
5. 実行ログと保存された出力を確認します。

既定の Google Drive フォルダ（従来版と共通）：

```text
MyDrive/Colab/Whisper_Transcripts/
├── input_audio/          # 音声・動画ファイル
├── output_transcripts/   # TXT / SRT
└── gemini_outputs/       # 任意の AI 後処理
```

元の音声・動画ファイルは編集しません。既存結果は標準設定で上書きしません。複数ファイルの処理中に問題が起きた場合は個別ファイルのエラーを確認できます。

> [!TIP]
> Colab で GPU を選択し、日本語中心なら標準モデルから使い始めてください。GPU メモリ不足の場合は分割秒数やモデルを見直します。初回はモデル取得が必要で、無料ランタイムでの GPU 割当・利用時間は保証されません。

## モデルの選び方

| モデル | 向いている使い方 | 公式論文の日本語 FLEURS CER ↓ |
| :--- | :--- | ---: |
| **Cohere Transcribe 2（2B）** | 日本語の認識精度を優先（標準） | **2.28%** |
| Cohere Transcribe 2 Nano | 軽量・速度重視 | 4.17% |
| Whisper large-v3-turbo | Whisper 系の高速モデル | 4.27% |
| Whisper large-v3 | Whisper 系の高精度モデル | 4.61% |
| Kotoba-Whisper v2.0 | 日本語向け Whisper 系 | — |

出典：[Cohere Transcribe 2 論文・Table 2](https://arxiv.org/html/2612.19230v1) / [公式モデルカード](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)。CER は文字誤り率で低いほど良好。上記は論文の比較結果であり、本統合版で同一条件のベンチマークを実施した結果ではありません。方言、講義、会議、騒音下など、全用途での認識精度を保証するものではありません。モデルや言語によって扱える設定は異なります。

### 標準設定と詳細設定

初期値は Cohere Transcribe 2（2B）、日本語、精度自動選択、60秒分割です。TXTとSRTを保存し、既存出力は保護します。Gemini・VAD・URL音声の保管は初期無効です。プレイリストは初期設定で最大50件を処理します。必要に応じて設定を調整してください。

| 項目 | 説明 |
| :--- | :--- |
| 言語 | 日本語を標準に、モデルが対応する言語または自動検出を利用 |
| 精度・量子化 | 対応するモデルと GPU に合う計算精度を選択 |
| 分割秒数 | 長時間音声のメモリ負荷を調整 |
| VAD・無音区間・ビーム幅 | バックエンドが対応する場合に利用（Cohere と faster-whisper は実装が異なります） |
| 出力 | プレーン TXT、時刻付き TXT、SRT、複数形式 |
| AI 後処理 | Gemini による要約、字幕翻訳、カスタム処理（初期無効） |

Cohere の日本語タイムスタンプはトークン単位のモデル推定に基づく字幕であり、音素レベルの厳密な時刻や話者分離を保証しません。Whisper の VAD・量子化・ビーム設定を Cohere にそのまま適用することはできません。

## URL と Gemini の注意事項

- URL 処理は権利者の許可があり、利用規約上取得可能なコンテンツだけを対象としてください。
- URL の取得可否はサービス側の仕様、アクセス制限、Colab の実行環境に依存します。認証・アクセス制限の回避機能ではありません。
- Gemini を利用する場合のみ、Colab のシークレットに `GEMINI_API_KEY` を登録し、ノートブックからのアクセスを許可してください。秘密鍵を直接セルに書かないでください。
- Gemini への送信前に機密情報の有無を確認してください。API の利用条件や料金は契約によって異なります。SRT 翻訳では字幕番号・時刻の整合性を検査します。

## 検証状況

独立QA 11/11合格、入力処理回帰 6/6合格。Notebookスキーマ・全コードセルの構文、実FFmpegで12秒音声の192,000サンプル保持、4入力モード、再処理保護、SRT整合性・各APIのモックを検証しました。統合版はColab Tesla T4（FP16）上で、配布NotebookのSHA-256を確認した上で全コードセルを既存の接続済みランタイムで実行しました。合成日本語音声16.2秒・単一ファイル・全形式出力で、モデル準備17.47秒（キャッシュ済み）、認識と保存2.94秒、成功1/失敗0。TXT・時刻付きTXT・SRT・JSONの4ファイルがDriveへ保存され、通常TXTは先行版実測結果と一致しました。新規セッションはColabの同時セッション制限により割り当てできなかったため、既存ランタイムを再利用しました。その他のモデル・外部URL・Gemini実APIは未検証です。

> [!NOTE]
> 統合版は初回プレリリースです。ソースモードや出力設定ごとの実環境検証状況はリリースノートを参照してください。GPU・URL・Gemini の動作がすべての環境で確認されたわけではありません。

参考：先行公開した独立版 Cohere Transcribe 2 Japanese では、2026-12-29 に Colab Tesla T4 で日本語合成音声 16.2 秒を 4.66 秒で推論し、TXT／SRT の Drive 保存を確認しました（初回モデル取得・読み込み 53.19 秒は別）。この数値は独立版の実測であり、統合版の速度を保証するものではありません。

## 既存ノートブック

旧版を含め、すべての既存 Notebook は維持しています。従来の使い方が必要な場合はそのまま利用できます。

| Notebook | 用途 |
| :--- | :--- |
| [Whisper × Cohere Unified（統合版）](notebooks/Whisper_Cohere_Unified.ipynb) | 4つの入力モード、モデル選択、TXT/SRT、Gemini |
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
