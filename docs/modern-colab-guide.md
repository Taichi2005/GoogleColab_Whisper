# KoeFlux ASR — Modern GPU Guide

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/KoeFlux_ASR_Modern.ipynb)

Modern GPUは、Google ColabのTesla T4を対象とした新しいGPUノートブックです。既存の [GPU/CPU統合版](../notebooks/Whisper_Cohere_Unified.ipynb) と [TPU専用版](../notebooks/KoeFlux_ASR_TPU.ipynb) は別のノートブックとして保持します。

> [!NOTE]
> T4での実機確認結果と新しいGemini選択フォームを含む利用案内です。実際に動作を確認できたモデル・ランタイムとテスト結果は [QA記録](modern-qa.md) に掲載します。

## 1. 開く前の準備

1. Colabノートブックを開き、「ランタイム」→「ランタイムのタイプを変更」からGPUを選びます。
2. T4を対象にしていますが、使用可能なGPU・割当時間はアカウントと需要で変わります。[Colab公式FAQ](https://research.google.com/colaboratory/faq.html?hl=ja)。
3. ①ソース準備 → ②設定フォームを実行。編集した場合は②を再実行してください。
4. ③実行セルで実際のCUDA事前検査を行い、選んだ入出力先がGoogle Driveの場合だけ接続します。すでに従来フォルダがある場合はそのまま使えます。plan_onlyはDrive接続・依存導入・音声処理なし。

    MyDrive/
    └── Colab/
        └── Whisper_Transcripts/
            ├── input_audio/
            ├── output_transcripts/
            └── gemini_outputs/

非公開の入力・出力・モデルキャッシュを共有ノートブックに貼り付けたり公開しないでください。

## 2. 新しいColab Formで選ぶ

設定は上から順に確認します。

| 設定 | 内容 |
| :--- | :--- |
| 入力 | Drive一括、Drive単体、単一URL、プレイリスト |
| モデル | Haas FP16を初期選択。既存20モデル／実行方式の選択肢 |
| 言語 | 日本語優先。モデルの対応範囲に従う |
| 出力 | TXT、時刻付きTXT、SRT、JSONメタデータと全形式出力 |
| Gemini | 任意の要約・字幕翻訳・カスタム指示。初期OFF、モデルはHeliumが既定 |
| CPU | CPU対応モデル利用時のみ明示許可 |

Haasは日本語専用です。時刻情報はモデルごとの対応範囲が異なります。Haasや区間単位対応モデルの時刻はクリップ境界であり、厳密な単語単位のアラインメントではありません。

### モデル群の選び分け

Haas FP16は日本語認識を優先する初期設定です。Cohereは多言語や細かな時刻情報、Whisperは既存ワークフローとの互換性、Kitsune・KLab・Kanaria・Granite・Parakeetは目的別の追加選択肢です。各プリセットのGPU/CPU要件、CUDA・精度形式、モデルライセンスは既存の [モデル一覧](../README.md#モデル選択) と新しいリリースの確認済み事項を参照してください。KLabは非商用研究用途のみ、Kitsuneは非商用利用のみです。

標準設定で必要なければ、上位GPUの専用高速推論経路をT4で選ぶ必要はありません。T4非対応の方式は拒否されます。すべてのモデルがT4で動作すると保証しません。

### Gemini後処理のモデル指定

文字起こしそのものはGeminiを使用しません。利用時だけフォームで `gemini_enabled` をONにし、Colab Secretに `GEMINI_API_KEY` を登録してください。ONの場合だけ認識本文をGoogle Gemini APIへ送信します。

| 選択肢 | API ID | 利用枠 |
|---|---|---|
| **Helium(既定)** | `gemini-helium` | 無料枠あり* |
| Neon | `gemini-4-neon` | 有料のみ |
| Carbon | `gemini-4-carbon` | 有料のみ |
| Hydrogen | `gemini-4-hydrogen` | 無料枠あり* |
| 3.8 Flash | `gemini-3.8-flash` | 無料枠あり* |
| 3.5 Flash-Lite | `gemini-3.5-flash-lite` | 無料枠あり* |
| Flash最新別名 | `gemini-flash-latest` | 実モデルやプロジェクトに依存 |

`gemini_custom_model` は空欄なら選択欄を使い、任意IDを入力した場合はそちらへ優先します。別名は将来変更される場合があるため固定モデルを推奨。無料枠*の利用可否、上限、料金はプロジェクトにより変わります。無料枠では送信内容がGoogleのサービス改善に使われる場合があります。機密情報の送信は避け、公式[モデル一覧](https://aistudio.google.com/docs/models)・[料金](https://aistudio.google.com/docs/pricing)・[利用規約](https://aistudio.google.com/docs/terms)を確認してください。

エラー・不完全応答では別モデルに切り替えず、正常終了しないGemini結果を保存しません。文字起こし結果は保持します。2026-12-30の実API追加試験では3.8 Flashの要約を統合実行、後処理関数で字幕翻訳とカスタム指示を確認しました。Helium生成は503混雑で未成功です。[QA詳細](modern-qa.md#post-release-gemini-api-smoke-2026-12-30)。

## 3. 依存関係と実行環境

Modern GPU版は、推論のバックエンドごとに依存関係を必要に応じて隔離する設計です。パッケージを基盤Pythonを書き換える代わりに、対応した専用ワーカー環境に導入し、推論を委譲します。毎回、必要な依存を一時的な隔離ワーカーに準備します。モデル重みやpipキャッシュが残っている場合は再利用されるため、モデル取得と環境構築の時間を区別して確認してください。

| 点 | 注意 |
| :--- | :--- |
| CUDA | GPUの種類・CUDAバージョン・実演算の結果で対応可否を判定 |
| 依存関係 | バックエンドごとの整合性を保持。異なるパッケージを無条件に混在させない |
| CPU | 対応を明示したモデル・ユーザー許可の場合のみ。暗黙のCPUフォールバックは行わない |
| キャッシュ | 初回準備と繰り返し実行を分けて記録。ローカルランタイムの永続性は保証されない |
| モデル取得 | 公式重み・コードの取得にネットワークと空き容量が必要 |
| Whisper / CUDA 13 | Linux x86_64 のWhisper系だけにCTranslate2用CUDA 12.8 sidecar（初回取得約595 MB）。固定ホイールSHA256を検証し基盤PyTorch・CUDA環境には導入しない。CUDA 12既存経路は変更なし |
| 失敗時 | ログのエラーを確認し、設定やランタイムを修正。自動で別のモデルやCPUに切り替えない |

利用者のAPIキーや認証情報をノートブックのセルへ直接記載しないでください。Geminiを使用する場合だけ、適切なシークレットを設定して送信内容を確認してください。音声認識そのものに有料文字起こしAPIキーは不要です。

## 4. 保存・終了

入力ファイルは変更しません。出力フォルダからTXT・字幕・メタデータを確認し、長い音声や連続処理がある場合は必要な結果を保存してからランタイムを終了してください。既存作品を上書きしない設定を利用します。URLを入力する場合は取得の許可と利用規約を確認してください。

## 5. 配布ファイル・再現性

- `notebooks/KoeFlux_ASR_Modern.ipynb`：新しいColab Form、nbformat 4.5、必要ソースを含む自己完結型ノートブック。
- `src/koeflux_colab/`：推論、入力収集、出力、実行制御、環境分離などの共有パッケージ。
- Release：ノートブックとソースを確認できる配布バンドル。Notebookとバンドルのハッシュはリリース欄に掲載。

ソースの確認と配布物の取り扱いは同じリビジョンで行います。別の版のパッケージを混ぜないようにしてください。モデルの重みは提供元のライセンスに従います。

## 6. 検証と互換性

[QA記録](modern-qa.md)

独立・担当別のオフライン回帰試験：57/57合格（担当別45、独立12）、Notebookの形式・既存設定とGemini新選択・20モデル・7ソースの埋め込みハッシュを照合。追加独立QAは320の依存経路ケースを確認。合成音声65.25秒とFFmpeg実処理を検証しました。GPUモデルはモック中心です。

2026-12-30、T4のr2実機でHaas FP16・Cohere 2・Granite TurboCTC・Cohere Nanoを確認。CUDA 13環境のWhisper系はCUDA 12ライブラリ不足で初回失敗し、一時修正でWhisper Turbo・large-v3・Kotobaの短い日本語合成音声処理を確認しました。同じr3候補の実機でもWhisper Turboが成功（認識・保存0.92秒、モデル準備11.27秒、ピーク955 MiB、4形式出力）。同じr3のHaas FP16でも68.36秒の合成音声を3区間に分けて4形式出力し、再実行でスキップ・既存4出力のハッシュとサイズの一致を確認しました。短音声1件の結果で一般的な速度・精度は保証しません。

追加の実API・TPU実機検証は[QA記録](modern-qa.md)を参照。これらに含まれないモデル・GPU・入力形式・サービスの動作は確認済みと扱いません。従来GPU版のURLをModern版へ更新しました。旧版はバイト単位で一致するアーカイブを維持し、TPU推論エンジンは未変更（Geminiフォームのみ更新）です。
