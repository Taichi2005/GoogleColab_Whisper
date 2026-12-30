# 🎙️ KoeFlux ASR  ·  Colab Edition
**日本語の録音・動画を、まとめて文字起こし。**<br>
20種類のモデル／実行方式 · 4つの入力モード · TXT／字幕／時刻付きTXT

---

## まずは3ステップ

| 手順 | やること |
|:--|:--|
| **01｜準備** | Colabの「ランタイム」→「ランタイムのタイプを変更」で GPU を選択。初めての方は T4 以上で既定設定をご利用ください。|
| **02｜設定** | 下の「設定フォーム」で入力モード・モデル・出力形式を選択し、フォームセルの ▶ を押して「設定確認完了」を確認。普通の使い方なら基本設定だけで十分です。|
| **03｜実行** | 最後の「実行」セルを ▶ で実行。Driveを使う場合は認証してください。設定後に「ランタイム」→「すべてのセルを実行」でもOK。設定項目を変更したら必ずフォームセルを再実行してから最後のセルを実行してください。|

> **初期設定**　Drive一括処理 × Haas ONNX FP16 × 日本語 × TXT＋SRT<br>
> 元ファイルは変更せず、保存済みの出力はスキップします。Gemini・CPU利用・URL取得は既定でOFF（URL取得は権利確認したURLモードの場合だけ）。<br>
> 設定確認だけなら **plan_only** をON。モデル取得・ファイル処理・Drive接続・URLアクセス・Gemini送信を行いません。

## 入力の選び方

| フォームの値 | 対象 | 必要な入力 |
|:--|:--|:--|
| `drive_all` | フォルダ内の対応音声・動画をすべて | `input_dir` |
| `drive_single` | 同じフォルダの1ファイルだけ | `input_dir` と `specific_filename`（例：meeting.wav） |
| `url_single` | 許可された動画・音声URL 1本 | `video_url` と `authorized_url` |
| `url_playlist` | 許可されたプレイリスト（最大件数の設定あり） | `video_url`・`playlist_limit`・`authorized_url` |

URLは自分が利用・ダウンロード・書き起こしを許可されているものだけ。DRM・認証・地域制限等の回避は行いません。公開動画でも配信元が取得を制限している場合があります。

## モデル選びで迷ったら

| 目的 | おすすめの選択肢 |
|:--|:--|
| 日本語の標準設定 | **haas-ja-v1.5**（既定・ONNX FP16 GPU）|
| CPUで処理したい | haas-ja-v1.5-int8 ＋ `allow_cpu` をON |
| 詳細な字幕時刻・多言語 | cohere2／cohere2-nano（日本語はトークン単位）|
| 汎用・速度重視の候補 | whisper-large-v3-turbo、granite-turboctc |
| Whisper系の精度優先・日本語特化 | whisper-large-v3、kotoba-whisper-v2.0 |
| 軽量化・別実行方式を試したい | Haas Q6_K・KLab・Kanaria（GGUF）、Kitsune |
| 録音音声向け別モデル | parakeet-ja／parakeet-ja-dialogue（NeMoの独立環境）|
| ネイティブ高速版の実験 | haas-ja-v1.5-fast-experimental（対応GPU・明示許可・専用環境）|

既定Haasの時刻付き出力は音声区間境界の目安で、単語アラインメントではありません。Cohere・Whisperの時刻方式は各バックエンドによります。追加モデルの実速度・精度は音声と環境によるため、同一条件での最速・最高精度を保証しません。

**制約:** KLabは非商用研究用途、Kitsuneは非商用用途限定。GGUFはspeech.cppのVulkan/CPUを選択（VulkanはCUDAとは異なります）。CPU使用には明示許可が必要です。Haasネイティブ高速版はLinux Python 3.13、uv、SM80以上のネイティブBF16対応GPU、ドライバ580以上が必要で、T4には対応しません。

## 保存先は変えていません

既定フォルダ（Google Drive → MyDrive → Colab → Whisper_Transcripts）:

- `input_audio`：元の音声・動画を入れる
- `output_transcripts`：TXT・SRT・時刻付きTXT・JSONメタデータ
- `downloaded_audio`：許可されたURL音声を保持する場合だけ
- `gemini_outputs`：Geminiを有効にした場合だけ

出力形式、上書き、VAD、言語、精度、保存先変更はフォームの「高度な設定」で指定できます。Geminiは任意かつ既定でOFF、ONの場合だけ本文をGoogle Gemini APIへ送信します。既定モデルは **Gemini Helium**。固定ID・最新別名・任意IDを選べます。NeonとCarbonは有料API枠のみ、その他の無料枠・上限・料金はプロジェクトの条件を確認してください。[モデル一覧](https://aistudio.google.com/docs/models)・[料金](https://aistudio.google.com/docs/pricing)。必要なキーはColabのSecret（`GEMINI_API_KEY`）で管理し、フォームやNotebookの本文へ書かないでください。

[Haas ONNX](https://huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX) · [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) · [Colab公式フォームガイド](https://colab.research.google.com/notebooks/forms.ipynb)
