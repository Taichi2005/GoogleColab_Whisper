---
title: KoeFlux ASR ZeroGPU
emoji: 🎙️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12.12"
app_file: app.py
pinned: false
license: apache-2.0
---

# KoeFlux ASR — ZeroGPU Edition

日本語優先の録音音声書き起こしデモ。Colab用Notebookとは別の **Hugging Face Spaces専用テンプレート** です。Gradioページから手動で録音済み音声を選び、短時間だけ共有GPUを使用します。このテンプレートは公開済みSpaceではありません。

## 無料範囲・条件（2026-12-29 時点）

- 既存のZeroGPU公開Spacesは無料で利用できます。無料アカウントはGPU時間を原則 **5分/日**、未ログイン2分/日。残枠は実行開始から24時間単位でリセットされ、混雑・残枠に応じて待機します。
- 自作ZeroGPU Space：無料個人アカウントも、登録から30日超・メール認証済み等の良好な状態で最大2個まで無料ホスト可能です。PROは必須ではありません。アカウントの実際の選択肢を確認してください。
- ハードウェアは標準 `large` がNVIDIA RTX Pro 6000 Blackwellの半分48GB（quota 1倍）、`xlarge` が全GPU 96GB（quota 2倍）。このデモは `large` / 30秒の固定リクエスト上限。予約上限は音声長ではなくGPU関数の時間です。残枠消費・待機はプラットフォームの管理で、1日あたりの処理可能な録音時間を保証しません。
- PRO/有料組織プランの超過利用は有償になる場合があります。このテンプレートに決済処理・追加枠購入・自動再試行はありません。
- 現行の公式ZeroGPUはGradio SDK専用です。固定GPU VM、Jupyter環境、常時稼働の推論APIではありません。
- 公式ドキュメント：[ZeroGPU利用条件](https://huggingface.co/docs/hub/spaces-zerogpu) / [Spaces設定](https://huggingface.co/docs/hub/spaces-config-reference) / [Gradioキャッシュ](https://gradio.app/main/guides/resource-cleanup)

## 手動セットアップ

1. Hugging Faceにログインし、新規Spaceを作成します。作成権限を確認し、**Gradio / ZeroGPU** ハードウェアを指定します。通常の有料GPUを選択しないでください。
2. このフォルダの `README.md`、`app.py`、`core.py`、`requirements.txt` をSpaceのルートへ手動で配置します。APIキーやトークン、個人音声をリポジトリに含めないでください。
3. SpaceのBuildが完了したら、非機密音声を使い動作を確認します。CPUのみの環境で推論は実行しません。追加GPU枠の購入は不要です。
4. 同意チェック後、**WAV/FLAC/MP3（20 MiB以下・最大30秒）** を1つ選択し「書き起こし」を押します。音声選択時にSpaceへアップロードされます。結果（TXT、時刻付きTXT、SRT、実行情報JSON）をZIPでダウンロードします。時刻は15秒以下の実際に処理した音声区間境界であり、単語時刻ではありません。

## 実装仕様

- モデル: [IBM Granite Speech 5.0 470M TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/tree/b8e0718e5b6d70b2e079add8a07c7689c95b89f1)、Apache-2.0。公式重みを固定リビジョン・safetensors限定・remote code無効で読み込みます。日本語を含む多言語対応、言語判定はモデルが自動実施（ja強制は不可）。
- モデルをルートスコープでCUDAへ配置するZeroGPU公式のモデル初期化方式を採用。GPU関数を `@spaces.GPU(duration=30, size="large")` で装飾、リクエスト時にGPU上BF16演算とモデル配置を確認。失敗時はCPUへ自動切替しません。
- CPUでファイルサイズ・実形式・音声時間を検査し、16kHz mono float32に変換してからGPUを予約。15秒以下の断片に分けて順次CTC生成。単語タイムスタンプ、話者分離、BATCH/URL/Drive連携は非搭載。
- インターネットから任意URLを取得する機能、モデル名のユーザー入力、API認証情報、公開APIクライアント用の入口、永続出力はありません。Gradioイベントはprivateですが、これは厳格な認可境界ではなく、公開Spaceは第三者が利用可能です。
- 音声・出力ZIPはサーバー側で一時処理されます。run.jsonに音声ファイル名・内容・認識テキストは含めません。同一のアプリまたはホスト運営者から秘匿されることを保証しません。デバッグ例外や入力内容をアプリ自身はログへ出しません。ダウンロードファイルはランダム名で作成し、約10分後に削除を試行します。Gradioキャッシュも60秒間隔・10分経過で削除対象になります。ホスト側の保存期間は別途確認してください。機密録音にはローカル実行を使用してください。

## 検証状況

- `python -m unittest discover -s . -p "test_*.py"` で短音声の読み取り・制限・モックGPU/モデル・一時出力を検証します。モックはGPU実機テストではありません。
- Graniteの公式推論APIは別の独立CPU環境で日本語公開音声の認識成功を確認済みですが、本Spaceを実際に作成・起動したわけではありません。ZeroGPU上のCUDA/BF16実推論・GPU枠消費は未検証です。

このテンプレートは元のKoeFlux GPU/TPU Notebookを変更しません。商標・モデルライセンスはそれぞれの提供者に帰属します。
