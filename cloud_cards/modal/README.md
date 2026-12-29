# Modal | KoeFlux Cloud

**ローカルCLI + 一時的なCUDA GPU関数。** 旧Modal Notebookではありません。既定モデルはHaas-ja-v1.5、日本語。L4（24GB）を推奨し、T4（16GB）も明示選択できます。他GPUへの置換やCPU推論は行いません。

> 2026-12-29の公式資料に基づく実装です。ローカルのモック・ファイル処理は検証済みですが、実アカウントでのGPU割当、コンテナビルド全体、ASRの実測、請求は未検証です。無料保証はありません。

## 1. 課金とプライバシー

- Starterは月額基本料 $0、月 $30の対象computeクレジット。GPUには有効な支払方法が必要です。
- Modalの Usage & Billing で Workspace spend limit（クレジット差引後の自己負担額）を確認し、自己負担を望まない場合は $0 に設定してください。Workspace budget（使用額上限）とは別の設定です。他のワークロードも同じクレジットを消費します。本スクリプトは設定変更・検証を行いません。
- 3つの実行確認フラグが揃わない限りGPU関数を呼び出しません。
- 選択した音声は認証済みWorkspaceの一時関数引数としてModalに送られます。2 MiB超の引数はModalのオブジェクトストレージ経由です。公開エンドポイントは作りませんが、送信権限がある音声だけを使用し、プライバシー・保持期間・処理地域の条件を確認してください。機密音声にはローカル版を推奨します。
- トークンや支払情報はコードに書かずModalのローカル認証設定を使用してください。Google Drive接続、Gemini、音声外部APIは使用しません。

公式資料：[料金](https://modal.com/pricing) · [GPU条件](https://modal.com/docs/guide/gpu) · [予算と自己負担上限](https://modal.com/docs/guide/budgets) · [データ転送](https://modal.com/docs/guide/local-data)

## 2. 準備（手元のPC）

リポジトリ一式を取得しルートでターミナルを開きます。共有コア cloud_cards/koeflux_cloud/core.py と __init__.py が必要。ローカルPython 3.11以上推奨。

Windows PowerShell:

~~~powershell
python -m venv .venv-modal
.\.venv-modal\Scripts\python.exe -m pip install modal==1.7.0
.\.venv-modal\Scripts\modal.exe setup
~~~

macOS/Linux:

~~~bash
python3 -m venv .venv-modal
source .venv-modal/bin/activate
python -m pip install modal==1.7.0
modal setup
~~~

modal setupで本人が正しいアカウントとWorkspaceへ認証し、net spend limitと残クレジットを確認します。ローカルのPyTorch/FFmpegのインストールは不要です。

### まずオフライン計画表示

~~~powershell
.\.venv-modal\Scripts\python.exe cloud_cards/modal/modal_batch.py --input "C:\audio\meeting.wav" --output-dir "C:\ASR\results"
~~~

--execute を指定しない限り、ファイル存在・拡張子・サイズ・料金概算を表示するだけです。Modal SDKの読み込み、音声内容の読み取り／転送、出力フォルダ作成は行いません。

## 3. 明示的なGPU実行

料金と送信内容の確認後だけ、3つのフラグを追加します。

~~~powershell
.\.venv-modal\Scripts\python.exe cloud_cards/modal/modal_batch.py --input "C:\audio\meeting.wav" --output-dir "C:\ASR\results" --execute --confirm-billing --confirm-upload
~~~

複数ファイル時は --input を繰り返します。modal runと同じ一時アプリのライフサイクルをSDKの app.run(detach=False) で利用します。直接 modal deploy しないでください。

| 設定 | 既定値 |
|---|---|
| GPU | L4（L4/T4から選択） |
| モデル | haas-ja-v1.5 |
| 言語 | ja |
| 実行タイムアウト | 600秒（60〜1800秒） |
| 最大入力 | 1〜8ファイル、1ファイル64 MiB、合計128 MiB |
| 音声時間 | 1ファイル60分、全体120分（GPU側でFFmpeg実デコードを確認） |
| 出力 | TXT / 時刻付TXT / SRT / JSON |
| 実行数 | 同時GPUコンテナ最大1、アプリ再試行なし |

時間確認はクラウド内でモデル実行前に行います。長時間圧縮音声がGPU側で拒否された場合も計算費用は発生します。送信前に音声長を確認し、長い場合はあらかじめ分割してください。ファイルサイズは実行時間の保証ではありません。

指定例:

~~~powershell
.\.venv-modal\Scripts\python.exe cloud_cards/modal/modal_batch.py --input "C:\audio\meeting.wav" --output-dir "C:\ASR\results" --gpu T4 --model whisper-large-v3-turbo --language ja --timeout 600 --execute --confirm-billing --confirm-upload
~~~

モデル選択:
- haas-ja-v1.5: 日本語のみ、FP16 ONNX既定。
- granite-turboctc: ja/auto/en/fr/de/es/pt/it（言語指定を強制しないモデル自動認識）。
- whisper-large-v3-turbo: autoまたは対応する2文字言語コード。
- cohere2: ja/auto/en/fr/de/it/es/pt/el/nl/pl/zh/ko/vi/ar。

GPU限定、字幕時刻は実音声チャンク境界で単語アラインメントではありません。精度・速度はModal上で未計測です。

## 4. 費用目安（保証額ではありません）

2026-12-29公式掲載レート。CPU物理2コア/RAM8 GiBの指定値で単純計算:

| GPU | GPU単体/時 | CPU/RAM込/時 | 600秒実行+300秒startup+2秒idle |
|---|---:|---:|---:|
| L4 | $0.7416 | 約$0.90 | 約$0.225 |
| T4 | $0.54 | 約$0.70 | 約$0.175 |

実際はCPU/RAM実測（指定値以上）、初回ロード、ビルド、その他オーバーヘッド、リージョン倍率、転送、料金変更、別ワークロードの影響を受けます。見積額は無料枠内または費用上限の保証ではありません。StarterのModel APIsはcomputeクレジット対象外ですが、本カードはModel APIを利用しません。

## 5. 出力・後片付け

新規 koeflux-modal-ランダムID/001/ などへ出力を返します。batch-summary.jsonには手元の入力順序・ファイル名・成否・SHA256を保存します。元の音声や既存結果は変更しません。個別失敗時は後続ジョブを継続。一時コンテナ内の音声はTemporaryDirectory終了時に消去されます。

モデルキャッシュはコンテナ内のみ（KOEFLUX_CACHE_DIR=/tmp/koeflux-model-cache、HF_HOME=/tmp/koeflux-hf-cache）。名前付きVolume、永続ストレージ、常駐サービス、スケジュールは作成しません。次回モデルの再ダウンロードが発生し得ます。min=0、scale-down=2秒、一時アプリ終了時に停止。プラットフォーム側の中断/再実行、データ保持、ビルドキャッシュにはModalの条件が適用されます。中断時にはDashboardでアプリの停止を確認してください。プロバイダー側データの即時消去は保証しません。

## 6. 依存関係

Modal SDK公式安定版 modal==1.7.0。リモートDebian slim/Python 3.12、apt FFmpeg + git + libsndfile1、公式CUDA12.6ホイール PyTorch/torchaudio 2.11.0、onnxruntime-gpu 1.26.0、Transformers 5.27.1、NumPy 2.5.5、HF Hub >=2.4,<3、filelock >=3.16,<4、soundfile >=0.13,<1、sentencepiece >=0.2,<1。依存チェック失敗時はGPU処理へ進みません。実GPU名と共有コアのCUDA判定を強制します。公開重みや依存ソフトの配布元にもアクセスします。Haas runnerとモデルのリビジョンは共有コアが管理。

情報源: [Modal PyPI](https://pypi.org/project/modal/1.7.0/) · [PyTorch公式CUDA索引](https://pytorch.org/get-started/previous-versions/) · [ORT GPU](https://pypi.org/project/onnxruntime-gpu/1.26.0/) · [Transformers](https://pypi.org/project/transformers/5.27.1/)

## 7. ローカルQA（GPUなし）

~~~bash
cd cloud_cards/modal
python -B -m unittest -v test_modal_batch
~~~

Modal認証、API呼び出し、課金、音声アップロードは不要。合成無音WAVの実FFmpegデコードテストはローカルFFmpegがあれば実行、その他はローカルモックです。
