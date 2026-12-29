# KoeFlux ASR · Cloud Cards (code preview)

<img src="../docs/assets/cloud-cards.svg" alt="KoeFlux ASR cloud cards: Kaggle, Modal, ZeroGPU, portable CUDA and fixed speech APIs" width="100%">

**Colab以外の環境に対応するソースプレビューです。クラウドのアカウント登録・デプロイ・GPU実機推論・API実送信は未実施。** 既存Colab GPU版20プリセット、TPU版7プリセットと過去のリリースは変更しません。各カードは実際に実行する前に、利用条件・データ公開範囲・GPU割当を確認してください。

## 選ぶカード

| カード | 入口 | 特徴 / 留意点 |
|---|---|---|
| **Kaggle** | [Notebook](kaggle/notebooks/KoeFlux_ASR_Kaggle.ipynb) / [ガイド](kaggle/README.md) | T4×2に対応した独立プロセスを使ったファイル並列。1枚なら1ワーカー。各GPUは16GBでVRAMを合算しない。 |
| **Modal** | [ガイド](modal/README.md) / [CLI](modal/modal_batch.py) | L4/T4のサーバーレス処理。既定はオフライン見積もり。GPUは決済方法が必要、超過に注意。 |
| **Hugging Face ZeroGPU** | [Spaceテンプレート](zerogpu/README.md) | Granite TurboCTC、30秒の短い音声用のGradioデモ。アカウント資格・待機・GPU枠に従う。公開Spaceで機密データ禁止。 |
| **Cloudflare Workers AI** | [専用ガイド](api/Cloudflare-README.md) | 固定Whisper Turbo API。DRY RUNが既定、送信と費用の明示確認。 |
| **Groq** | [専用ガイド](api/Groq-README.md) | 固定Whisper API。DRY RUNが既定、既定の時間・件数制限、ペーシング。 |
| **Portable Jupyter** | [Notebook](portable/notebooks/KoeFlux_ASR_Portable.ipynb) / [互換性](portable/docs/COMPATIBILITY.md) | ModelScope、Databricks、Saturn Cloud、Paperspace、Lightning AI、ローカルJupyter。CUDAと実行環境が対応すれば使用可能（各サービス実機未試験）。 |
| **Colab GPU/CPU** | [従来のNotebook](../notebooks/Whisper_Cohere_Unified.ipynb) | 20プリセット。従来どおり。 |
| **Colab TPU** | [従来のTPU Notebook](../notebooks/KoeFlux_ASR_TPU.ipynb) | 7プリセット。Granite TurboCTC既定。従来どおり。 |

### 対応モデルと出力

共有CUDAコア（Kaggle / Modal / Portable）は4種類：Haas-ja v1.5 ONNX FP16、Granite TurboCTC、Whisper large-v3-turbo、Cohere Transcribe 2。Haasが標準です。全GPU対象の実機最適性は未測定です。CUDA対応GPUがない場合は停止し、CPUへ認識処理を切り替えません（Haasの公式デコーダーはCPUで動く構造）。ZeroGPUは専用のPyTorch CTC構成、APIカードは提供サービスが扱う固定モデルのみです。

出力はTXT、時刻付きTXT、SRT、処理メタデータJSON。字幕は実際の音声クリップ境界時刻で、単語単位の精密なアラインメントではありません。既存のColabのDrive構成やURL入力をこのCUDAコアに移植したわけではありません。新カードはローカルファイルを明示選択する構成です。

## コードの配置と取得

`cloud_cards/` 全体を同じ構造で展開してください。共有パッケージと要件ファイルが必要なカードでは、ファイル単体でなく同梱のソースを利用します。Kaggleは信頼できる固定コミットのソースまたは添付済み非公開Datasetから取得してください。停止・起動・アップロード・API利用の詳細は各カードに記載しています。

- `koeflux_cloud/` : 共通ASRコア（Python 3.11以上、CUDA PyTorch、FFmpeg、必要なモデル依存関係）
- `requirements-common.txt` / `requirements-transformers.txt` / `requirements-haas-cu12.txt` / `requirements-haas-cu13.txt` : CUDA環境に合う組合せを手動導入
- `kaggle/`、`modal/`、`zerogpu/`、`portable/`、`api/` : それぞれ独立の入口、ガイド、テスト
- `validate_cards.py` : 全カードのローカル検証（実際のクラウド呼び出しなし）

各サービスの無料枠に関する数値は2026-12-29時点で確認した公式資料に基づく参考値です。無料なのは利用量・対象モデル・クレジットの範囲内に限られます。このコードは、サービス横断での不正な割当繰り返し・制限回避・無許可アップロードを行いません。

## 検証方法（オフライン）

Python 3.11以上、FFmpeg/ffprobeを用意し、検証専用環境に `requirements-dev.txt` の依存ライブラリを手動導入してください。

```bash
cd cloud_cards
python -m pip install -r requirements-dev.txt
python validate_cards.py
```

既定のテストスイートでは合成テスト音声とモックによるGPU・APIの検証を行います。新規アカウント登録、課金、クラウドデプロイは不要です。実機検証とは区別します。`--static-only` を指定するとPythonとNotebook形式のみを検証できます。

[検証記録](QA-summary.md) · [SHA-256マニフェスト](SHA256SUMS.txt)

## セキュリティ

APIキー・トークン・カード情報をノートブックやリポジトリに書かないこと。APIカードとModalは実行・送信・潜在費用に関して明示的な確認が必要です。Provider SDKの資格情報やメディアファイルはリポジトリにコミットしないでください。権限のある音声のみを扱い、ノート・Dataset・Storage・Spaceの可視性も確認してください。

**English**: This is a source-code preview with portable CUDA ASR, Kaggle dual-device file dispatch, Modal ephemeral batches, a ZeroGPU Space template and fixed Cloudflare/Groq ASR clients. Existing Colab notebooks are unchanged. Local regression tests are not provider-hardware validation; no cloud jobs or paid API requests were executed.
