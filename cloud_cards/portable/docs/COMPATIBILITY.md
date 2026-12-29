# KoeFlux ASR — 可搬Jupyterサービス別ガイド

[Portable Jupyter notebook](../notebooks/KoeFlux_ASR_Portable.ipynb) は、専用のCUDAランタイムが用意できる一般的なPython/Jupyter環境で共有コアを動かすためのカードです。実際に各サービスで推論したわけではなく、ノートブックの構文・モック処理までの確認です。無料枠・地域・在庫・本人確認・料金が変わるため、実行前に自分のアカウントの画面で判断してください。

## 1. 共通セットアップ

サービスでGPUを手動起動し、非公開の作業フォルダを確保します。**カードはGPUの予約、課金、登録、認証情報の入力や配布を自動で行いません。** Python 3.11以上、FFmpeg、Git、CUDA対応PyTorch 2.6以上（CUDA12または13）、NumPy、filelock、Transformers 5.27.1、huggingface-hub 2.4以上3未満が必要です。GraniteにはPyTorchと一致するtorchaudioが必要です。Haas FP16にはGPU版ONNX Runtime 1.26.0（CUDA12）または1.32.0（CUDA13）が必要です。CPU版ORTとの混在を避けてください。リポジトリの cloud_cards/requirements-common.txt、requirements-transformers.txt、requirements-haas-cu12.txt または requirements-haas-cu13.txt を選択し、同じPython環境で手動導入してください。各モデルに必要なファイルだけを使い、CUDA12版と13版のORTを同時導入しないでください。既存のサービス環境を無条件に上書きせず、整合するPython/CUDA環境で動かします。

1. Gitクローン、またはGitHubから取得したリポジトリを対象環境の非公開フォルダに手動で配置。例：`git clone https://github.com/Taichi2005/koeflux-asr.git`。
2. 共有コアはリポジトリの `cloud_cards/koeflux_cloud/`。起動するPythonの環境内で親ディレクトリ `cloud_cards` を `PYTHONPATH` に加えるか、手動で `sys.path.insert(0, '/実際のリポジトリパス/cloud_cards')` を実行し、`from koeflux_cloud.core import transcribe_file` を確認します。
3. サービスのファイル管理画面から、このカードの `cloud_cards/portable/notebooks/KoeFlux_ASR_Portable.ipynb` を開くか取り込みます。
4. 自分の非公開フォルダに音声・動画を入れ、ノートブックの `provider`、`private_root`（絶対パス）、`audio_relpath`（相対パス）、`model_preset`、`device_index` を設定します。
5. 設定と利用条件を確認して `run_confirmed=True` で実行。CC7.5以上のCUDA GPUと実際のFP16演算を確認してからコアを呼び出します。M4000など互換性の低いカードやCPUのみのランタイムではエラー停止します。
6. 実行ごとに固有の出力ディレクトリが作成されます。TXT / 時刻付きTXT / SRT / JSONを自分で保存・ダウンロードし、GPUセッションを終了します。

モデルは `haas-ja-v1.5`（標準・日本語専用）、`granite-turboctc`、`whisper-large-v3-turbo`、`cohere2` の4種類。このカードでは日本語設定を使用します。GPUの理論性能や各サービスの動作を保証しません。モデルの初回取得にネットワークが必要な場合がありますが、入力ファイルやユーザー認証情報の自動ダウンロードは行いません。URLを入力に使わず、ローカルファイルのみを処理するカードです。必要に応じて共有コアの `KOEFLUX_CACHE_DIR` を非公開の保持可能なディレクトリに明示設定してください。KOEFLUX_CACHE_DIR はモデルのHFキャッシュと固定Haasランナー（runners）を含むルートです。HF_HUB_OFFLINE=1 の場合は、権限のあるモデルリビジョンの重みおよび固定Haasランナーを事前に用意しておく必要があります。

## 2. サービス別の起動手順

### ModelScope Notebook

- [Notebook公式ガイド](https://modelscope.cn/docs/notebook/intro) / [公式Notebook画面](https://modelscope.ai/my/mynotebook) / [ModelScope公開の導入記事](https://www.modelscope.cn/posts/434591)。
- Notebookの対象インスタンスを手動で起動し、JupyterLabのファイルブラウザからリポジトリまたはノートを取り込みます。GPU無料環境はAlibaba Cloudアカウントの紐付け等が必要になる場合があります。公式導入記事はA10 24GB例・100GBの永続 `/workspace` を示していますが、現在の個別アカウントの割当は保証されません。
- 設定例：`provider='modelscope'`、`private_root='/workspace/private-koeflux'`（自分で作成・確認した非公開パスのみ）。Hugging Faceアクセスやモデル取得に制約があれば処理は停止します。日本の電話番号・アカウントの認証可否、無料GPUの割当は未確認。

### Databricks Free Edition / AI Runtime

- [登録・Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition) / [無料版制限](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations) / [GPU Notebook起動](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/connecting/notebooks) / [Notebook取り込み](https://docs.databricks.com/gcp/en/notebooks/notebook-export-import) / [データ保存](https://docs.databricks.com/aws/en/machine-learning/ai-runtime/develop-workloads/dataloading)。
- 対象ユーザーはLinkedIn本人確認後、限定AI Runtimeにアクセス可能。AI Runtimeの一般GPUはA10/H100等を含みますが、Free Editionの具体的なGPU型番や時間は保証されません。Serverless GPUの割当と利用条件を確認し、NotebookをWorkspaceへImport。
- 非公開のUnity Catalog volumeを使用し、例 `provider='databricks'`、`private_root='/Volumes/<catalog>/<schema>/<volume>/private-koeflux'` を実際に権限のあるパスへ変更。外向きネットワークやパッケージ制約によりモデル取得が失敗することがあります。許可されたワークスペース・ボリューム内の事前キャッシュや承認済み重みだけを利用し、外部アクセス制限を回避しないでください（コアは HF_HUB_OFFLINE=1 を尊重）。モデルServingのGPU/バッチ推論制約とは別のNotebook機能であり、非商用のみ。LinkedIn認証成功・無料GPU利用・日本からの実行は未確認。

### Saturn Cloud

- [公式Free/Serverless情報](https://saturncloud.io/plans/hosted/) / [JupyterLab作成](https://saturncloud.io/docs/user-guide/how-to/resources/jupyter-servers/) / [ファイル取り込み](https://saturncloud.io/docs/user-guide/getting-started/connect_data/)。
- Hosted FreeのGPU付きJupyter serverが実際に選べることを確認して手動起動。公式の[150時間記事](https://saturncloud.io/blog/150-free-hours/)と他の旧公式ページに無料時間の差があるため、現在利用できるGPU・時間・永続性はアカウント画面で確認します。有料Proに自動変更しないでください。
- JupyterLabでファイルをアップロードし、`provider='saturn'`、`private_root` は自分の非公開ドライブの絶対パスを選択。日本からの登録、クレジットカード要否、実GPU割当は未確認。

### Paperspace Gradient

- [公式プラン](https://docs.digitalocean.com/products/paperspace/pricing/) / [Notebook作成](https://docs.digitalocean.com/products/paperspace/notebooks/getting-started/create-jupyter-notebook/) / [ハードウェア](https://docs.digitalocean.com/products/paperspace/machines/details/machine-types/)。
- 公式の無料プラン上の無料GPUはM4000（8GB、Maxwell）で、最大6時間、5GBストレージ、待機や容量制限があります。**M4000は本カードのCC7.5以上条件を満たさないので使用不可。** 対応するGPUを用意できない限り、本カードは停止します。有料GPUへの変更は自動で行いません。
- 対応GPUが契約上利用可能な場合だけ、JupyterからNotebookを取り込み、`provider='paperspace'`、`private_root='/storage/private-koeflux'` 等を実際の非公開ストレージに合わせて設定。新規登録・支払情報・日本からの起動は未確認。

### Lightning AI Studio

- [公式Studio導入](https://lightning.ai/docs/platform/overview/getting-started) / [料金](https://lightning.ai/pricing) / [クレジットと保存領域](https://lightning.ai/docs/platform/overview/faq/billing)。
- 無料CPU Studioでコードと依存関係を準備し、必要に応じてアカウント内でGPUに手動変更。GPUは無料クレジットの対象である場合のみ無料で、付与額・期限・GPU種別は変動します。公式ではGPUの継続固定無料時間を保証していません。個人認証や実電話番号が必要になる場合があります。
- `provider='lightning'`、`private_root` は自分のStudioの非公開ストレージで絶対パスを指定。GPUとモデル取得を終えたら停止し、クレジット残量・ストレージ料金（無料10GB超課金）確認。日本からの認証・GPU割当は未確認。

### molab / marimo

- [公式molabガイド](https://docs.marimo.io/guides/molab/) / [Jupyterからの移行](https://docs.marimo.io/guides/coming_from/jupyter/)。
- このカードは通常のJupyter `.ipynb` であり、molabネイティブカードではありません。marimo公式の変換方法によって別途 `.py` 形式を用意する必要があります。marimoはリアクティブ実行のため、変換後の処理セルが自動実行されないよう明示的な実行ボタンとGPU確認を設けてください。GPU提供や共有コア互換性は実機未確認です。ここではネイティブmolabカードを配布していません。

## 3. ローカルデータと検証範囲

各サービスで入力・出力・キャッシュを公開データセットや共有リンクへ置かないでください。既存出力を上書きしない固有サブフォルダを使用します。処理結果の本文をNotebookへ表示する設定 show_transcript=False が既定です。料金・国・在庫・本人確認はサービスに依存します。本カードはGPU実機性能・無料枠・利用可否・認識精度の検証結果ではありません。
