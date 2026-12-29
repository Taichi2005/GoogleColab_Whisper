# KoeFlux ASR · Kaggle GPU Card

[専用Notebook](notebooks/KoeFlux_ASR_Kaggle.ipynb)を取得して、KaggleのNotebookにインポートします。実際にGPUを選択し、データの公開範囲とコア・モデルの準備を確認してから、最後の実行セルを有効にしてください。

- T4×2を1枚ずつ分けて使い、複数ファイルを並列に処理します。1音声は1GPUで処理し、VRAMは合算しません。
- 入力: 非公開の `/kaggle/input/` Dataset。出力: `/kaggle/working/` の実行別フォルダ。GPU無しは停止。
- 新規登録や課金、Kaggleの実行・GPU割当はこのコードベースでは未実施です。無料枠・電話認証・待ち時間・利用条件はKaggleの画面で確認してください。

[Notebook公式資料](https://www.kaggle.com/docs/notebooks) · [T4×2移行案内](https://www.kaggle.com/product-announcements/735239) · [共通ソースのガイド](../README.md)
