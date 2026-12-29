# Cloudflare Workers AI — 固定モデル API

[共通ガイド](README-api.md) · [Colabノートブック](Cloudflare_Groq_ASR_API.ipynb)

- モデル: `@cf/openai/whisper-large-v3-turbo`（任意GPUや任意モデルの実行環境ではありません）
- 通信: 公式HTTPSモデル別REST、Bearer、JSONのBase64 WAV。認証は `CLOUDFLARE_ACCOUNT_ID` / `CLOUDFLARE_API_TOKEN` を環境変数またはColab Secretsで設定。秘密の値はノートブック・ログに記載しません。
- 料金参考（2026-12-29）: 10,000 Neurons/日（アカウント全体で共有）、46.63 neurons/音声分、理論上約214分/日。ただし他の使用・端数処理・価格変更・有料プランにより異なります。モデルページ単価 $0.000513/音声分。カードは残高を照会しません。
- ローカル安全制限: 有効な約30秒WAVクリップ（最大1MB）、最大12,000音声秒/500リクエスト/実行。実際の設定初期値はより小さく、全件の見積もりを先に行います。429、413、他の異常時は即停止。再送やGroqへの切替なし。

```bash
python cloud_asr_api.py --provider cloudflare --model @cf/openai/whisper-large-v3-turbo --input "/path/to/authorized-local.wav"
```

上記は dry run（無送信）。実行前に送信権限・アカウント利用枠・料金を確認し、送信する場合だけ `--execute --confirm-send-media --acknowledge-potential-cost` を付けます。

公式: [モデル・API仕様](https://developers.cloudflare.com/workers-ai/models/whisper-large-v3-turbo/) / [REST認証](https://developers.cloudflare.com/workers-ai/get-started/rest-api/) / [Neurons・料金](https://developers.cloudflare.com/workers-ai/platform/pricing/) / [利用制限](https://developers.cloudflare.com/workers-ai/platform/limits/)

QA: 合成WAVとMock HTTPによる動作確認済み。実Cloudflare API・無料残高・Colab動作は未検証。
