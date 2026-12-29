# Groq — 固定Whisperモデル API

[共通ガイド](README-api.md) · [Colabノートブック](Cloudflare_Groq_ASR_API.ipynb)

- モデル: `whisper-large-v3-turbo`（高速）または `whisper-large-v3`（精度重視）。任意GPUや外部モデルを実行するサービスではありません。
- 通信: 公式 `/openai/v1/audio/transcriptions` HTTPS multipart WAV、Bearer、`verbose_json`。 `GROQ_API_KEY` は環境変数/Colab Secretsに登録。秘密の値はノートブック・ログに記載しません。
- 無料利用枠参考（2026-12-29）: 両モデル10 RPM、100 RPD、1,800 ASH、7,200 ASD、直接アップロード25MB。最低10秒/リクエスト課金。料金参考Turbo $0.04/h、Large $0.111/h。アカウントの組織単位の実際の残量と価格は未照会です。
- カードの約30秒クリップでは100件/日で最大約50分未満、さらに1,800秒/時間の制限と短片の最低課金が適用されるので、単純に毎日120分使えるという意味ではありません。
- 安全制限: 1,800秒/実行・100リクエスト以下、開始6.1秒間隔、直送ファイル25MB以下、全件の見積り後の送信。異常時の自動リトライ、Cloudflareへの切替なし。

```bash
python cloud_asr_api.py --provider groq --model whisper-large-v3-turbo --input "/path/to/authorized-local.wav"
```

上記は dry run（無送信）。送信する場合のみ、権利・費用・現在の利用枠を確認して `--execute --confirm-send-media --acknowledge-potential-cost` を追加してください。

公式: [音声認識](https://console.groq.com/docs/speech-to-text) / [API仕様](https://console.groq.com/docs/api-reference) / [Rate limits](https://console.groq.com/docs/rate-limits) / [モデル・価格](https://console.groq.com/docs/models)

QA: 合成WAVとMock HTTPによるmultipart・429/413停止と出力確認済み。実Groq API・無料残高・Colab動作は未検証。
