# KoeFlux ASR · Fixed ASR API Cards

[Cloudflare Workers AI](Cloudflare-README.md) · [Groq](Groq-README.md) · [共通ガイド](README-api.md) · [Notebook](Cloudflare_Groq_ASR_API.ipynb)

任意のGPU/モデルを借りるカードではなく、サービスが提供する固定Whisperモデルへ、明示的に許可された音声を送るカードです。既定は送信しないDry Run。課金・送信の明示確認と処理量上限を設け、HTTPエラーでは自動再試行・別APIへの自動切替を行いません。実APIへの送信は未試験です。
