# 固定モデルのクラウド音声認識 API / Cloudflare Workers AI & Groq

これは **任意のGPUを貸し出すサービスではありません。** 既定モデルの音声認識APIを呼び出す独立カードです。既存GPU/TPUノートブックのモデル選択・データ処理設定を変更しません。

## 利用前の注意

- **既定では dry run**：ローカルFFmpegによる全ファイルの分割と利用量見積もりのみ。API通信、秘密キー取得、出力フォルダ作成はありません。
- 実行には送信許可と課金可能性の両方の確認が必要です。無料枠残量はアカウント全体の他の使用分に依存し、カードは取得しません。実行前に提供元の現在の制限、プラン、残量、支出上限を確認してください。
- 選択した提供元に音声が送信されます。権利と送信許可が確認できる **ローカルファイル1件** に限ります。URL、プレイリスト、リモートストレージURL、ネットワーク共有は対象外です。
- 初回実行にも費用が発生する可能性があります。429、413、その他のHTTP/ネットワーク/応答異常時は停止し、同じリクエストの自動再送・他サービスへの切替を行いません。タイムアウトやエラーでも処理/課金済みの場合があります。
- 出力フォルダは新規作成のみ。同じ入力・モデルの同一出力先が存在する場合は、途中失敗も含め再送を拒否します。別の出力先や別ファイル名を手動指定した場合の重複送信は検出できません。

## 利用枠の目安（公式情報、2026-12-29取得）

| サービス | モデル | 無料枠/料金の参考 | カードの制限 |
|---|---|---|---|
| Cloudflare Workers AI | `@cf/openai/whisper-large-v3-turbo` | 10,000 shared Neurons/day; 約46.63 neurons/min, 約214分/日（他使用なしの理論値）; 有料単価はモデルページ $0.000513/min | 上限12,000秒/実行、500リクエスト以下、WAV片1MB未満、合計利用制限 |
| Groq | `whisper-large-v3-turbo`, `whisper-large-v3` | 無料の公開基準 10 RPM / 100 RPD / 1,800 ASH / 7,200 ASD (Audio Seconds per Hour/Day), 直アップロード25MB; 最低10秒/リクエスト課金、Turbo $0.04/h、Large $0.111/h | 上限1,800秒/実行、100リクエスト以下、10RPM以下（開始間隔6.1秒）、短片の最低10秒を見積もりに算入 |

各クリップは約28〜30秒（最後は短い場合あり）、適度に静かな切断点を使用します。Groq の100リクエスト/日が最大約50分の送信をさらに制限し、静かな点での分割や短い末尾によって実用上はこれより短くなります。1,800秒/時間の制限、最低課金、他の利用分も別に適用されます。上記枠や料金は保証ではありません。カード初期値：600秒、30リクエスト、40MBの合計リクエスト本文、$0.10の有料単価参考見積もり上限。必要に応じ保守的な上限内で変更できます。

## セットアップ

Python 3.11+ と FFmpeg が必要です。Python追加ライブラリは不要です。Google Colab では付属 `Cloudflare_Groq_ASR_API.ipynb` を開き、Drive（必要時）またはアップロード済みローカルファイルの絶対パスを指定します。CLIの場合は以下のように実行してください。

```bash
python cloud_asr_api.py --provider groq --model whisper-large-v3-turbo --input "/path/to/local.wav" --output-dir "cloud_asr_outputs"
```

Cloudflareの場合：`--provider cloudflare --model @cf/openai/whisper-large-v3-turbo`。

秘密キーはColab Secrets（鍵アイコン）または環境変数に設定します。値をノートブックに貼り付けないでください。

- Cloudflare: `CLOUDFLARE_ACCOUNT_ID` と `CLOUDFLARE_API_TOKEN`（対象アカウントのWorkers AI権限）。[REST API setup](https://developers.cloudflare.com/workers-ai/get-started/rest-api/)
- Groq: `GROQ_API_KEY`。[API keys](https://console.groq.com/keys)

見積もりを確認し、送信する場合だけ同じコマンドに `--execute --confirm-send-media --acknowledge-potential-cost` を追記してください。ノートブックでは対応する3つのチェック欄を自分で有効化します。

出力は新規実行フォルダの `transcript.txt`、`timed.txt`、`transcript.srt`、`metadata.json` とリクエスト記録。停止時は `partial-*` を出力し、成功済みの結果と試行記録を保持します。SRT時刻は送信した実際の音声サンプル区間で、単語・文字の厳密な発声位置ではありません。APIの返却したセグメント/VTTがあっても、このカードではクリップ単位と表示します。人工的な単語時刻を生成しません。

## API仕様・公式ソース

- Cloudflare [モデル](https://developers.cloudflare.com/workers-ai/models/whisper-large-v3-turbo/) / [RESTモデル実行](https://developers.cloudflare.com/api/ai/methods/run-model/) / [Base64送信例](https://developers.cloudflare.com/workers-ai/guides/tutorials/build-a-workers-ai-whisper-with-chunking/) / [料金・Neurons](https://developers.cloudflare.com/workers-ai/platform/pricing/) / [Rate limit](https://developers.cloudflare.com/workers-ai/platform/limits/)
- Groq [Speech-to-text](https://console.groq.com/docs/speech-to-text) / [API reference](https://console.groq.com/docs/api-reference) / [現行アカウントのRate Limit](https://console.groq.com/docs/rate-limits) / [価格・モデル](https://console.groq.com/docs/models)

Cloudflareはモデル固定RESTにJSONのBase64 WAV、Groqは音声サーバーへのmultipart WAV。どちらもHTTPS/Bearer、応答の完全性を確認し、リダイレクト・自動リトライなし。認証キーと提供元エラー本文はログに出力しません。

## QA

Windows Python 3.13 + FFmpegで合成65秒音声、実API通信をしないMock HTTPによる8テスト合格。CLI dry run、両形式、サンプル境界、SRT、同意・上限、エラー停止、再送防止を確認しました。Colab実行・本番APIの実認証/精度は未検証です。

```bash
python -m unittest -v test_cloud_asr_api
```
