from pathlib import Path
import json
root=Path(__file__).resolve().parent
src=(root/"cloud_asr_api.py").read_text("utf-8-sig")
src=src.rsplit('if __name__=="__main__":',1)[0].rstrip()
def md(id,text):return {"cell_type":"markdown","metadata":{"id":id},"source":text.splitlines(keepends=True)}
def code(id,text):
    compile(text,id,"exec")
    return {"cell_type":"code","metadata":{"id":id,"cellView":"form"},"source":text.splitlines(keepends=True),"execution_count":None,"outputs":[]}
overview="""# ☁️ Cloudflare / Groq 固定ASR API

**このノートブックは任意GPU実行ではなく、提供元の固定WhisperモデルへのAPI送信です。**

1. 必要に応じてGoogle Driveをマウントします（任意）。
2. 2番目のコードセルでカードを読み込みます。
3. 最後のセルに権利・送信許可のあるローカル音声/動画ファイル1件のパスを指定し、dry runの見積もりを確認します。
4. 送信・課金可能性に納得した場合だけ、秘密キーをColab Secretsで設定し、3つの実行確認欄を有効にします。

無料枠はアカウント全体で共有され、残高は取得しません。Cloudflare 10,000 Neurons/日・約46.63 neurons/分、Groq 無料公開基準10 RPM/100 RPD/1,800 ASH/7,200 ASD、最小10秒/リクエスト課金。約30秒分割のため100リクエスト/日では約50分未満が目安です。料金・利用枠は変動し、有料プランでは請求される場合があります。

- **Cloudflare**: `CLOUDFLARE_ACCOUNT_ID` と `CLOUDFLARE_API_TOKEN`
- **Groq**: `GROQ_API_KEY`

キーをノートブックの変数に書かず、Colab Secretsの鍵アイコンから設定してください。
出力: TXT、時刻付きTXT、SRT、メタデータ。時間は実際の送信クリップ境界であり、単語タイムスタンプではありません。
エラー時は自動再試行せず、途中までの結果と試行記録を保存します。既存出力は上書きしません。
公式: [Cloudflare](https://developers.cloudflare.com/workers-ai/models/whisper-large-v3-turbo/) / [料金](https://developers.cloudflare.com/workers-ai/platform/pricing/) / [Groq](https://console.groq.com/docs/speech-to-text) / [Rate limits](https://console.groq.com/docs/rate-limits)

Windowsでの独立Mockテスト合格。Colab、本番API実通信は未検証です。
"""
drive="""#@title ① 任意：Google Drive接続
#@markdown Driveに置いたファイルを指定する場合のみオンにして実行。未接続のまま /content の手動アップロード済みファイルも使用可能です。
mount_drive = False #@param {type:"boolean"}
if mount_drive:
    from google.colab import drive
    drive.mount("/content/drive")
else:
    print("Drive mount skipped.")
"""
form="""#@title ③ 見積もり・実行
#@markdown **既定 dry run / ネット送信なし。** 選択した提供元へ音声が送信されること、料金が生じる可能性を認識してから実行してください。
provider = "cloudflare" #@param ["cloudflare","groq"]
model = "@cf/openai/whisper-large-v3-turbo" #@param ["@cf/openai/whisper-large-v3-turbo","whisper-large-v3-turbo","whisper-large-v3"]
language = "ja" #@param ["ja","auto","en"] {allow-input:true}
input_path = "" #@param {type:"string"}
output_dir = "/content/drive/MyDrive/Colab/Whisper_Transcripts/cloud_api_outputs" #@param {type:"string"}
max_audio_seconds = 600 #@param {type:"integer"}
max_requests = 30 #@param {type:"integer"}
max_total_payload_bytes = 40000000 #@param {type:"integer"}
max_estimated_cost_usd = 0.10 #@param {type:"number"}
#@markdown 送信する場合のみ、3つすべてを有効にする。無料枠内を保証しないことを確認してください。
execute = False #@param {type:"boolean"}
confirm_send_media = False #@param {type:"boolean"}
acknowledge_potential_cost = False #@param {type:"boolean"}
if not input_path.strip():
    raise ValueError("ローカルファイルパスを入力してください。")
if output_dir.startswith("/content/drive/") and execute and not Path("/content/drive/MyDrive").is_dir():
    raise ValueError("Driveに保存する場合は先に接続するか、/content内のローカル出力先を指定してください。")
run_card(Config(provider=provider,model=model,language=language,max_audio_seconds=max_audio_seconds,
                max_total_payload_bytes=max_total_payload_bytes,max_requests=max_requests,
                max_estimated_cost_usd=max_estimated_cost_usd,execute=execute,
                confirm_send_media=confirm_send_media,acknowledge_potential_cost=acknowledge_potential_cost),
         input_path,output_dir)
"""
n={"nbformat":4,"nbformat_minor":0,
   "metadata":{"colab":{"provenance":[],"private_outputs":True},"kernelspec":{"name":"python3","display_name":"Python 3"},"language_info":{"name":"python"}},
   "cells":[md("overview",overview),code("drive",drive),code("api","#@title ② ASR APIカード（編集不要）\n"+src+"\n"),code("execute",form)]}
p=root/"Cloudflare_Groq_ASR_API.ipynb"
p.write_text(json.dumps(n,ensure_ascii=False,indent=2)+"\n",encoding="utf8",newline="\n")
assert all(c.get("outputs",[])==[] for c in n["cells"])
print(p.name,p.stat().st_size)
