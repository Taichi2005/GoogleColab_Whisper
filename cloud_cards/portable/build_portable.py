import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
def markdown(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(keepends=True)}
def code(s):
    return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":s.strip().splitlines(keepends=True)}
cells=[
markdown("""
# KoeFlux ASR | Portable Jupyter Edition
**ModelScope · Databricks · Saturn Cloud · Paperspace · Lightning AI**

Google Colab以外のJupyter環境用カード。共有KoeFluxコアを使い、許可されたローカル音声・動画をGPUで文字起こしします。ここで挙げるサービスは互換候補で、実際の各サービス実機で未検証です。無料GPUの提供条件や空きは変動します。

**準備**
1. 各サービスでGPU環境と非公開のストレージを手動で起動・指定します。
2. [サービス別ガイド](../docs/COMPATIBILITY.md) の手順でKoeFluxリポジトリを取得し、共有コアの依存関係を導入します。Python 3.11以上が必要です。ノートブックからの自動インストールは行いません。
3. 音声を自分の非公開フォルダに手動で置き、下の設定を変更します。URL、サービス認証情報、公開ストレージを入力しないでください。
4. CUDA事前検査を通過した場合のみ、コアへ処理を渡します。GPU非対応環境は停止し、CPUには切り替えません。モデル重みは初回にコアが取得する場合があります。
"""),
code("""
# 1 / 設定：必ず自分の環境のパスを指定
provider = 'local'       # local, modelscope, databricks, saturn, paperspace, lightning
private_root = ''        # 例: /workspace/private-koeflux（実在する自分専用フォルダ）
audio_relpath = ''       # 例: input_audio/meeting.wav（private_rootからの相対パス）
output_relpath = 'output_transcripts'
model_preset = 'haas-ja-v1.5'  # granite-turboctc, whisper-large-v3-turbo, cohere2 も選択可
language = 'ja'
device_index = 0
run_confirmed = False   # 設定とサービスの利用条件を確認し、処理開始時だけ True
show_transcript = False # 共有された画面やノートに本文を表示しない既定値
"""),
code("""
# 2 / ローカルパス・CUDA・共有コアの事前検査
from pathlib import Path
import json
import uuid

PROFILES = {
    'local': {'label': 'Local Jupyter', 'root_example': '~/private-koeflux'},
    'modelscope': {'label': 'ModelScope Notebook', 'root_example': '/workspace/private-koeflux'},
    'databricks': {'label': 'Databricks AI Runtime', 'root_example': '/Volumes/<catalog>/<schema>/<volume>/private-koeflux'},
    'saturn': {'label': 'Saturn Cloud Jupyter', 'root_example': '~/private-koeflux'},
    'paperspace': {'label': 'Paperspace Gradient', 'root_example': '/storage/private-koeflux'},
    'lightning': {'label': 'Lightning AI Studio', 'root_example': '~/private-koeflux'},
}
ALLOWED_MODELS = {'haas-ja-v1.5', 'granite-turboctc', 'whisper-large-v3-turbo', 'cohere2'}
AUDIO_EXTENSIONS = {'.wav','.mp3','.flac','.m4a','.aac','.ogg','.opus','.wma','.aiff','.mp4','.mkv','.mov','.webm','.avi'}
MIN_CUDA_CAPABILITY = (7, 5)

def resolve_private_path(root, relative, *, must_exist):
    if not isinstance(relative, str) or not relative.strip() or '://' in relative:
        raise ValueError('ローカル相対パスを指定してください（URL不可）。')
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('private_root 内の相対パスのみ使用できます。')
    result = (root / p).resolve(strict=must_exist)
    if not result.is_relative_to(root):
        raise ValueError('private_root 外へのアクセスは許可しません。')
    return result

def validate_config(provider, private_root, audio_relpath, output_relpath, model_preset, language, device_index):
    if provider not in PROFILES:
        raise ValueError('未対応providerです。')
    if model_preset not in ALLOWED_MODELS:
        raise ValueError('このカードで選択可能な GPU プリセットを指定してください。')
    if language != 'ja':
        raise ValueError('このカードは日本語設定（ja）専用です。')
    if type(device_index) is not int or device_index < 0:
        raise ValueError('device_index は0以上の整数にしてください。')
    if not isinstance(private_root, str) or not private_root.strip() or '://' in private_root:
        raise ValueError('実在する非公開ローカルフォルダの絶対パスを指定してください。')
    base = Path(private_root).expanduser()
    if not base.is_absolute():
        raise ValueError('private_root は絶対パスで指定してください。')
    root = base.resolve(strict=True)
    if not root.is_dir() or root == Path(root.anchor):
        raise ValueError('専用の非公開フォルダを指定してください。')
    source = resolve_private_path(root, audio_relpath, must_exist=True)
    if not source.is_file() or source.stat().st_size <= 0 or source.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ValueError('対応する空ではない音声・動画ファイルを指定してください。')
    output = resolve_private_path(root, output_relpath, must_exist=False)
    if output == root or output == source or source.is_relative_to(output):
        raise ValueError('入力元を含まない専用の出力フォルダを指定してください。')
    if output.exists() and not output.is_dir():
        raise ValueError('出力先はフォルダである必要があります。')
    return root, source, output

def preflight_cuda(index, *, torch_module=None):
    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError as exc:
            raise RuntimeError('PyTorch CUDA依存関係を導入してください。') from exc
    cuda = torch_module.cuda
    if not cuda.is_available():
        raise RuntimeError('CUDA GPUが見つかりません。CPUへ切り替えません。')
    if index >= cuda.device_count():
        raise RuntimeError('device_index に対応するCUDA GPUがありません。')
    capability = tuple(cuda.get_device_capability(index))
    name = cuda.get_device_name(index)
    if capability < MIN_CUDA_CAPABILITY:
        raise RuntimeError(f'未対応のGPU: {name} CC{capability[0]}.{capability[1]}。'
                           'このカードの保守的対応範囲はCC7.5以上です。M4000等を拒否し、CPUへ切り替えません。')
    device = f'cuda:{index}'
    try:
        with torch_module.no_grad():
            probe = torch_module.ones((2, 2), device=device, dtype=torch_module.float16)
            result = probe @ probe
            cuda.synchronize(index)
            if not result.is_cuda or result.device.index != index:
                raise RuntimeError('CUDA演算の実行位置が不正です。')
            if result.detach().cpu().tolist() != [[2.0, 2.0], [2.0, 2.0]]:
                raise RuntimeError('CUDA演算結果が不正です。')
    except Exception as exc:
        raise RuntimeError('CUDA事前演算に失敗しました。CPUへ切り替えません。') from exc
    return {'name': name, 'compute_capability': list(capability), 'device': device}

def run_portable(provider, private_root, audio_relpath, output_relpath, model_preset, language, device_index,
                 *, run_confirmed, torch_module=None, transcribe_fn=None):
    if run_confirmed is not True:
        raise RuntimeError('設定確認後、run_confirmed を True に変更してください。')
    root, source, output = validate_config(provider, private_root, audio_relpath, output_relpath,
                                          model_preset, language, device_index)
    gpu = preflight_cuda(device_index, torch_module=torch_module)
    if transcribe_fn is None:
        try:
            from koeflux_cloud.core import transcribe_file
        except ImportError as exc:
            raise RuntimeError('共有 koeflux_cloud を導入後、カーネルを再起動してください。') from exc
        transcribe_fn = transcribe_file
    # 毎回専用ディレクトリを作成し、以前の成果物を上書きしない
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not output.resolve(strict=True).is_relative_to(root):
        raise RuntimeError('出力先がprivate_root外を参照しています。')
    dest = output / f'run_{uuid.uuid4().hex[:12]}'
    dest.mkdir(mode=0o700, exist_ok=False)
    result = transcribe_fn(source, dest, model_preset=model_preset, language=language, device_index=device_index)
    if not isinstance(result, dict):
        raise TypeError('共有コアが辞書を返しませんでした。')
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return {'provider': PROFILES[provider]['label'], 'gpu': gpu, 'output_dir': str(dest), 'result': result}
"""),
code("""
# 3 / 明示的に実行。本文は既定ではノートブックに表示しない
run_result = run_portable(provider, private_root, audio_relpath, output_relpath, model_preset, language,
                          device_index, run_confirmed=run_confirmed)
print('完了 / Complete:', run_result['provider'], run_result['gpu'])
print('出力先:', run_result['output_dir'])
if show_transcript is True:
    print(run_result['result'].get('text',''))
"""),
markdown("""
## 終了・保存
生成ファイルを非公開の保存先からダウンロードしてください。必要に応じてバックアップした後、サービスのGPUセッションを自分で停止します。モデル取得や処理能力は供給・契約条件に依存します。本カードはサービスの登録、GPU予約、課金、公開、認証情報の設定を自動実行しません。
""")
]
for i,cell in enumerate(cells):
    cell["id"] = f"koeflux-portable-{i}"
doc={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"},"koeflux":{"edition":"portable","provider_profiles":["modelscope","databricks","saturn","paperspace","lightning","local"],"validation":"static and mock only; no provider runtime tested"}},"nbformat":4,"nbformat_minor":5}
out=ROOT/"notebooks"/"KoeFlux_ASR_Portable.ipynb"
out.write_text(json.dumps(doc,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
print(out)
