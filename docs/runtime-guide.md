# KoeFlux ASR | ランタイム & モデル選択ガイド
更新: 2026-12-29 · TPU既定モデル変更（r2）

[GPU版をColabで開く](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/Whisper_Cohere_Unified.ipynb) · [TPU版をColabで開く](https://colab.research.google.com/github/Taichi2005/koeflux-asr/blob/main/notebooks/KoeFlux_ASR_TPU.ipynb)

## 無料枠の選び方

日本語の書き起こしをすぐ始めるならT4＋Haas FP16を推奨します。v5e-1 TPUは演算能力が高く、ネイティブTorchTPUでモデル比較をしたい方の選択肢です。

| 比較項目 | Tesla T4 GPU | TPU v5e-1 |
| :--- | :--- | :--- |
| 16ビット理論演算性能 | FP16 65 TFLOPS | BF16 197 TFLOPS |
| メモリ | 16 GB GDDR6 | 16 GiB HBM |
| メモリ帯域幅（公称） | 約320 GB/s | 800 GB/s |
| ランタイム | CUDA / ONNX Runtime / CTranslate2 等 | TorchTPU / BF16 |
| KoeFlux での実機検証 | Haas FP16 と Cohere 2 の前版を確認済み | TPUの割当不可、モデル推論未確認 |
| 無料枠でのおすすめ | **まずはこちら** | **実験・比較に** |

理論演算性能は約3.0倍、帯域幅は約2.5倍ですが、FP16とBF16のピーク値の比較にすぎません。モデル、バッチ、入出力、コンパイルやデコードにより実際の速度は変わります。Colabの無料・有料枠とも割当は空き状況に依存し、無料枠での利用を保証するものではありません。

| 目的 | T4 GPU版 | v5e-1 TPU版 |
| :--- | :--- | :--- |
| まず使う・バランス | **`haas-ja-v1.5`** (FP16、既定) | **`granite-turboctc-tpu`** (BF16、既定・プレビュー) |
| 日本語精度を重視 | `haas-ja-v1.5` | `cohere2-tpu` / `whisper-large-v3-tpu`（比較候補） |
| 短時間で大量処理する候補 | `granite-turboctc` / `whisper-large-v3-turbo` | `granite-turboctc-tpu`（実測前の候補） |
| 詳細なタイムスタンプ | `cohere2` | TPU版はクリップ境界単位 |

T4のHaas ONNX FP16は、エンコーダーをCUDAで実行し、公式NumPyデコーダーをCPUで処理します。T4上の前版実測では同じ16.15秒の合成日本語音声でHaasが0.78秒、Cohereが2.94秒（認識・保存、モデル準備除外）。これは短い1音源の確認で、他モデルや長時間音声の順位ではありません。Granite TurboCTCは470Mの非自己回帰CTCで並列処理の有力候補のため、TPU版の既定値に採用しました。言語は自動認識します。KoeFluxでのT4/TPU実測速度は未確認で、最速・最高精度を保証しません。Whisper Turboも選択可能です。

**初期設定:** GPU/CPU版を含むGPU向け12本は `accelerator: GPU` / `gpuType: T4`。TPU専用版は `accelerator: TPU` で、v5e-1を推奨するものの機種固定は確認されていません。有料枠ではH100・G4・A100・L4やv6e-1を手動選択できます（利用可否はプラン・空き状況による。全機種・全モデルの実機検証は未実施）。

出典：[NVIDIA T4公式仕様](https://www.nvidia.com/ja-jp/data-center/tesla-t4/) · [Google TPU公式仕様](https://docs.cloud.google.com/compute/docs/tpus/tpu-machines) · [Colab公式FAQ](https://research.google.com/colaboratory/faq.html?hl=ja) · [Haas ONNXモデルカード](https://huggingface.co/third-intelligence/Haas-ja-v1.5-ONNX) · [Granite公式モデルカード](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)

## 推奨設定

- GPU版: T4、`model_preset = "haas-ja-v1.5"`、`precision = "float16"`、`language = "ja"`。
- TPU版: v5e-1、`model_preset = "granite-turboctc-tpu"`、`precision = "auto"`（BF16）、`language = "ja"`。実機演算チェックが成功してからDriveを接続します。
- TPU枠が割り当てられない場合、CPUへ接続せずGPU版に戻る方法を推奨します。

**English:** T4 + Haas ONNX FP16 is the practical Japanese-first recommendation based on a prior T4 smoke test. The v5e-1 TPU has higher theoretical BF16 throughput, but the TPU edition is experimental and actual hardware inference is unverified. Granite TurboCTC is now the TPU default for its compact non-autoregressive CTC architecture, not a measured winner.

[Repository / full documentation](https://github.com/Taichi2005/koeflux-asr) · [GPU release](https://github.com/Taichi2005/koeflux-asr/releases/tag/koeflux-2026.12.29) · [TPU release](https://github.com/Taichi2005/koeflux-asr/releases/tag/koeflux-tpu-2026.12.29-r2)
