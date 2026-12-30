# Modern GPU QA record

## r2 release (historical)

- Exact candidate notebook SHA-256: `b09591f969d07d2d968b104fdd3dafea7633c1a3dcf42fcb95b827398686c1ee`
- Schema nbformat 4.5, unique cell IDs, no stored execution outputs.
- 31 original form fields (all values/options), 20 exact model preset registry entries, 7 embedded module files verified.
- ASR 7/7 · local I/O 14/14 · form 7/7 · runtime isolation 14/14 · independent integration 12/12 = **54/54**.
- Real local FFmpeg synthetic 65.25 s, contiguous clip timing; model/provider requests mocked. Verified bootstrap reload without importing torch in parent.
- Credential and output safety, no automatic CPU fallback, dependency routing, temporary environment cleanup, and missing Gemini key raw transcript preservation tested offline.
- Colab Tesla T4 (Python 3.13, CUDA 13): original preview failed at ensurepip. A temporary test patch with `--without-pip --system-site-packages`, inherited pip 26.2.2 and verified venv installation paths succeeded. Haas FP16 transcribed one 16.2 s synthetic Japanese audio file in 1.63 s; model preparation 28.20 s, processing stage 31 s total. Four outputs (plain TXT, timed TXT, SRT, JSON) were reported saved in Drive; encoder CUDAExecutionProvider / native decoder CPU. Exact rebuilt candidate SHA-256 above was fetched at commit `84b451bcdbb73fa31d2152bd0ccf11ac08696d19`, verified, and its setup and run cells executed in fresh Python subprocesses on the same T4 with the validated single-file configuration. Both Haas FP16 and Cohere Transcribe 2 completed, each producing four nonempty Drive outputs (Haas: 873/249/247/217 bytes; Cohere: 579/339/328/220 bytes for JSON/SRT/two TXT files). Both transcripts contained all four Japanese sentences of the synthetic sample. No paid API, no Gemini, no private audio processed. The original GPU/CPU notebook was archived byte-for-byte and its historical URL now serves the exact verified candidate; TPU unchanged. At r2 publication, other presets, real long-media, URL, and real Gemini were not end-to-end verified. See subsequent tests below.

Archived baseline GPU notebook `notebooks/archive/Whisper_Cohere_Unified_legacy_2026.12.29.ipynb` SHA-256 `4ced2f756a5442d72cc37d2f67540545cb8992cd1a1528a800045246a49ede0c`. TPU SHA-256 `5eb078a70a453a219f7b13efd3a9e6a6174c29051787d471ae93e7727658b218`.

## 2026-12-30 follow-up — exact r2 and temporary CUDA 13 Whisper fix

All runs below used a single 16.1535625 s synthetic Japanese speech file (four sentences), Tesla T4, Colab Python 3.13 / CUDA 13. Results do not establish general speed, accuracy, long-media support, or equivalence across GPUs. ASR + save time excludes environment and model preparation; VRAM is observed peak total GPU usage, not an algorithmic memory bound. No private audio or paid Gemini API was used.

| Preset | Execution scope | ASR + save | Peak GPU memory | Result |
| --- | --- | ---: | ---: | --- |
| Haas FP16 | r2 preview + exact r2 (above) | 1.63 s (preview) | not recorded | 4 outputs, all four sentences |
| Cohere 2 | exact r2 | see historical test above | not recorded | 4 outputs, all four sentences |
| Granite TurboCTC | exact r2 | 2.25 s | 1,107 MiB | 4 outputs, semantic match; model preparation 25.66 s |
| Cohere Nano | exact r2 | 2.35 s | 1,145 MiB | 4 outputs, four sentences matched; model preparation 19.36 s |
| Whisper Turbo | temporary CUDA12 sidecar monkey patch (not exact r3) | 1.03 s | 965 MiB | 4 outputs, four sentences |
| Whisper large-v3 | temporary patch | 2.42 s | 1,989 MiB | 4 outputs, four sentences |
| Kotoba Whisper v2.0 | temporary patch | 1.16 s | 923 MiB | 4 outputs; recognition errors: 精度→制度, 3時に会議→3時2回議, repeated ending |

Whisper Turbo first failed in the exact r2 path: `libcublas.so.12` was absent on CUDA 13. The temporary patch added only NVIDIA CUDA 12.8 runtime and cuBLAS libraries outside site-packages for Whisper GPU workers, not global packages or other backends. All three patched runs released GPU memory back to approximately 3 MiB. The above temporary-patch results must not be represented as exact-r3 notebook inference.

## r3 candidate — Gemini form + Whisper CUDA13 compatibility

- Exact GPU/compatibility alias notebook SHA-256: `f8d12f685470aa2cd5979c55cff67f17b1f049236069c1cd80a2039674f88b2a`. Embedded source bundle SHA-256: `d3f6a0e43909c539d4409313c29f70b16d12604b61086da3699de7afd74bd5ae`. QA-only source notebook commit `e5382c6f731ceb141ea3a5cd5b6d74504a08d3d6`.
- GPU/form/ASR/I/O/runtime/integration tests: ASR 7 + form 8 + I/O 14 + runtime 16 + independent integration 12 = **57/57**; additional independent QA, 320 routing cases and isolation checks, passed. Notebook schema, alias byte equality, 20 exact presets, 7 embedded modules, original defaults except intended Gemini choice and UI-only override, and no stored execution outputs checked. Real FFmpeg synthetic audio tests; model/provider and Gemini calls mocked.
- CUDA13 Linux x86_64 Whisper-only sidecar: NVIDIA `nvidia-cublas-cu12==12.8.4.1` (594,346,921 bytes) and `nvidia-cuda-runtime-cu12==12.8.90` (954,765 bytes) via `--require-hashes`; temporary private worker directory, not Python site-packages; child-only linker environment; all three native SONAME locations probed before recognition. Approx. 595 MB first wheel download (cached downloads may be reused). CUDA 12, CPU, Haas, Cohere, other groups retain their previous routes.
- Gemini UI: seven model choices, default `gemini-helium`, custom model ID override, default OFF; actual API credentials are not supplied in forms. Official model IDs and free/paid categories checked on 2026-12-30. Non-STOP or multiple/missing candidates fail closed; no partial Gemini output is saved, raw ASR result is preserved. Actual Gemini API was unverified at release; see the subsequent smoke test below.
- TPU form update follows the same Gemini UI. TPU notebook SHA-256 `d7a3c45b3c5fe8a99cadedce896063b126a6aa7a814f845c1b3dcd01b5ba8902`; notebook schema, compilation, mock entrypoint choices/override verified, **at release, no TPU physical inference verified** (see subsequent v5e-1 hardware QA below).
- Exact r3 candidate fetched from QA branch and notebook SHA/embedded bundle verified in Colab T4. **Whisper Turbo inference succeeded on the exact production candidate:** synthetic 16.1535625 s input, CUDA INT8_FP16, three native libraries verified, model preparation 11.27 s, ASR + save 0.92 s, total harness 48.56 s (cached), 955 MiB peak GPU memory (3 MiB before/after), one completed and zero failed, four output formats. Plain TXT/SRT/timed TXT hashes matched the temporary-patch run, with only minor punctuation differences relative to the reference. Do not generalize this short sample to all models.
- **Exact r3 Haas FP16 longer-file smoke:** 68.36399 s repeated synthetic fixture, 30 s batch setting, three source clips ending at 25.25 / 50.40 / 68.364 s, CUDAExecutionProvider encoder / native CPU decoder. Model preparation 30.38 s, ASR + save 1.40 s, total harness 62.48 s, peak GPU usage 3,263 MiB, after 3 MiB. Completed 1 / failed 0; TXT 867 B, timed TXT 957 B, JSON 842 B, SRT 965 B. All 16 sentences present, two instances of 精度→制度; approximate clip timestamps, not word alignment.
- **Exact r3 non-overwrite rerun:** completed 0 / skipped 1 / failed 0; SHA-256 and size of all four output files unchanged, 27.76 s total including dependency preparation, no model recognition; peak GPU usage 151 MiB and after 3 MiB. This is not a zero-install or zero-time claim.
- **Exact r3 Haas FP16 with VAD:** same 68.364 s repeated synthetic fixture, VAD enabled with 500 ms minimum silence, 16 phrase segments and all 16 sentences correctly recognized (minor punctuation commas; prior VAD-off homophone errors corrected). Cached model preparation 3.60 s, ASR + save 1.86 s, total harness 40.31 s, GPU peak 3,263 MiB, after 3 MiB; completed 1 / failed 0, all four outputs saved.
- **Vulkan availability:** on this T4 Colab runtime, `/usr/share/vulkan/icd.d/` had no ICD files and `vulkaninfo` was absent. No installation or GGUF Vulkan inference was attempted; all five Vulkan presets remain unverified on this Colab environment. Previous direct CPU worker smoke tests are distinct.
- **Exact r3 Kitsune P-0.3B:** 16.15356 s synthetic sample, CUDA float32, preparation 11.73 s, ASR + save 0.87 s, total harness 42.96 s, peak GPU usage 1,391 MiB / after 3 MiB. Completed 1 / failed 0 with all four outputs. Coarse clip timing (7.8 s boundary), errors at the boundary (明日→した) and spurious trailing「あっ。」plus punctuation differences; throughput smoke is not an accuracy guarantee. CC BY-NC 4.0 noncommercial model.
- **Exact r3 Parakeet ja known failure on this Colab Python 3.13 runtime:** the inner isolated NeMo venv failed in `python3.13 -m ensurepip --upgrade --default-pip` (exit 1), before loading or recognizing audio. Completed 0 / failed 1, zero output, peak GPU usage 151 MiB / after 3 MiB. NeMo/Parakeet inference remains unverified; no fix claimed by r3. This differs from the outer launcher venv, which already uses the inherited-pip workaround.
- **Scope:** exact candidate Whisper Turbo short-file, Haas FP16 multi-clip/VAD/non-overwrite, and Kitsune P-0.3B processing are verified on T4, with the above accuracy and initialization caveats. Other model results in the r2/temporary-patch table are retained as their own evidence. At publication, TPU physical inference, real long private audio and URL ingestion were unverified. See subsequent Gemini and TPU hardware QA sections below.

Run the tests from the repository root after installing `tests/modern/requirements-test.txt` into a test environment and making FFmpeg and git available. `PYTHONPATH=src` is needed for runtime tests; independent integration accepts the candidate, source and baseline paths explicitly. No network or real ASR is needed by these suites.


## Post-release Gemini API smoke (2026-12-30)

Exact r3 GPU notebook SHA-256 `f8d12f685470aa2cd5979c55cff67f17b1f049236069c1cd80a2039674f88b2a`; existing T4 runtime and the same 16.1535625 s synthetic Japanese speech fixture. The credential was supplied through masked input for one test session only. No credentials, private audio, billing identifiers, or user data are included here. AI Studio indicated free tier. No billing settings were changed.

| Model / scope | Result |
| --- | --- |
| Gemini Helium official REST model lookup | HTTP 200; `generateContent` supported |
| Gemini Helium official minimal generation | HTTP 503 `UNAVAILABLE` (high demand); generation not verified |
| Gemini Helium exact r3 launcher / summary | ASR completed 1, failed 0; Gemini failed 1; four raw outputs retained, no partial Gemini output |
| Gemini 3.8 Flash exact r3 launcher / Japanese summary | completed 1, failed 0, Gemini failed 0; four raw outputs plus one saved summary; 48.53 s total including isolated setup |
| Gemini 3.8 Flash exact r3 launcher / subtitle translation, first attempt | ASR completed 1, failed 0; Gemini failed 1; four raw outputs retained, no translation file; specific failure reason was not exposed by the sanitized launcher |
| Gemini 3.8 Flash direct exact r3 `run_gemini` / translation | Same previously generated synthetic SRT reconstructed as ASR result; `google-genai==3.12.0`, official API; English translation saved (331 B), all four cue indices and timestamps exactly matched original |
| Gemini 3.8 Flash direct exact r3 `run_gemini` / custom | Exact same function/SDK and synthetic transcript; saved a date/location summary (133 B); no raw data overwritten |

These are limited live calls, not a general performance or availability guarantee. Summary is end-to-end in the launcher; translation and custom success are direct postprocessing-function tests rather than a fresh full pipeline. Other Gemini models and long private recordings are untested. TPU hardware inference is covered separately below. No model is selected automatically on failure. Gemini remains OFF by default. The r3 release's original QA asset is an immutable pre-smoke snapshot; this section records subsequent evidence.


## Post-release TPU v5e-1 hardware QA (2026-12-30)

**Scope:** exact released TPU notebook from commit `bbd8ced77aacde90e82888eb7615fb75e9992159` ([r3 release](https://github.com/Taichi2005/koeflux-asr/releases/tag/modern-gpu-2026.12.30-r3)), SHA-256 `d7a3c45b3c5fe8a99cadedce896063b126a6aa7a814f845c1b3dcd01b5ba8902` verified against the downloaded bytes. The active Colab v5e-1 allocation was reused; exact notebook setup and runner cells 2, 3, 4, 6, 7, 8, 9, and form cell 10 were executed using isolated temporary input/output paths and all-output format. No notebook code or published asset was changed. No private media, Drive, or Gemini was used for this TPU test.

- Google Compute Engine Colab v5e-1, 47.05 GB host RAM, 225.33 GB disk; Python 3.13, torch 2.14.1+cpu (package label), torch-tpu 0.2.0, libtpu 0.0.50, Transformers 5.27.1. Native BF16 tensor probe and device checks confirmed single `tpu:0`; no CPU/GPU model inference fallback. Host feature extraction, token decoding and orchestration may use CPU.
- Reference synthesized with gTTS 2.5.4: 13.248 s MP3 (105,984 bytes), four sentences: 明日の会議は午前十時から始まります。資料を三部用意してください。沖縄では今日も晴れています。午後は図書館で勉強する予定です。

| Preset | Model prep (s) | ASR + save (s) | Normalized CER | Result |
| --- | ---: | ---: | ---: | --- |
| granite-turboctc-tpu | 19.76 | 3.94 | 0.00% | 1 completed, 0 failed, 4 outputs |
| kitsune-p0.3b-tpu | 10.70 | 6.23 | 1.69% | 1 completed, 0 failed, 4 outputs |
| kitsune-p0.1b-tpu | 6.64 | 0.50 | 1.69% | 1 completed, 0 failed, 4 outputs |
| kitsune-p0.05b-tpu | 5.24 | 0.27 | 8.47% | 1 completed, 0 failed, 4 outputs |
| whisper-large-v3-turbo-tpu | 22.07 | 8.86 | 0.00% | 1 completed, 0 failed, 4 outputs |
| whisper-large-v3-tpu | 39.36 | 3.21 | 0.00% | 1 completed, 0 failed, 4 outputs |
| cohere2-tpu | 56.42 | 11.02 | 0.00% | 1 completed, 0 failed, 4 outputs |

CER normalizes punctuation, whitespace and equivalent numeric spellings (十時→10時, 三部→3部). P-0.3B inserted お before 沖縄; P-0.1B omitted 沖; P-0.05B had several omissions. Cohere emitted a limited Flash Attention support warning (head dimension 160), and Whisper emitted deprecated generation configuration warnings; all completed on TPU. Initial compile/cache/order effects and varying clip shapes mean these are not steady-state throughput rankings or a general accuracy benchmark.

| Granite repeated synthetic WAV | Clips | Preparation | ASR + save | Total measured wall | Normalized CER |
| --- | ---: | ---: | ---: | ---: | ---: |
| 66.240 s (5 repeats; 20 sentences) | 3 | 3.76 s | 9.66 s | 13.80 s | 0% |
| 304.704 s (23 repeats; 92 sentences) | 12 | not separately reported | 21.48 s | 25.52 s | 0% |

The 304.704 s run achieved approximately 14.2× realtime for ASR + save. Linear extrapolation to 90 minutes is approximately 381 s (6 min 21 s), excluding initial preparation; **not a measured lecture result**. Repeated synthetic speech, model caching, input/clip shapes, recording quality and compilation can affect actual throughput.

All 36 local outputs across the nine runs (7 short + 2 long) were nonempty; tested SRT sequence/order and final timestamp against duration, JSON reported `device: tpu:0`, `accelerator: TPU`, `precision: bfloat16`, `timestamp_kind: coarse_clip` and the recorded runner revisions. A no-overwrite rerun completed 0, skipped 1, failed 0, with SHA-256 equality of all four existing files. Coarse clip timestamps are not word alignment. v6e-1, real lecture or long recordings, TPU Drive/URL input and TPU Gemini end-to-end remain untested. The original release QA asset remains a historical snapshot.
