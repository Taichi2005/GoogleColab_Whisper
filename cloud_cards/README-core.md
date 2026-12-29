# KoeFlux cloud shared core

## Contract

```python
from koeflux_cloud.core import transcribe_file
result = transcribe_file("input.wav", "./outputs",
    model_preset="haas-ja-v1.5", language="ja", device_index=0)
print(result["text"])
print(result["output_files"])
```

The source directory containing the koeflux_cloud package must be on PYTHONPATH. No packages are installed, upgraded or uninstalled by this core. Only local, regular audio/video files with supported extensions, with no URLs or playlists, are accepted. FFmpeg demuxer/protocol allowlists restrict accesses to file and pipe. Maximum actual decoded audio is 60 minutes per file (source sample count, not container duration). For host upload/batch limits, wrappers can implement stricter preflights. All four models are GPU-required; Haas uses its native NumPy CPU decoder but the ONNX encoder is explicitly CUDA, no CPU encoder fallback.

## Runtime dependencies

- Python 3.11+, FFmpeg, git.
- Existing supported driver and CUDA-enabled PyTorch >=2.6, T4/SM 7.5 or newer. Device ordinal is local logical CUDA index relative to CUDA_VISIBLE_DEVICES. A real FP16 matmul confirms the chosen device. This core never changes CUDA_VISIBLE_DEVICES.
- Install requirements-common.txt in the worker.
- Haas FP16 only: requirements-haas-cu12.txt if torch.version.cuda major 12 or requirements-haas-cu13.txt if major 13. Never install both, and do not coexist with the CPU package onnxruntime (they share import files). Explicit ORT CUDA provider device_id is validated against actual options.
- Other models: requirements-transformers.txt; matched TorchAudio to the worker's PyTorch build additionally required for Granite.
- All inference is FP16 model weights on supported CUDA GPU, with any model-required FP32 operations as applicable. Model family pinned revision, Transformers 5.27.1 for non-Haas and official runner commit e8764a8b01a3db66b1260eb43b424c3a3536828a for Haas.
- Do not fork a process once CUDA is initialized; start fresh processes for isolated GPUs. One selected model cached per logical GPU in each process; same preset reused until another selection replaces it. Independent GPU locks serialize only same-GPU calls.

## Presets

- haas-ja-v1.5 (default; official FP16 ONNX; ja only)
- granite-turboctc (IBM multilingual CTC; ja/auto/en/fr/de/es/pt/it; model determines language)
- whisper-large-v3-turbo (OpenAI native Transformers; auto or two-letter language code)
- cohere2 (Cohere 2.0; ja/auto/en/fr/de/it/es/pt/el/nl/pl/zh/ko/vi/ar; verbatim)

The portable core does not perform word-level alignment. All output timings are labeled coarse_clip and reflect the actual source segment boundaries (quiet point cuts, no overlaps or lost samples). For very small source chunks, inference pads audio but source timings do not change.

## Safe outputs

Output directory contains a new exclusive random-named subdirectory for each run, so duplicate source names and concurrent jobs never overwrite results. The four files are UTF-8 TXT, timed TXT, SRT and metadata JSON. Output names are safe Unicode basenames. Use returned paths to collect individual artifacts, not assumption about direct output_dir children.

Return value is JSON-compatible:
- text (full transcript), segments (list of start/end seconds/text), duration_seconds.
- source_name, processed_at_utc, requested_language, language (None if automatic/not reported), model_preset, model_id, model_revision, runner_revision, precision, provider.
- device (cuda:N), device_index, timestamp_kind (coarse_clip), warnings.
- output_files and outputs (same mapping: txt, timed_txt, srt, json; absolute file paths).

## Offline cache

Set KOEFLUX_CACHE_DIR to a dedicated persistent directory; default ~/.cache/koeflux_cloud. It contains:
- hf/: Hugging Face pinned snapshot cache including blobs and symlinks.
- runners/<Haas runner commit>/: a **bare Git repository** (HEAD, objects, refs directly inside; no .git subdirectory expected).
- models/<model revision>/Haas-ja-v1.5-fp16/: eight colocated ONNX external-data and native decoder/frontend/tokenizer files.

Populate the full cache online once, then retain the whole directory. HF_HUB_OFFLINE=1 restricts model snapshots to cache, and refuses to fetch missing runner source. Supplied cache should be trusted, not an arbitrary untrusted third-party archive; HF cache integrity derives from pinned revision and trusted cache blobs. The materialized ONNX files are checked for real file locations and exact sizes against the HF snapshot, not independently rehashed every invocation. Haas executes only tracked files from git archive of exact revision into fresh private temp directory, never editable worktree/untracked Python or cached bytecode. Source checkouts and weights are not uploaded.

## Verification

Seven offline tests passed: actual FFmpeg decoded synthetic 35s WAV and preserved every 16 kHz sample; correct original intervals and four outputs, duplicate and dual-device no-overwrite; per-device cache eviction; mocked ORT device ordinal 1 verified and wrong ordinal 0 rejected; duration cap fails without partial outputs; real Git archive ignores modified tracked worktree and injected untracked file; language/preset/path/device validation. This is not an end-to-end GPU real-model smoke test; cloud-runtime deployment is unverified.
