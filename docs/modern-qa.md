# Modern GPU QA record

- Exact candidate notebook SHA-256: `c75cdb6873b8c3fc5532907ad06861beaf56bc1d3f8ea217e9da0ef73b338b7c`
- Schema nbformat 4.5, unique cell IDs, no stored execution outputs.
- 31 original form fields (all values/options), 20 exact model preset registry entries, 7 embedded module files verified.
- ASR 7/7 · local I/O 14/14 · form 7/7 · runtime isolation 13/13 · independent integration 12/12 = **53/53**.
- Real local FFmpeg synthetic 65.25 s, contiguous clip timing; model/provider requests mocked. Verified bootstrap reload without importing torch in parent.
- Credential and output safety, no automatic CPU fallback, dependency routing, temporary environment cleanup, and missing Gemini key raw transcript preservation tested offline.
- Actual Colab GPU model inference **not yet confirmed**. The exact candidate opened successfully in Google Colab with the T4 runtime selected; single-file and output-directory form controls worked. Free T4 runtime allocation was requested and was still pending at the time of this record; inference, Drive processing, and model downloads were not executed. The existing GPU/CPU notebook and TPU edition have not been replaced.

Baseline GPU notebook SHA-256 `4ced2f756a5442d72cc37d2f67540545cb8992cd1a1528a800045246a49ede0c`. TPU SHA-256 `5eb078a70a453a219f7b13efd3a9e6a6174c29051787d471ae93e7727658b218`.

Run the tests from the repository root after installing `tests/modern/requirements-test.txt` into a test environment and making FFmpeg and git available. `PYTHONPATH=src` is needed for runtime tests; independent integration accepts the candidate, source and baseline paths explicitly. No network or real ASR is needed by these suites.
