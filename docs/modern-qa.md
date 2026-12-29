# Modern GPU QA record

- Exact candidate notebook SHA-256: `b09591f969d07d2d968b104fdd3dafea7633c1a3dcf42fcb95b827398686c1ee`
- Schema nbformat 4.5, unique cell IDs, no stored execution outputs.
- 31 original form fields (all values/options), 20 exact model preset registry entries, 7 embedded module files verified.
- ASR 7/7 · local I/O 14/14 · form 7/7 · runtime isolation 14/14 · independent integration 12/12 = **54/54**.
- Real local FFmpeg synthetic 65.25 s, contiguous clip timing; model/provider requests mocked. Verified bootstrap reload without importing torch in parent.
- Credential and output safety, no automatic CPU fallback, dependency routing, temporary environment cleanup, and missing Gemini key raw transcript preservation tested offline.
- Colab Tesla T4 (Python 3.13, CUDA 13): original preview failed at ensurepip. A temporary test patch with `--without-pip --system-site-packages`, inherited pip 26.2.2 and verified venv installation paths succeeded. Haas FP16 transcribed one 16.2 s synthetic Japanese audio file in 1.63 s; model preparation 28.20 s, processing stage 31 s total. Four outputs (plain TXT, timed TXT, SRT, JSON) were reported saved in Drive; encoder CUDAExecutionProvider / native decoder CPU. Exact rebuilt candidate and model switching are still awaiting validation. The existing GPU/CPU notebook and TPU edition have not been replaced.

Baseline GPU notebook SHA-256 `4ced2f756a5442d72cc37d2f67540545cb8992cd1a1528a800045246a49ede0c`. TPU SHA-256 `5eb078a70a453a219f7b13efd3a9e6a6174c29051787d471ae93e7727658b218`.

Run the tests from the repository root after installing `tests/modern/requirements-test.txt` into a test environment and making FFmpeg and git available. `PYTHONPATH=src` is needed for runtime tests; independent integration accepts the candidate, source and baseline paths explicitly. No network or real ASR is needed by these suites.
