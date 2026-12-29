# Cloud Cards · QA summary

Date: 2026-12-29 (JST)
Base Colab commit: 9844e918264784de582ad7886c2c0800dd46acd7

| Suite | Passed | Skipped |
|---|---:|---:|
| Shared CUDA core | 7 | 0 |
| Kaggle notebook | 6 | 0 |
| Modal CLI | 13 | 0 |
| ZeroGPU core | 9 | 0 |
| Cloudflare/Groq API | 8 | 0 |
| Portable Jupyter | 6 | 1 |
| **Total** | **49** | **1** |

All six offline test suites completed against the integrated source tree. All three new notebook schemas and all Python source files compiled. The symlink test was skipped because the Windows user-mode environment denied symlink creation. Actual local FFmpeg decoding and synthetic waveform validation passed; ZeroGPU's real Gradio UI construction also passed with mocked GPU/model loading in a separate test.

**No actual provider GPU jobs were launched or tested. No audio was sent to external ASR APIs, and no account signup, payment configuration, Space creation, or cloud deployment was carried out.** This is code-level validation, not a claim about real device performance, service eligibility, quota or price.

The two existing Colab notebook SHA-256 checksums are unchanged:
- GPU/CPU: 4ced2f756a5442d72cc37d2f67540545cb8992cd1a1528a800045246a49ede0c
- TPU: 5eb078a70a453a219f7b13efd3a9e6a6174c29051787d471ae93e7727658b218

Use `python validate_cards.py` (FFmpeg and requirements-dev.txt needed).
