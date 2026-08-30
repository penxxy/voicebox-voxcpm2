# Voicebox Extended

Voicebox Extended is an unofficial, one-time community contribution based on Voicebox 0.5.0. It lets Windows users run VoxCPM2, IndexTTS 2.5, dots.tts SOAR, and Seed-VC V2 inside the existing Voicebox interface without building the Python, Rust, and CUDA components themselves.

## Supported configuration

- Windows 10 or 11, x64
- NVIDIA GPU with a working driver
- The matching CUDA backend from this repository's GitHub Release
- Model weights downloaded from the models' official Hugging Face repositories on first use

The three added TTS engines and Seed-VC conversion are intentionally blocked when CUDA is unavailable. Other Voicebox engines retain their upstream behavior, but this build is tested only on the Windows NVIDIA configuration above.

## Compatibility with official Voicebox

Voicebox Extended uses port `17593` and an isolated GPU backend directory. It shares upstream Voicebox user data in `%APPDATA%\\sh.voicebox.app`, so existing profiles, samples, history, backend settings, and the default model cache remain available.

The internal application identifier remains `io.github.penxxy.voicebox-voxcpm2` for backward compatibility with the earlier community build. This is intentional: changing it would make existing users download the multi-gigabyte CUDA backend again. The public product and repository name are now `Voicebox Extended` and `voicebox-extended`.

The in-app CUDA downloader is pinned to `penxxy/voicebox-extended`. If this repository is moved, update `GITHUB_RELEASES_URL` in `backend/services/cuda.py` before building.

## Added capabilities

- VoxCPM2 voice cloning, voice design, and delivery instructions
- IndexTTS 2.5 voice cloning with text-guided emotion control
- dots.tts SOAR multilingual zero-shot voice cloning
- Seed-VC V2 voice conversion for uploaded, captured, or generated audio
- timbre-only and timbre-plus-expression conversion modes
- quality presets, progress, cancellation, playback, and conversion history
- integration with Voicebox profiles, samples, history, settings, and model management

## Maintenance policy

This is not a maintained downstream distribution. Desktop auto-update is disabled so an incompatible official release cannot silently replace it. Future Voicebox or model changes may require a new integration.

Issues that reproduce in unmodified Voicebox belong upstream. Integration-specific issues may be documented here, but there is no guaranteed response or release schedule.

## Safety and consent

Only clone voices you own or have explicit permission to use. Generated audio may require disclosure or labeling under the rules that apply in your region. Keep Voicebox's `RESPONSIBLE_USE.md` guidance in mind when publishing output.

## Attribution

- Voicebox: Copyright Jamie Pine and contributors, MIT License
- VoxCPM / VoxCPM2: Copyright OpenBMB contributors, Apache License 2.0
- IndexTTS 2.5 weights: bilibili Model Use License Agreement
- dots.tts SOAR: Copyright dots-studio contributors, Apache License 2.0
- Seed-VC V2: Copyright Plachtaa and contributors, GNU GPL v3.0

See `THIRD_PARTY_NOTICES.md` and the original license files for details.
