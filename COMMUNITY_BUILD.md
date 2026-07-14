# voicebox-voxcpm2

This repository is a one-time community contribution based on Voicebox 0.5.0.
Its purpose is to let Windows users try VoxCPM2 inside the existing Voicebox UI
without building Python, Rust, and CUDA components themselves.

## Supported configuration

- Windows 10 or 11, x64
- NVIDIA GPU with a working driver
- CUDA backend distributed with the matching GitHub Release
- VoxCPM2 model weights downloaded from `openbmb/VoxCPM2` on first use

VoxCPM2 is intentionally blocked when CUDA is unavailable. Other Voicebox
engines retain their upstream behavior, but this community release is tested
only on the Windows NVIDIA configuration above.

The app uses its own application identifier, installation directory, runtime
directory, and local backend port (`17593`). It shares upstream Voicebox user
data in `%APPDATA%\\sh.voicebox.app`, so existing profiles, samples, history,
backend settings, and the default model cache stay available. GPU backend
binaries and backend-selection state remain isolated from upstream Voicebox,
which continues to use port `17493`.

The in-app CUDA downloader is pinned to
`penxxy/voicebox-voxcpm2`. Publish the release under that exact
repository name, or update `GITHUB_RELEASES_URL` in `backend/services/cuda.py`
before building.

## Added capabilities

- VoxCPM2 as a Voicebox generation engine
- voice cloning from a reference recording and transcript
- high-similarity cloning when a transcript is supplied
- natural-language delivery instructions for cloned voices
- text-only voice design profiles
- the 30 language codes published for VoxCPM2
- shared Voicebox profiles, history, settings, and default model cache
- isolated application runtime and GPU backend directories

## Maintenance policy

This is not a maintained downstream distribution. It disables desktop
auto-update so it cannot silently replace itself with an incompatible official
release. Future Voicebox or VoxCPM2 changes may require a new integration.

Issues that reproduce in unmodified Voicebox belong upstream. Issues specific
to this integration may be documented here, but there is no guaranteed response
or release schedule.

## Safety and consent

Only clone voices you own or have explicit permission to use. Generated audio
may require disclosure or labeling under the rules that apply in your region.
Keep Voicebox's `RESPONSIBLE_USE.md` guidance in mind when publishing output.

## Attribution

- Voicebox: Copyright Jamie Pine and contributors, MIT License
- VoxCPM / VoxCPM2: Copyright OpenBMB contributors, Apache License 2.0

See `THIRD_PARTY_NOTICES.md` and the original license files for details.
