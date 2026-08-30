# Voicebox Extended 0.5.0-extended.1

> **普通用户只需下载 `voicebox-extended_0.5.0-3_x64-setup.exe`。CUDA 后端和模型权重会在软件内按需下载，其余压缩包无需手动安装。**

> **Most users only need the Windows installer. The CUDA backend and model weights are downloaded from inside the app when needed.**

This is an unofficial, one-time Windows CUDA community build based on Voicebox 0.5.0.

## Added in Voicebox Extended

- **VoxCPM2**: zero-shot voice cloning, text-only voice design, and natural-language delivery instructions
- **IndexTTS 2.5**: expressive voice cloning with text-guided emotion control
- **dots.tts SOAR**: multilingual zero-shot voice cloning
- **Seed-VC V2**: replace the voice in an existing recording while preserving its words and timing
- shared Voicebox profiles, samples, history, settings, and model management
- a dedicated conversion workspace with source preview, target sample preview, quality presets, progress, cancellation, and history

## Install

1. Download and run `voicebox-extended_0.5.0-3_x64-setup.exe`.
2. Open **Settings > GPU Acceleration** and install or select the CUDA backend.
3. Open **Models** and download the model you want to use.
4. Create or select a voice profile, then generate speech or open **Voice Conversion**.

## Requirements and limitations

- Windows 10/11 x64 and an NVIDIA GPU are required for the added engines and voice conversion.
- The installer is unsigned, so Windows SmartScreen may show a warning.
- Model weights are not bundled in the installer.
- This is not an official Voicebox release and has no guaranteed update or support schedule.
- The earlier internal app identifier is retained so existing community-build users do not need to download the CUDA backend again.
- Only clone voices you own or have explicit permission to use.

## Release assets

- `voicebox-extended_0.5.0-3_x64-setup.exe`: Windows installer for normal users
- `voicebox-server-cuda.tar.gz`: CUDA backend core downloaded by the app
- `cuda-libs-cu128-v2.tar.gz`: shared CUDA runtime downloaded by the app
- matching `.sha256` files: integrity checks used by the downloader
