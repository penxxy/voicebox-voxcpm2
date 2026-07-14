# voicebox-voxcpm2 0.5.0-voxcpm2.1

> **普通用户只需下载 `voicebox-voxcpm2_0.5.0-voxcpm2.1_x64-setup.exe`。其余文件由软件按需自动下载，请勿手动安装。**

> **Most users only need the Windows installer above. The remaining assets are downloaded automatically when the CUDA backend is installed.**

Unofficial one-time Windows CUDA build based on Voicebox 0.5.0.

## What is included

- VoxCPM2 voice cloning in the normal Voicebox profile and generation flow
- text-only voice design profiles
- delivery instructions for cloned VoxCPM2 voices
- VoxCPM2's published 30-language set
- shared profiles, samples, history, backend settings, and default model cache with official Voicebox
- separate application runtime and GPU backend directory
- matching downloadable CUDA backend archives
- fixed switching from VoxCPM2 back to Qwen3-TTS in the frozen CUDA backend

## Install

1. Download and run the Windows installer attached to this release.
2. Open Settings and install/select the CUDA backend.
3. Create a cloned voice or choose **Design with text**.
4. Select VoxCPM2 and generate. The roughly 5 GB model downloads on first use.

## Requirements and limitations

- Windows 10/11 x64 and NVIDIA CUDA are required for VoxCPM2.
- The installer is unsigned; Windows SmartScreen may show a warning.
- This is not an official Voicebox release and has no automatic update path.
- Model weights are not bundled in the installer.
- Voice cloning requires consent from the speaker.
