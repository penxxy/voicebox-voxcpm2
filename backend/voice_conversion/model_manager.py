"""Resolve Seed-VC source, runtime, and model-cache locations."""

import os
import sys
import shutil
from pathlib import Path

from .. import config


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_seedvc_source() -> Path:
    """Find the upstream Seed-VC source tree without coupling it to Voicebox."""
    candidates = []
    if configured := os.getenv("VOICEBOX_SEEDVC_SOURCE"):
        candidates.append(Path(configured))
    if getattr(sys, "frozen", False):
        candidates.extend(
            [
                Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / "seedvc",
                Path(sys.executable).resolve().parent / "seedvc-worker" / "_internal" / "seedvc",
            ]
        )
    candidates.extend(
        [
            _repo_root() / "third_party" / "seed-vc",
            Path("E:/open-tools/seed-vc"),  # Local development checkout.
        ]
    )
    for candidate in candidates:
        if (candidate / "configs" / "v2" / "vc_wrapper.yaml").is_file():
            return candidate.resolve()
    raise RuntimeError(
        "Seed-VC source is not installed. Set VOICEBOX_SEEDVC_SOURCE or install the Seed-VC worker."
    )


def resolve_seedvc_runtime() -> Path | None:
    """Return optional inference-only dependencies for source development."""
    if configured := os.getenv("VOICEBOX_SEEDVC_RUNTIME"):
        path = Path(configured)
        return path.resolve() if path.exists() else None
    candidate = _repo_root() / ".seedvc-runtime"
    if candidate.exists():
        return candidate.resolve()
    local_env = Path("E:/open-tools/.envs/seed-vc/Lib/site-packages")
    return local_env.resolve() if local_env.exists() else None


def get_seedvc_cache_dir() -> Path:
    """Keep Seed-VC's multiple upstream repositories in one managed folder."""
    path = config.get_models_dir() / "seed-vc"
    path.mkdir(parents=True, exist_ok=True)
    return path


def is_seedvc_cached() -> bool:
    """Seed-VC V2 spans several HF repositories; require every core weight."""
    root = get_seedvc_cache_dir() / "checkpoints"
    required = {
        "models--Plachta--Seed-VC": ("cfm_small.pth", "ar_base.pth"),
        "models--Plachta--ASTRAL-quantization": ("bsq32_light.pth", "bsq2048_light.pth"),
        "models--funasr--campplus": ("campplus_cn_common.bin",),
    }
    for repo_dir, filenames in required.items():
        path = root / repo_dir
        if not path.exists() or any(not any(path.rglob(name)) for name in filenames):
            return False
    return True


def seedvc_cache_size_mb() -> float | None:
    path = get_seedvc_cache_dir()
    if not path.exists():
        return None
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file()) / (1024 * 1024)


def delete_seedvc_cache() -> None:
    shutil.rmtree(get_seedvc_cache_dir(), ignore_errors=True)
