"""Build the isolated IndexTTS 2.5 worker with PyInstaller."""

import os
import sys
from pathlib import Path


def main() -> None:
    backend_dir = Path(__file__).resolve().parent
    worker = backend_dir / "workers" / "indextts_worker.py"
    private_runtime = backend_dir.parent / ".indextts-runtime"
    dist = backend_dir / "dist"
    build = backend_dir / "build" / "indextts-worker"
    spec = backend_dir / "indextts-worker.spec"

    sys.path.insert(0, str(private_runtime))
    import mpmath
    import sympy
    from PyInstaller.__main__ import run

    sympy_dir = Path(sympy.__file__).resolve().parent
    mpmath_dir = Path(mpmath.__file__).resolve().parent

    arguments = [
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "indextts-worker",
        "--distpath",
        str(dist),
        "--workpath",
        str(build),
        "--specpath",
        str(backend_dir),
        "--paths",
        str(private_runtime),
        "--exclude-module",
        "torch",
        "--exclude-module",
        "torchaudio",
        "--exclude-module",
        "torchvision",
        "--exclude-module",
        "modelscope",
        "--exclude-module",
        "audiotools",
        "--exclude-module",
        "unidic",
        "--collect-submodules",
        "torchgen",
        "--add-data",
        f"{private_runtime / 'indextts'}{os.pathsep}indextts",
        "--add-data",
        f"{sympy_dir}{os.pathsep}sympy",
        "--add-data",
        f"{mpmath_dir}{os.pathsep}mpmath",
        "--hidden-import",
        "indextts.infer_v2_5",
        "--collect-submodules",
        "transformers.models.wav2vec2_bert",
        "--collect-submodules",
        "transformers.models.seamless_m4t",
        "--hidden-import",
        "transformers.models.qwen2",
        "--collect-submodules",
        "transformers.models.qwen3",
        "--collect-all",
        "unidic_lite",
        "--collect-all",
        "contractions",
        "--collect-all",
        "wetext",
        str(worker),
    ]
    run(arguments)
    spec.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
