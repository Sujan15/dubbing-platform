"""Resemble AI Chatterbox multilingual Hindi TTS adapter."""

from __future__ import annotations

import ctypes
import gc
import subprocess
import sys
from pathlib import Path
from ctypes import wintypes

import numpy as np

from backend.app.config import Settings, TTSEngine
from backend.services.tts.base import (
    BaseTTSEngine,
    EngineCapabilities,
    EngineMetadata,
    EngineUnavailable,
    TTSEngineError,
    VoiceSpec,
)

MODEL_ID = "ResembleAI/chatterbox"
SAMPLE_RATE = 24000
_MIN_CPU_MEMORY_BYTES = 6 * 1024**3
_CPU_MEMORY_GUIDANCE = (
    "Chatterbox CPU inference needs at least 6 GiB of available RAM plus "
    "pagefile commit. Close background apps, increase the Windows pagefile, "
    "or run the worker on a CUDA GPU (for example, Colab or Kaggle)."
)
_RUNTIME_MODULES = (
    "chatterbox",
    "conformer",
    "diffusers",
    "perth",
    "s3tokenizer",
    "omegaconf",
    "pyloudnorm",
    "librosa",
    "safetensors",
    "transformers",
    "torch",
    "torchaudio",
)


def _available_windows_commit_bytes() -> int:
    """Return Windows' currently available RAM-plus-pagefile commit."""

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    global_memory_status = ctypes.WinDLL(
        "kernel32",
        use_last_error=True,
    ).GlobalMemoryStatusEx
    global_memory_status.argtypes = [ctypes.POINTER(MemoryStatusEx)]
    global_memory_status.restype = wintypes.BOOL
    if not global_memory_status(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(status.ullAvailPageFile)


class ChatterboxEngine(BaseTTSEngine):
    engine = TTSEngine.CHATTERBOX
    sample_rate = SAMPLE_RATE
    capabilities = EngineCapabilities(
        engine=TTSEngine.CHATTERBOX,
        reference_conditioned=True,
        needs_reference_transcript=False,
        prompt_conditioned=False,
        supports_seed=True,
        supports_speed=False,
        languages=("hi",),
        commercial_use=None,
        license="MIT",
    )

    @classmethod
    def validate_configuration(cls, settings: Settings) -> list[str]:
        if settings.chatterbox_python and not Path(settings.chatterbox_python).is_file():
            return [f"CHATTERBOX_PYTHON does not exist: {settings.chatterbox_python}"]
        return []

    @classmethod
    def check_model_availability(cls, settings: Settings) -> dict:
        problems = cls.validate_configuration(settings)
        if problems:
            return {"available": False, "reason": "; ".join(problems), "model_id": MODEL_ID}
        python = settings.chatterbox_python or sys.executable
        probe = (
            "import importlib.util; "
            f"modules={_RUNTIME_MODULES!r}; "
            "print('\\n'.join('MISSING='+name for name in modules "
            "if importlib.util.find_spec(name) is None))"
        )
        try:
            result = subprocess.run(
                [python, "-c", probe],
                capture_output=True,
                check=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            problems.append(f"Could not inspect Chatterbox worker dependencies: {exc}")
        else:
            missing = [
                line.partition("=")[2]
                for line in result.stdout.splitlines()
                if line.startswith("MISSING=")
            ]
            if missing:
                problems.append(
                    "Chatterbox worker is missing Python modules: " + ", ".join(missing)
                )
        return {"available": not problems, "reason": "; ".join(problems), "model_id": MODEL_ID}

    def __init__(self, settings: Settings, device: str):
        super().__init__(settings, device)
        problems = self.validate_configuration(settings)
        if problems:
            raise EngineUnavailable(problems[0])
        self._model = None
        self.fingerprint = {"model": MODEL_ID, "sr": self.sample_rate}

    def get_model_metadata(self) -> EngineMetadata:
        return EngineMetadata(self.engine, MODEL_ID, None, self.sample_rate, self.device)

    def _load_model(self):
        if self._model is None:
            if self.device == "cpu" and sys.platform == "win32":
                try:
                    available = _available_windows_commit_bytes()
                except OSError as exc:
                    raise TTSEngineError(
                        f"Could not check available Windows memory before loading "
                        f"Chatterbox: {exc}"
                    ) from exc
                if available < _MIN_CPU_MEMORY_BYTES:
                    available_gib = available / 1024**3
                    raise TTSEngineError(
                        f"Chatterbox CPU inference has only {available_gib:.1f} GiB "
                        f"of available RAM plus pagefile commit. {_CPU_MEMORY_GUIDANCE}"
                    )

            try:
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            except ImportError as exc:
                raise EngineUnavailable(
                    f"Chatterbox dependencies are missing ({exc}); install chatterbox-tts "
                    "with the isolated worker setup in requirements-engines.txt."
                ) from exc
            try:
                self._model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
            except MemoryError as exc:
                raise TTSEngineError(
                    f"Chatterbox ran out of memory while loading its model. "
                    f"{_CPU_MEMORY_GUIDANCE}"
                ) from exc
            self.sample_rate = int(getattr(self._model, "sr", self.sample_rate))
            self.fingerprint["sr"] = self.sample_rate
        return self._model

    def synthesize(self, text: str, spec: VoiceSpec, seed: int, speed: float = 1.0) -> np.ndarray:
        if spec.reference_path is None or not spec.reference_path.is_file():
            raise TTSEngineError("Chatterbox needs a reference audio WAV.")

        clean_text = text.rstrip()
        if clean_text.endswith("।"):
            clean_text = clean_text.rstrip("।").rstrip() + "."

        model = self._load_model()
        import torch

        torch.manual_seed(seed)
        parameters = spec.generation_parameters or {}
        exaggeration = float(parameters.get("chatterbox_exaggeration", 0.5))
        cfg_weight = float(parameters.get("chatterbox_cfg", 0.5))
        generated = model.generate(
            text=clean_text,
            language_id="hi",
            audio_prompt_path=str(spec.reference_path),
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
        )
        return np.asarray(generated.detach().cpu().numpy(), dtype=np.float32).reshape(-1)

    def unload(self) -> None:
        self._model = None
        gc.collect()
