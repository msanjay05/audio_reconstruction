"""Detect spoken language from reference audio for XTTS voice cloning."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

import logging

import librosa
import numpy as np

from core.language_detection.xtts_language_codes import WHISPER_TO_XTTS_LANGUAGE_CODE

logger = logging.getLogger(__name__)

WHISPER_SAMPLE_RATE_HERTZ = 16000
DEFAULT_WHISPER_MODEL_SIZE = "tiny"
MINIMUM_LANGUAGE_DETECTION_CONFIDENCE = 0.10

_whisper_model_lock = threading.Lock()
_shared_whisper_model: Optional[object] = None
_shared_whisper_model_size: Optional[str] = None


class ReferenceAudioLanguageDetector:
    """
    Detect the spoken language of a reference recording using Whisper's language classifier.

    The detector is used to choose the XTTS ``language`` parameter from the source audio
    rather than from the target text script.
    """

    def __init__(
        self,
        whisper_model_size: str = DEFAULT_WHISPER_MODEL_SIZE,
        inference_device: str = "cpu",
        minimum_confidence: float = MINIMUM_LANGUAGE_DETECTION_CONFIDENCE,
    ) -> None:
        """
        Args:
            whisper_model_size: Whisper model size for detection (``tiny`` recommended).
            inference_device: Torch device string (``cpu`` or ``cuda``).
            minimum_confidence: Minimum probability to accept the top detected language.
        """
        self._whisper_model_size = os.environ.get(
            "WHISPER_MODEL_SIZE",
            whisper_model_size,
        )
        self._inference_device = os.environ.get("WHISPER_DEVICE", inference_device)
        self._minimum_confidence = minimum_confidence

    def detect_xtts_language_code(self, reference_audio_path: str) -> Optional[str]:
        """
        Detect the dominant spoken language in a reference audio file.

        Args:
            reference_audio_path: Path to the speaker reference audio.

        Returns:
            XTTS language code (e.g. ``hi``, ``en``), or None when detection is inconclusive.

        Raises:
            FileNotFoundError: If the audio file does not exist.
            RuntimeError: If openai-whisper is not installed.
        """
        reference_path = Path(reference_audio_path)
        if not reference_path.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {reference_audio_path}")

        whisper_model = self._load_whisper_model()
        audio_waveform = self._load_audio_for_whisper(reference_path)

        import whisper

        mel_spectrogram = whisper.log_mel_spectrogram(audio_waveform).to(whisper_model.device)
        _, language_probability_by_code = whisper_model.detect_language(mel_spectrogram)

        if not language_probability_by_code:
            return None

        detected_whisper_code = max(
            language_probability_by_code,
            key=language_probability_by_code.get,
        )
        detection_confidence = float(language_probability_by_code[detected_whisper_code])

        mapped_language_code = WHISPER_TO_XTTS_LANGUAGE_CODE.get(detected_whisper_code)
        if mapped_language_code is None:
            return None

        if detection_confidence < self._minimum_confidence:
            logger.warning(
                "Low-confidence language detection (%.2f) for '%s'; using '%s' anyway.",
                detection_confidence,
                detected_whisper_code,
                mapped_language_code,
            )

        return mapped_language_code

    def detect_xtts_language_code_or_raise(self, reference_audio_path: str) -> str:
        """
        Detect spoken language from reference audio or raise when unsupported.

        Args:
            reference_audio_path: Path to the speaker reference audio.

        Returns:
            XTTS language code matching the reference recording.

        Raises:
            ValueError: If language cannot be detected or is not supported by XTTS v2.
        """
        detected_language_code = self.detect_xtts_language_code(reference_audio_path)
        if detected_language_code is not None:
            return detected_language_code

        raise ValueError(
            "Could not detect a supported spoken language from the reference audio. "
            "Use a clear speech recording of at least 3 seconds in a supported language."
        )

    def _load_whisper_model(self) -> object:
        """
        Load or return the shared Whisper model used for language identification.

        Returns:
            Loaded Whisper model instance.
        """
        global _shared_whisper_model, _shared_whisper_model_size

        if (
            _shared_whisper_model is not None
            and _shared_whisper_model_size == self._whisper_model_size
        ):
            return _shared_whisper_model

        with _whisper_model_lock:
            if (
                _shared_whisper_model is not None
                and _shared_whisper_model_size == self._whisper_model_size
            ):
                return _shared_whisper_model

            try:
                import whisper
            except ImportError as import_error:
                raise RuntimeError(
                    "Reference audio language detection requires openai-whisper. "
                    "Install dependencies with: pip install -r requirements.txt"
                ) from import_error

            _shared_whisper_model = whisper.load_model(
                self._whisper_model_size,
                device=self._inference_device,
            )
            _shared_whisper_model_size = self._whisper_model_size
            return _shared_whisper_model

    @staticmethod
    def _load_audio_for_whisper(reference_path: Path) -> np.ndarray:
        """
        Load and normalize reference audio to Whisper's expected 16 kHz mono format.

        Uses librosa instead of ``whisper.load_audio`` so ffmpeg is not required.

        Args:
            reference_path: Path to the reference audio file.

        Returns:
            Float32 mono waveform at 16 kHz, padded or trimmed to Whisper frame length.

        Raises:
            ValueError: If the audio file cannot be decoded.
        """
        import whisper

        try:
            audio_waveform, _ = librosa.load(
                path=reference_path,
                sr=WHISPER_SAMPLE_RATE_HERTZ,
                mono=True,
                dtype=np.float32,
            )
        except Exception as load_error:
            raise ValueError(
                f"Unable to load reference audio for language detection: {reference_path}"
            ) from load_error

        audio_waveform = np.nan_to_num(
            np.asarray(audio_waveform, dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if audio_waveform.size == 0:
            raise ValueError(f"Reference audio contains no samples: {reference_path}")

        return whisper.pad_or_trim(audio_waveform)
