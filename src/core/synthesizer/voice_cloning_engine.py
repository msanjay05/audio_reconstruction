"""XTTS-based voice cloning for synthesizing new text in a reference speaker's voice."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from core.language_detection import ReferenceAudioLanguageDetector

DEFAULT_XTTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
DEFAULT_VOICE_CLONING_LANGUAGE = "en"
DEFAULT_INFERENCE_DEVICE = "cpu"
MINIMUM_REFERENCE_AUDIO_DURATION_SECONDS = 3.0

# XTTS v2 language codes supported by the bundled multilingual model.
SUPPORTED_XTTS_LANGUAGE_CODES = frozenset({
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "pl",
    "tr",
    "ru",
    "nl",
    "cs",
    "ar",
    "zh-cn",
    "hu",
    "ko",
    "ja",
    "hi",
})

LANGUAGE_CODE_ALIASES = {
    "english": "en",
    "spanish": "es",
    "french": "fr",
    "german": "de",
    "italian": "it",
    "portuguese": "pt",
    "hindi": "hi",
    "hin": "hi",
    "japanese": "ja",
    "korean": "ko",
    "chinese": "zh-cn",
    "mandarin": "zh-cn",
    "arabic": "ar",
    "russian": "ru",
}

logger = logging.getLogger(__name__)

_model_lock = threading.Lock()
_shared_tts_model: Optional[object] = None


class VoiceCloningEngine:
    """
    Clones a speaker from reference audio and synthesizes new speech with Coqui XTTS v2.

    The model is loaded once per process (lazy singleton) to amortize startup cost in workers.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_XTTS_MODEL_NAME,
        inference_device: str = DEFAULT_INFERENCE_DEVICE,
        default_language: str = DEFAULT_VOICE_CLONING_LANGUAGE,
        reference_audio_language_detector: Optional[ReferenceAudioLanguageDetector] = None,
    ) -> None:
        """
        Configure the XTTS model identifier and inference device.

        Args:
            model_name: Coqui model name for voice cloning.
            inference_device: Torch device string, typically ``cpu`` or ``cuda``.
            default_language: Fallback XTTS language when audio and text inference fail.
            reference_audio_language_detector: Detector for language from reference audio.
        """
        self._model_name = os.environ.get("VOICE_CLONING_MODEL_NAME", model_name)
        self._inference_device = os.environ.get("VOICE_CLONING_DEVICE", inference_device)
        self._default_language = os.environ.get("VOICE_CLONING_LANGUAGE", default_language)
        self._reference_audio_language_detector = (
            reference_audio_language_detector or ReferenceAudioLanguageDetector(
                inference_device=self._inference_device,
            )
        )

    def synthesize_speech_from_reference_voice(
        self,
        target_text: str,
        reference_audio_path: str,
        language_code: Optional[str] = None,
    ) -> tuple[np.ndarray, int]:
        """
        Generate new speech in the cloned voice of the reference recording.

        Args:
            target_text: Text content to speak.
            reference_audio_path: Path to the speaker reference WAV (or compatible audio).
            language_code: Optional XTTS override (e.g. ``hi``). When omitted, detected from
                reference audio, then target text script, then default.

        Returns:
            Tuple of (mono waveform as float64, sample rate in hertz).

        Raises:
            FileNotFoundError: If the reference audio file does not exist.
            ValueError: If text is empty or synthesis fails.
            RuntimeError: If coqui-tts is not installed.
        """
        normalized_text = target_text.strip()
        if not normalized_text:
            raise ValueError("target_text must contain at least one non-whitespace character.")

        reference_path = Path(reference_audio_path)
        if not reference_path.is_file():
            raise FileNotFoundError(f"Reference audio file not found: {reference_audio_path}")

        self._validate_reference_audio_duration(reference_path)

        resolved_language = self._resolve_language_code(
            reference_audio_path=reference_path,
            target_text=normalized_text,
            language_code=language_code,
        )
        text_to_speech_model = self._load_text_to_speech_model()

        synthesized_samples = text_to_speech_model.tts(
            text=normalized_text,
            speaker_wav=str(reference_path.resolve()),
            language=resolved_language,
            split_sentences=True,
        )
        waveform = np.asarray(synthesized_samples, dtype=np.float64)
        waveform = np.nan_to_num(waveform, nan=0.0, posinf=0.0, neginf=0.0)

        if waveform.size == 0:
            raise ValueError("Voice cloning model returned an empty waveform.")

        output_sample_rate_hertz = self._resolve_model_sample_rate_hertz(text_to_speech_model)
        peak_amplitude = float(np.max(np.abs(waveform)))
        if peak_amplitude > 0.0:
            waveform = waveform / peak_amplitude

        return waveform, output_sample_rate_hertz

    def _load_text_to_speech_model(self) -> object:
        """
        Load or return the shared XTTS model instance.

        Returns:
            Initialized Coqui ``TTS`` API object.

        Raises:
            RuntimeError: If coqui-tts cannot be imported or the model fails to load.
        """
        global _shared_tts_model

        if _shared_tts_model is not None:
            return _shared_tts_model

        with _model_lock:
            if _shared_tts_model is not None:
                return _shared_tts_model

            os.environ.setdefault("COQUI_TOS_AGREED", "1")

            try:
                from TTS.api import TTS
            except ImportError as import_error:
                raise RuntimeError(
                    "Voice cloning requires coqui-tts. Install dependencies with: "
                    "pip install -r requirements.txt"
                ) from import_error

            text_to_speech_model = TTS(self._model_name)
            if self._inference_device:
                text_to_speech_model = text_to_speech_model.to(self._inference_device)
            _shared_tts_model = text_to_speech_model
            return _shared_tts_model

    @staticmethod
    def _resolve_model_sample_rate_hertz(text_to_speech_model: object) -> int:
        """
        Read the output sample rate from the loaded Coqui model.

        Args:
            text_to_speech_model: Initialized Coqui TTS instance.

        Returns:
            Sample rate in hertz, defaulting to 24000 when not exposed on the model object.
        """
        synthesizer = getattr(text_to_speech_model, "synthesizer", None)
        if synthesizer is not None:
            output_sample_rate = getattr(synthesizer, "output_sample_rate", None)
            if output_sample_rate:
                return int(output_sample_rate)

        return 24000

    def _validate_reference_audio_duration(self, reference_path: Path) -> None:
        """
        Ensure the reference clip is long enough for reliable XTTS voice cloning.

        Args:
            reference_path: Path to the speaker reference audio file.

        Raises:
            ValueError: If the reference audio is shorter than the minimum duration.
        """
        import soundfile as soundfile_library

        reference_audio_info = soundfile_library.info(reference_path)
        if reference_audio_info.duration < MINIMUM_REFERENCE_AUDIO_DURATION_SECONDS:
            raise ValueError(
                f"Reference audio must be at least "
                f"{MINIMUM_REFERENCE_AUDIO_DURATION_SECONDS:.0f} seconds for voice cloning. "
                f"Received {reference_audio_info.duration:.2f} seconds."
            )

    def _resolve_language_code(
        self,
        reference_audio_path: Path,
        target_text: str,
        language_code: Optional[str],
    ) -> str:
        """
        Resolve the XTTS language for synthesis.

        Priority: explicit ``language_code`` → reference audio detection → target text
        script → configured default.

        Args:
            reference_audio_path: Speaker reference audio path.
            target_text: Input text for synthesis.
            language_code: Optional explicit language code or alias (e.g. ``hi``, ``hindi``).

        Returns:
            Normalized XTTS language code.

        Raises:
            ValueError: If an explicit language_code is not supported.
        """
        if language_code is not None and language_code.strip():
            return self._normalize_language_code(language_code)

        detected_language_code = self._reference_audio_language_detector.detect_xtts_language_code(
            str(reference_audio_path.resolve())
        )
        if (
            detected_language_code is not None
            and detected_language_code in SUPPORTED_XTTS_LANGUAGE_CODES
        ):
            logger.info(
                "XTTS language '%s' detected from reference audio: %s",
                detected_language_code,
                reference_audio_path,
            )
            return detected_language_code

        text_inferred_language = self._infer_language_code_from_text(target_text)
        logger.info(
            "XTTS language '%s' inferred from target text (audio detection inconclusive)",
            text_inferred_language,
        )
        return text_inferred_language

    @classmethod
    def _normalize_language_code(cls, language_code: str) -> str:
        """
        Normalize user-provided language codes and aliases to XTTS codes.

        Args:
            language_code: Raw language string from API or environment.

        Returns:
            XTTS-compatible language code (e.g. ``hi`` for Hindi).

        Raises:
            ValueError: If the language is not supported by XTTS v2.
        """
        normalized_language = language_code.strip().lower().replace("_", "-")
        resolved_language = LANGUAGE_CODE_ALIASES.get(normalized_language, normalized_language)

        if resolved_language not in SUPPORTED_XTTS_LANGUAGE_CODES:
            supported_sorted = ", ".join(sorted(SUPPORTED_XTTS_LANGUAGE_CODES))
            raise ValueError(
                f"Unsupported language_code '{language_code}'. "
                f"Supported codes: {supported_sorted}"
            )
        return resolved_language

    def _infer_language_code_from_text(self, target_text: str) -> str:
        """
        Infer a coarse XTTS language code from the target text script.

        Args:
            target_text: Input text for synthesis.

        Returns:
            XTTS-compatible language code string.
        """
        if any("\u0900" <= character <= "\u097F" for character in target_text):
            return "hi"
        if any("\u0400" <= character <= "\u04FF" for character in target_text):
            return "ru"
        if any("\u4e00" <= character <= "\u9fff" for character in target_text):
            return "zh-cn"
        if any("\u3040" <= character <= "\u30ff" for character in target_text):
            return "ja"
        if any("\uac00" <= character <= "\ud7af" for character in target_text):
            return "ko"
        if any("\u0600" <= character <= "\u06FF" for character in target_text):
            return "ar"
        return self._normalize_language_code(self._default_language)
