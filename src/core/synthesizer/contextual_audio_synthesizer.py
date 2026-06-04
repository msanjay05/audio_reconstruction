"""Context-aware audio synthesis: voice cloning plus manifest-driven post-processing."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import scipy.signal

from core.schemas import (
    AcousticContextManifest,
    AcousticEnvironmentProfile,
    ProsodyProfile,
)
from core.synthesizer.voice_cloning_engine import VoiceCloningEngine

OCTAVE_BAND_CENTER_FREQUENCIES_HERTZ = (
    125.0,
    250.0,
    500.0,
    1000.0,
    2000.0,
    4000.0,
    8000.0,
)
IMPULSE_RESPONSE_DURATION_MULTIPLIER = 2.5
MINIMUM_REVERBERATION_TIME_SECONDS = 0.01
REVERB_DRY_MIX_RATIO = 0.88
REVERB_WET_MIX_RATIO = 0.12
NOISE_BLEND_RATIO = 0.06
ENERGY_GAIN_FLOOR = 0.82
ENERGY_GAIN_CEILING = 1.18


class ContextualAudioSynthesizer:
    """Synthesizes new speech in a cloned voice and applies acoustic context from the manifest."""

    def __init__(
        self,
        voice_cloning_engine: Optional[VoiceCloningEngine] = None,
    ) -> None:
        """
        Args:
            voice_cloning_engine: Optional preconfigured engine (defaults to XTTS singleton).
        """
        self._voice_cloning_engine = voice_cloning_engine or VoiceCloningEngine()

    def synthesize(
        self,
        target_text: str,
        acoustic_context_manifest: AcousticContextManifest,
        source_audio_path: str,
        language_code: Optional[str] = None,
    ) -> np.ndarray:
        """
        Speak target text in the reference voice, then apply manifest room and prosody shaping.

        Args:
            target_text: Text to synthesize in the cloned voice.
            acoustic_context_manifest: Acoustic context manifest from feature extraction.
            source_audio_path: Reference recording used for voice cloning.
            language_code: Optional XTTS language override. When omitted, detected from source audio.

        Returns:
            Mono floating-point waveform in approximately [-1, 1].

        Raises:
            ValueError: If inputs are invalid or synthesis fails.
            FileNotFoundError: If source_audio_path does not exist.
            RuntimeError: If the voice cloning backend is unavailable.
        """
        if not target_text.strip():
            raise ValueError("target_text must contain at least one non-whitespace character.")

        resolved_source_path = Path(source_audio_path)
        if not resolved_source_path.is_file():
            raise FileNotFoundError(f"Source audio file not found: {source_audio_path}")

        manifest_sample_rate_hertz = (
            acoustic_context_manifest.acoustic_environment_profile.audio_sample_rate_hertz
        )

        cloned_voice_waveform, cloned_sample_rate_hertz = (
            self._voice_cloning_engine.synthesize_speech_from_reference_voice(
                target_text=target_text,
                reference_audio_path=str(resolved_source_path.resolve()),
                language_code=language_code,
            )
        )
        voice_waveform = self._resample_waveform(
            waveform=cloned_voice_waveform,
            source_sample_rate_hertz=cloned_sample_rate_hertz,
            target_sample_rate_hertz=manifest_sample_rate_hertz,
        )

        output_duration_seconds = len(voice_waveform) / manifest_sample_rate_hertz
        energy_envelope = self._build_time_aligned_energy_envelope(
            prosody_profile=acoustic_context_manifest.prosody_profile,
            output_duration_seconds=output_duration_seconds,
            audio_sample_rate_hertz=manifest_sample_rate_hertz,
        )
        voice_waveform = self._apply_energy_envelope_to_voice(
            voice_waveform=voice_waveform,
            energy_envelope=energy_envelope,
        )
        reverberant_waveform = self._apply_environmental_convolution(
            waveform=voice_waveform,
            acoustic_environment_profile=acoustic_context_manifest.acoustic_environment_profile,
        )
        final_waveform = self._mix_noise_floor(
            waveform=reverberant_waveform,
            acoustic_environment_profile=acoustic_context_manifest.acoustic_environment_profile,
        )
        return self._normalize_peak_amplitude(final_waveform)

    @staticmethod
    def _resample_waveform(
        waveform: np.ndarray,
        source_sample_rate_hertz: int,
        target_sample_rate_hertz: int,
    ) -> np.ndarray:
        """
        Resample a waveform when the cloning model rate differs from the manifest rate.

        Args:
            waveform: Input mono samples.
            source_sample_rate_hertz: Current sample rate.
            target_sample_rate_hertz: Desired sample rate.

        Returns:
            Resampled mono waveform.
        """
        if source_sample_rate_hertz == target_sample_rate_hertz:
            return waveform

        return librosa.resample(
            y=waveform,
            orig_sr=source_sample_rate_hertz,
            target_sr=target_sample_rate_hertz,
        )

    def _build_time_aligned_energy_envelope(
        self,
        prosody_profile: ProsodyProfile,
        output_duration_seconds: float,
        audio_sample_rate_hertz: int,
    ) -> np.ndarray:
        """
        Warp the manifest energy contour onto the cloned speech duration.

        Args:
            prosody_profile: Downsampled prosody series from extraction.
            output_duration_seconds: Cloned speech duration in seconds.
            audio_sample_rate_hertz: Output sample rate in hertz.

        Returns:
            Sample-aligned relative energy gain envelope.
        """
        sample_count = max(1, int(output_duration_seconds * audio_sample_rate_hertz))
        time_axis_seconds = (
            np.arange(sample_count, dtype=np.float64) / audio_sample_rate_hertz
        )
        source_timestamps_seconds = np.asarray(
            prosody_profile.frame_timestamps_seconds,
            dtype=np.float64,
        )
        source_duration_seconds = float(source_timestamps_seconds[-1])
        if source_duration_seconds <= 0.0:
            source_duration_seconds = output_duration_seconds

        warped_timestamps_seconds = (
            source_timestamps_seconds / source_duration_seconds
        ) * output_duration_seconds
        energy_root_mean_square = self._interpolate_contour_to_samples(
            contour_timestamps_seconds=warped_timestamps_seconds,
            contour_values=np.asarray(
                prosody_profile.energy_root_mean_square_downsampled,
                dtype=np.float64,
            ),
            target_time_seconds=time_axis_seconds,
        )
        return self._normalize_energy_envelope(energy_root_mean_square)

    def _apply_energy_envelope_to_voice(
        self,
        voice_waveform: np.ndarray,
        energy_envelope: np.ndarray,
    ) -> np.ndarray:
        """
        Apply a gentle energy contour from the reference recording onto cloned speech.

        Args:
            voice_waveform: Cloned speech samples.
            energy_envelope: Relative gain per sample.

        Returns:
            Energy-shaped voice waveform.
        """
        if len(energy_envelope) != len(voice_waveform):
            sample_indices = np.arange(len(voice_waveform), dtype=np.float64)
            energy_indices = np.linspace(
                0.0,
                len(energy_envelope) - 1,
                num=len(voice_waveform),
            )
            energy_envelope = np.interp(sample_indices, energy_indices, energy_envelope)

        return voice_waveform * energy_envelope

    def _apply_environmental_convolution(
        self,
        waveform: np.ndarray,
        acoustic_environment_profile: AcousticEnvironmentProfile,
    ) -> np.ndarray:
        """
        Apply room coloration via impulse-response convolution with a dry/wet mix.

        Args:
            waveform: Dry mono waveform.
            acoustic_environment_profile: Environment profile with RT60 per band.

        Returns:
            Mixed dry and reverberant mono waveform.
        """
        impulse_response = self._generate_synthetic_impulse_response(
            reverberation_time_seconds_by_frequency_band=(
                acoustic_environment_profile.reverberation_time_seconds_by_frequency_band
            ),
            audio_sample_rate_hertz=acoustic_environment_profile.audio_sample_rate_hertz,
        )
        wet_waveform = scipy.signal.fftconvolve(waveform, impulse_response, mode="same")
        wet_waveform = np.asarray(wet_waveform, dtype=np.float64)
        return waveform * REVERB_DRY_MIX_RATIO + wet_waveform * REVERB_WET_MIX_RATIO

    def _generate_synthetic_impulse_response(
        self,
        reverberation_time_seconds_by_frequency_band: list[float],
        audio_sample_rate_hertz: int,
    ) -> np.ndarray:
        """
        Build a band-wise synthetic impulse response from RT60 decay targets.

        Args:
            reverberation_time_seconds_by_frequency_band: RT60 per band in seconds.
            audio_sample_rate_hertz: Sample rate in hertz.

        Returns:
            Normalized finite impulse response samples.
        """
        maximum_reverberation_time_seconds = max(
            reverberation_time_seconds_by_frequency_band,
            default=MINIMUM_REVERBERATION_TIME_SECONDS,
        )
        impulse_response_length = max(
            1,
            int(
                maximum_reverberation_time_seconds
                * audio_sample_rate_hertz
                * IMPULSE_RESPONSE_DURATION_MULTIPLIER
            ),
        )
        time_axis_seconds = (
            np.arange(impulse_response_length, dtype=np.float64) / audio_sample_rate_hertz
        )
        impulse_response = np.zeros(impulse_response_length, dtype=np.float64)

        band_count = min(
            len(reverberation_time_seconds_by_frequency_band),
            len(OCTAVE_BAND_CENTER_FREQUENCIES_HERTZ),
        )
        nyquist_frequency_hertz = audio_sample_rate_hertz / 2.0

        for band_index in range(band_count):
            center_frequency_hertz = OCTAVE_BAND_CENTER_FREQUENCIES_HERTZ[band_index]
            if center_frequency_hertz >= nyquist_frequency_hertz * 0.95:
                continue

            reverberation_time_seconds = max(
                reverberation_time_seconds_by_frequency_band[band_index],
                MINIMUM_REVERBERATION_TIME_SECONDS,
            )
            decay_rate = 6.908 / reverberation_time_seconds
            decay_envelope = np.exp(-decay_rate * time_axis_seconds)
            band_noise = np.random.default_rng(band_index).standard_normal(
                impulse_response_length
            )
            band_noise = self._bandpass_filter_octave_band(
                audio_samples=band_noise,
                audio_sample_rate_hertz=audio_sample_rate_hertz,
                center_frequency_hertz=center_frequency_hertz,
            )
            impulse_response += band_noise * decay_envelope

        peak_amplitude = np.max(np.abs(impulse_response))
        if peak_amplitude > 0.0:
            impulse_response /= peak_amplitude

        return impulse_response

    def _mix_noise_floor(
        self,
        waveform: np.ndarray,
        acoustic_environment_profile: AcousticEnvironmentProfile,
    ) -> np.ndarray:
        """
        Blend pink noise shaped to the manifest noise floor onto the waveform.

        Args:
            waveform: Input mono waveform.
            acoustic_environment_profile: Environment profile with noise floor statistics.

        Returns:
            Waveform with noise floor mixed in.
        """
        noise_floor_linear_amplitude = 10.0 ** (
            acoustic_environment_profile.noise_floor_decibels_mean / 20.0
        )
        pink_noise = self._generate_pink_noise(sample_count=len(waveform))
        pink_noise = self._normalize_root_mean_square(pink_noise, target_rms=1.0)
        pink_noise *= noise_floor_linear_amplitude

        speech_peak = np.max(np.abs(waveform))
        if speech_peak > 0.0:
            pink_noise *= speech_peak

        return waveform + (pink_noise * NOISE_BLEND_RATIO)

    @staticmethod
    def _normalize_energy_envelope(energy_root_mean_square: np.ndarray) -> np.ndarray:
        """
        Map absolute RMS values to a gentle relative gain envelope around unity.

        Args:
            energy_root_mean_square: Sample-aligned RMS contour.

        Returns:
            Bounded gain envelope for cloned speech.
        """
        peak_energy = float(np.max(energy_root_mean_square))
        if peak_energy <= 1e-12:
            return np.ones_like(energy_root_mean_square)

        normalized_energy = energy_root_mean_square / peak_energy
        gain_envelope = ENERGY_GAIN_FLOOR + (
            (ENERGY_GAIN_CEILING - ENERGY_GAIN_FLOOR) * normalized_energy
        )
        return np.clip(gain_envelope, ENERGY_GAIN_FLOOR, ENERGY_GAIN_CEILING)

    def _generate_pink_noise(self, sample_count: int) -> np.ndarray:
        """
        Generate approximate pink noise using a 1/f spectral shaping filter.

        Args:
            sample_count: Number of samples to synthesize.

        Returns:
            Pink noise array of length sample_count.
        """
        if sample_count <= 0:
            raise ValueError("sample_count must be positive.")

        white_noise = np.random.default_rng().standard_normal(sample_count)
        if sample_count == 1:
            return white_noise.astype(np.float64)

        white_spectrum = np.fft.rfft(white_noise)
        frequency_bins = np.fft.rfftfreq(sample_count)
        frequency_bins[0] = frequency_bins[1]
        pink_spectrum = white_spectrum / np.sqrt(frequency_bins)
        pink_noise = np.fft.irfft(pink_spectrum, n=sample_count)
        return np.asarray(pink_noise, dtype=np.float64)

    def _bandpass_filter_octave_band(
        self,
        audio_samples: np.ndarray,
        audio_sample_rate_hertz: int,
        center_frequency_hertz: float,
    ) -> np.ndarray:
        """
        Apply a fourth-order Butterworth band-pass filter for one octave band.

        Args:
            audio_samples: Input samples.
            audio_sample_rate_hertz: Sample rate in hertz.
            center_frequency_hertz: Geometric center of the octave band.

        Returns:
            Band-pass filtered samples.
        """
        bandwidth_factor = 2.0 ** (0.5 / 2.0)
        low_cutoff_hertz = center_frequency_hertz / bandwidth_factor
        high_cutoff_hertz = center_frequency_hertz * bandwidth_factor
        nyquist_frequency_hertz = audio_sample_rate_hertz / 2.0
        low_normalized = max(low_cutoff_hertz / nyquist_frequency_hertz, 1e-4)
        high_normalized = min(high_cutoff_hertz / nyquist_frequency_hertz, 0.999)

        if low_normalized >= high_normalized:
            return audio_samples.copy()

        numerator_coefficients, denominator_coefficients = scipy.signal.butter(
            N=4,
            Wn=[low_normalized, high_normalized],
            btype="bandpass",
        )
        return scipy.signal.filtfilt(
            numerator_coefficients,
            denominator_coefficients,
            audio_samples,
        )

    @staticmethod
    def _interpolate_contour_to_samples(
        contour_timestamps_seconds: np.ndarray,
        contour_values: np.ndarray,
        target_time_seconds: np.ndarray,
    ) -> np.ndarray:
        """
        Resample a contour onto an arbitrary time axis.

        Args:
            contour_timestamps_seconds: Source contour timestamps in seconds.
            contour_values: Source contour values.
            target_time_seconds: Target time coordinates in seconds.

        Returns:
            Contour values linearly interpolated at target_time_seconds.
        """
        if contour_timestamps_seconds.size == 0 or contour_values.size == 0:
            raise ValueError("contour timestamps and values must be non-empty.")

        contour_timestamps_seconds = np.nan_to_num(
            contour_timestamps_seconds,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        contour_values = np.nan_to_num(contour_values, nan=0.0, posinf=0.0, neginf=0.0)

        if contour_timestamps_seconds.size == 1:
            return np.full(
                target_time_seconds.shape,
                contour_values[0],
                dtype=np.float64,
            )

        return np.interp(
            target_time_seconds,
            contour_timestamps_seconds,
            contour_values,
            left=contour_values[0],
            right=contour_values[-1],
        )

    @staticmethod
    def _normalize_root_mean_square(
        waveform: np.ndarray,
        target_rms: float,
    ) -> np.ndarray:
        """
        Scale a waveform to a target root-mean-square amplitude.

        Args:
            waveform: Input waveform.
            target_rms: Desired RMS level.

        Returns:
            RMS-normalized waveform.
        """
        current_rms = float(np.sqrt(np.mean(waveform**2)))
        if current_rms <= 1e-12:
            return waveform
        return waveform * (target_rms / current_rms)

    @staticmethod
    def _normalize_peak_amplitude(waveform: np.ndarray) -> np.ndarray:
        """
        Peak-normalize a waveform to 0.95 full scale.

        Args:
            waveform: Input waveform.

        Returns:
            Peak-normalized waveform.
        """
        peak_amplitude = np.max(np.abs(waveform))
        if peak_amplitude <= 1e-12:
            return waveform
        return waveform * (0.95 / peak_amplitude)
