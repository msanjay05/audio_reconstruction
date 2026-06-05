"""Acoustic feature extraction for contextual reconstruction manifests."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import scipy.signal

from core.language_detection import ReferenceAudioLanguageDetector
from core.schemas import (
    AcousticContextManifest,
    AcousticEnvironmentProfile,
    ProsodyProfile,
)

PROCESSING_PIPELINE_VERSION = "0.1.0"

FRAME_LENGTH_SAMPLES = 2048
HOP_LENGTH_SAMPLES = 512
PROSODY_DOWNSAMPLE_FACTOR = 4
QUIET_FRAME_PERCENTILE = 10.0
OCTAVE_BAND_CENTER_FREQUENCIES_HERTZ = (
    125.0,
    250.0,
    500.0,
    1000.0,
    2000.0,
    4000.0,
    8000.0,
)
SCHROEDER_DECAY_FIT_LOWER_DECIBELS = -5.0
SCHROEDER_DECAY_FIT_UPPER_DECIBELS = -25.0
MINIMUM_FUNDAMENTAL_FREQUENCY_HERTZ = 65.0
MAXIMUM_FUNDAMENTAL_FREQUENCY_HERTZ = 400.0
IMPULSE_RESPONSE_MAXIMUM_DURATION_SECONDS = 2.0
MINIMUM_AUDIO_DURATION_SECONDS = 1e-3


class AcousticFeatureExtractor:
    """Extracts acoustic environment and prosody profiles from audio recordings."""

    def __init__(
        self,
        frame_length_samples: int = FRAME_LENGTH_SAMPLES,
        hop_length_samples: int = HOP_LENGTH_SAMPLES,
        prosody_downsample_factor: int = PROSODY_DOWNSAMPLE_FACTOR,
        quiet_frame_percentile: float = QUIET_FRAME_PERCENTILE,
        processing_pipeline_version: str = PROCESSING_PIPELINE_VERSION,
    ) -> None:
        """
        Configure frame analysis and downsampling parameters.

        Args:
            frame_length_samples: STFT / frame window length in samples.
            hop_length_samples: Hop size between consecutive analysis frames.
            prosody_downsample_factor: Temporal decimation factor for prosody series.
            quiet_frame_percentile: Percentile used to identify quiet frames for noise floor.
            processing_pipeline_version: Version label stored on emitted manifests.
        """
        if frame_length_samples <= 0:
            raise ValueError("frame_length_samples must be positive.")
        if hop_length_samples <= 0:
            raise ValueError("hop_length_samples must be positive.")
        if prosody_downsample_factor <= 0:
            raise ValueError("prosody_downsample_factor must be positive.")
        if not 0.0 < quiet_frame_percentile < 100.0:
            raise ValueError("quiet_frame_percentile must lie strictly between 0 and 100.")

        self._frame_length_samples = frame_length_samples
        self._hop_length_samples = hop_length_samples
        self._prosody_downsample_factor = prosody_downsample_factor
        self._quiet_frame_percentile = quiet_frame_percentile
        self._processing_pipeline_version = processing_pipeline_version

    def extract(self, file_path: str) -> AcousticContextManifest:
        """
        Load an audio file and produce a complete acoustic context manifest.

        Args:
            file_path: Filesystem path to the input audio file.

        Returns:
            AcousticContextManifest combining environment, prosody, and metadata.

        Raises:
            FileNotFoundError: If the audio file does not exist.
            ValueError: If the file cannot be decoded or contains no usable samples.
        """
        resolved_path = Path(file_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        audio_samples, audio_sample_rate_hertz = self._load_audio_samples(resolved_path)
        audio_duration_seconds = len(audio_samples) / audio_sample_rate_hertz
        if audio_duration_seconds < MINIMUM_AUDIO_DURATION_SECONDS:
            raise ValueError(f"Audio duration is too short to analyze: {file_path}")

        acoustic_environment_profile = self._extract_environmental_profile(
            audio_samples=audio_samples,
            audio_sample_rate_hertz=audio_sample_rate_hertz,
        )
        prosody_profile = self._extract_prosody_profile(
            audio_samples=audio_samples,
            audio_sample_rate_hertz=audio_sample_rate_hertz,
        )
        detected_spoken_language_code = ReferenceAudioLanguageDetector().detect_xtts_language_code_or_raise(
            str(resolved_path.resolve())
        )

        return AcousticContextManifest(
            source_audio_duration_seconds=float(audio_duration_seconds),
            processing_pipeline_version=self._processing_pipeline_version,
            detected_spoken_language_code=detected_spoken_language_code,
            acoustic_environment_profile=acoustic_environment_profile,
            prosody_profile=prosody_profile,
            source_audio_uri=str(resolved_path.resolve()),
        )

    def _load_audio_samples(self, file_path: Path) -> tuple[np.ndarray, int]:
        """
        Load and precondition audio into a mono floating-point waveform.

        Args:
            file_path: Path to the audio file.

        Returns:
            Tuple of (mono audio samples in [-1, 1], sample rate in hertz).
        """
        try:
            audio_samples, audio_sample_rate_hertz = librosa.load(
                path=file_path,
                sr=None,
                mono=True,
                dtype=np.float32,
            )
        except Exception as load_error:
            raise ValueError(
                f"Unable to decode audio file: {file_path}. "
                "Confirm the upload is a valid audio recording (not HTML, JSON, or an empty file)."
            ) from load_error

        audio_samples = np.asarray(audio_samples, dtype=np.float64)
        audio_samples = self._sanitize_audio_samples(audio_samples)

        if audio_samples.size == 0:
            raise ValueError(f"Audio file contains no samples: {file_path}")

        peak_amplitude = np.max(np.abs(audio_samples))
        if peak_amplitude > 0.0:
            audio_samples = audio_samples / peak_amplitude

        return audio_samples, int(audio_sample_rate_hertz)

    def _extract_environmental_profile(
        self,
        audio_samples: np.ndarray,
        audio_sample_rate_hertz: int,
    ) -> AcousticEnvironmentProfile:
        """
        Estimate noise floor statistics and per-band RT60 from the waveform.

        Args:
            audio_samples: Mono audio in approximately [-1, 1].
            audio_sample_rate_hertz: Sample rate of the waveform.

        Returns:
            AcousticEnvironmentProfile with noise floor and RT60 arrays.
        """
        noise_floor_decibels_mean, noise_floor_decibels_standard_deviation = (
            self._calculate_noise_floor_statistics(
                audio_samples=audio_samples,
                audio_sample_rate_hertz=audio_sample_rate_hertz,
            )
        )
        reverberation_time_seconds_by_frequency_band = (
            self._estimate_reverberation_time_by_frequency_band(
                audio_samples=audio_samples,
                audio_sample_rate_hertz=audio_sample_rate_hertz,
            )
        )

        return AcousticEnvironmentProfile(
            reverberation_time_seconds_by_frequency_band=reverberation_time_seconds_by_frequency_band,
            noise_floor_decibels_mean=noise_floor_decibels_mean,
            noise_floor_decibels_standard_deviation=noise_floor_decibels_standard_deviation,
            audio_sample_rate_hertz=audio_sample_rate_hertz,
        )

    def _extract_prosody_profile(
        self,
        audio_samples: np.ndarray,
        audio_sample_rate_hertz: int,
    ) -> ProsodyProfile:
        """
        Extract normalized F0 and short-time energy contours, then downsample them.

        Args:
            audio_samples: Mono audio in approximately [-1, 1].
            audio_sample_rate_hertz: Sample rate of the waveform.

        Returns:
            ProsodyProfile with aligned downsampled series.
        """
        frame_timestamps_seconds = librosa.frames_to_time(
            frames=np.arange(
                self._count_analysis_frames(audio_samples),
            ),
            sr=audio_sample_rate_hertz,
            hop_length=self._hop_length_samples,
        )

        fundamental_frequency_hertz = self._extract_fundamental_frequency_contour(
            audio_samples=audio_samples,
            audio_sample_rate_hertz=audio_sample_rate_hertz,
            frame_count=len(frame_timestamps_seconds),
        )
        energy_root_mean_square, energy_peak = self._calculate_short_time_energy_levels(
            audio_samples=audio_samples,
            audio_sample_rate_hertz=audio_sample_rate_hertz,
        )

        series_length = self._resolve_series_length(
            frame_timestamps_seconds=frame_timestamps_seconds,
            fundamental_frequency_hertz=fundamental_frequency_hertz,
            energy_root_mean_square=energy_root_mean_square,
            energy_peak=energy_peak,
        )
        frame_timestamps_seconds = frame_timestamps_seconds[:series_length]
        fundamental_frequency_hertz = fundamental_frequency_hertz[:series_length]
        energy_root_mean_square = energy_root_mean_square[:series_length]
        energy_peak = energy_peak[:series_length]

        (
            fundamental_frequency_hertz_downsampled,
            energy_root_mean_square_downsampled,
            energy_peak_downsampled,
            frame_timestamps_seconds_downsampled,
        ) = self._downsample_prosody_series(
            fundamental_frequency_hertz=fundamental_frequency_hertz,
            energy_root_mean_square=energy_root_mean_square,
            energy_peak=energy_peak,
            frame_timestamps_seconds=frame_timestamps_seconds,
        )

        return ProsodyProfile(
            fundamental_frequency_hertz_downsampled=fundamental_frequency_hertz_downsampled,
            energy_root_mean_square_downsampled=energy_root_mean_square_downsampled,
            energy_peak_downsampled=energy_peak_downsampled,
            frame_timestamps_seconds=frame_timestamps_seconds_downsampled,
        )

    def _calculate_noise_floor_statistics(
        self,
        audio_samples: np.ndarray,
        audio_sample_rate_hertz: int,
    ) -> tuple[float, float]:
        """
        Derive noise floor mean and standard deviation from quiet-frame RMS levels.

        Quiet frames are those at or below a percentile-based energy threshold.

        Args:
            audio_samples: Mono audio waveform.
            audio_sample_rate_hertz: Sample rate in hertz.

        Returns:
            Tuple of (mean noise floor in dBFS, standard deviation in dBFS).
        """
        frame_root_mean_square = librosa.feature.rms(
            y=audio_samples,
            frame_length=self._frame_length_samples,
            hop_length=self._hop_length_samples,
        )[0]
        frame_root_mean_square = self._sanitize_audio_samples(frame_root_mean_square)

        if frame_root_mean_square.size == 0:
            return 0.0, 0.0

        quiet_energy_threshold = float(
            np.percentile(frame_root_mean_square, self._quiet_frame_percentile)
        )
        quiet_frame_mask = frame_root_mean_square <= quiet_energy_threshold
        quiet_frame_root_mean_square = frame_root_mean_square[quiet_frame_mask]

        if quiet_frame_root_mean_square.size == 0:
            quiet_frame_root_mean_square = frame_root_mean_square

        quiet_frame_decibels = 20.0 * np.log10(quiet_frame_root_mean_square + 1e-12)
        quiet_frame_decibels = self._sanitize_audio_samples(quiet_frame_decibels)

        noise_floor_decibels_mean = float(np.mean(quiet_frame_decibels))
        noise_floor_decibels_standard_deviation = float(np.std(quiet_frame_decibels))
        if np.isnan(noise_floor_decibels_standard_deviation):
            noise_floor_decibels_standard_deviation = 0.0

        return noise_floor_decibels_mean, noise_floor_decibels_standard_deviation

    def _estimate_reverberation_time_by_frequency_band(
        self,
        audio_samples: np.ndarray,
        audio_sample_rate_hertz: int,
    ) -> list[float]:
        """
        Estimate RT60 per octave band using Schroeder integration of band impulse responses.

        Args:
            audio_samples: Mono audio waveform.
            audio_sample_rate_hertz: Sample rate in hertz.

        Returns:
            RT60 values in seconds ordered from low to high frequency bands.
        """
        nyquist_frequency_hertz = audio_sample_rate_hertz / 2.0
        reverberation_times_seconds: list[float] = []

        for center_frequency_hertz in OCTAVE_BAND_CENTER_FREQUENCIES_HERTZ:
            if center_frequency_hertz >= nyquist_frequency_hertz * 0.95:
                continue

            band_audio = self._bandpass_filter_octave_band(
                audio_samples=audio_samples,
                audio_sample_rate_hertz=audio_sample_rate_hertz,
                center_frequency_hertz=center_frequency_hertz,
            )
            impulse_response = self._calculate_impulse_response(band_audio=band_audio)
            schroeder_decay_curve_decibels, time_axis_seconds = (
                self._compute_schroeder_energy_decay_curve(
                    impulse_response=impulse_response,
                    audio_sample_rate_hertz=audio_sample_rate_hertz,
                )
            )
            reverberation_time_seconds = self._calculate_reverberation_time_from_decay_curve(
                schroeder_decay_curve_decibels=schroeder_decay_curve_decibels,
                time_axis_seconds=time_axis_seconds,
            )
            reverberation_times_seconds.append(reverberation_time_seconds)

        if not reverberation_times_seconds:
            reverberation_times_seconds = [0.0]

        return reverberation_times_seconds

    def _calculate_impulse_response(self, band_audio: np.ndarray) -> np.ndarray:
        """
        Estimate a minimum-phase impulse response from a band-limited recording.

        Args:
            band_audio: Band-pass filtered audio for a single frequency band.

        Returns:
            Causal impulse response samples aligned to the direct-path peak.
        """
        band_audio = self._sanitize_audio_samples(band_audio)
        if band_audio.size < 8:
            return band_audio

        spectrum = np.fft.rfft(band_audio)
        log_amplitude = np.log(np.abs(spectrum) + 1e-12)
        cepstrum = np.fft.irfft(log_amplitude)
        quefrency_cutoff = max(2, int(0.005 * len(cepstrum)))
        lifter = np.zeros(len(cepstrum), dtype=np.float64)
        lifter[:quefrency_cutoff] = 2.0
        lifter[0] = 1.0
        minimum_phase_log_spectrum = np.fft.rfft(cepstrum * lifter)
        minimum_phase_spectrum = np.exp(minimum_phase_log_spectrum)
        impulse_response = np.fft.irfft(minimum_phase_spectrum, n=len(band_audio))
        impulse_response = np.real(impulse_response)
        impulse_response = self._sanitize_audio_samples(impulse_response)

        peak_index = int(np.argmax(np.abs(impulse_response)))
        impulse_response = impulse_response[peak_index:]
        maximum_length = max(1, int(len(band_audio) * 0.5))
        impulse_response = impulse_response[:maximum_length]

        peak_amplitude = np.max(np.abs(impulse_response))
        if peak_amplitude > 0.0:
            impulse_response = impulse_response / peak_amplitude

        return impulse_response

    def _compute_schroeder_energy_decay_curve(
        self,
        impulse_response: np.ndarray,
        audio_sample_rate_hertz: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Build the Schroeder energy decay curve via backward integration of squared IR samples.

        Args:
            impulse_response: Estimated impulse response for one frequency band.
            audio_sample_rate_hertz: Sample rate in hertz.

        Returns:
            Tuple of (decay curve in dB relative to peak, time axis in seconds).
        """
        impulse_response = self._sanitize_audio_samples(impulse_response)
        if impulse_response.size == 0:
            return np.array([0.0]), np.array([0.0])

        squared_impulse_response = impulse_response.astype(np.float64) ** 2
        backward_integrated_energy = np.cumsum(squared_impulse_response[::-1])[::-1]
        peak_energy = backward_integrated_energy[0]

        if peak_energy <= 1e-18:
            return np.array([0.0]), np.array([0.0])

        schroeder_decay_curve_decibels = 10.0 * np.log10(
            backward_integrated_energy / peak_energy + 1e-12
        )
        schroeder_decay_curve_decibels = self._sanitize_audio_samples(
            schroeder_decay_curve_decibels
        )
        time_axis_seconds = (
            np.arange(len(schroeder_decay_curve_decibels), dtype=np.float64)
            / audio_sample_rate_hertz
        )
        maximum_samples = int(
            IMPULSE_RESPONSE_MAXIMUM_DURATION_SECONDS * audio_sample_rate_hertz
        )
        if maximum_samples > 0 and len(time_axis_seconds) > maximum_samples:
            schroeder_decay_curve_decibels = schroeder_decay_curve_decibels[:maximum_samples]
            time_axis_seconds = time_axis_seconds[:maximum_samples]

        return schroeder_decay_curve_decibels, time_axis_seconds

    def _calculate_reverberation_time_from_decay_curve(
        self,
        schroeder_decay_curve_decibels: np.ndarray,
        time_axis_seconds: np.ndarray,
    ) -> float:
        """
        Fit RT60 by extrapolating the linear decay slope between -5 dB and -25 dB.

        Args:
            schroeder_decay_curve_decibels: Schroeder EDC in decibels relative to peak.
            time_axis_seconds: Time coordinates aligned to the decay curve.

        Returns:
            Estimated RT60 in seconds, or 0.0 when a stable slope cannot be fit.
        """
        decay_region_mask = (
            (schroeder_decay_curve_decibels <= SCHROEDER_DECAY_FIT_LOWER_DECIBELS)
            & (schroeder_decay_curve_decibels >= SCHROEDER_DECAY_FIT_UPPER_DECIBELS)
        )
        decay_times = time_axis_seconds[decay_region_mask]
        decay_levels_decibels = schroeder_decay_curve_decibels[decay_region_mask]

        if decay_times.size < 2:
            return 0.0

        decay_slope, _ = np.polyfit(decay_times, decay_levels_decibels, deg=1)
        if decay_slope >= 0.0 or np.isnan(decay_slope):
            return 0.0

        reverberation_time_seconds = -60.0 / decay_slope
        if np.isnan(reverberation_time_seconds) or reverberation_time_seconds < 0.0:
            return 0.0

        return float(reverberation_time_seconds)

    def _bandpass_filter_octave_band(
        self,
        audio_samples: np.ndarray,
        audio_sample_rate_hertz: int,
        center_frequency_hertz: float,
    ) -> np.ndarray:
        """
        Apply a fourth-order Butterworth band-pass filter for one octave band.

        Args:
            audio_samples: Input waveform.
            audio_sample_rate_hertz: Sample rate in hertz.
            center_frequency_hertz: Geometric center of the octave band.

        Returns:
            Band-pass filtered audio samples.
        """
        bandwidth_factor = 2.0 ** (0.5 / 2.0)
        low_cutoff_hertz = center_frequency_hertz / bandwidth_factor
        high_cutoff_hertz = center_frequency_hertz * bandwidth_factor
        nyquist_frequency_hertz = audio_sample_rate_hertz / 2.0
        low_normalized = low_cutoff_hertz / nyquist_frequency_hertz
        high_normalized = high_cutoff_hertz / nyquist_frequency_hertz
        low_normalized = max(low_normalized, 1e-4)
        high_normalized = min(high_normalized, 0.999)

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

    def _extract_fundamental_frequency_contour(
        self,
        audio_samples: np.ndarray,
        audio_sample_rate_hertz: int,
        frame_count: int,
    ) -> np.ndarray:
        """
        Extract F0 with pYIN in absolute hertz for downstream resynthesis.

        Unvoiced or undefined frames are set to 0.0 Hz to satisfy downstream constraints.

        Args:
            audio_samples: Mono audio waveform.
            audio_sample_rate_hertz: Sample rate in hertz.
            frame_count: Expected number of analysis frames for alignment.

        Returns:
            Fundamental frequency contour in hertz with length equal to frame_count.
        """
        if frame_count <= 0:
            return np.array([0.0], dtype=np.float64)

        fundamental_frequency_hertz, voiced_flag, _ = librosa.pyin(
            y=audio_samples,
            fmin=MINIMUM_FUNDAMENTAL_FREQUENCY_HERTZ,
            fmax=MAXIMUM_FUNDAMENTAL_FREQUENCY_HERTZ,
            sr=audio_sample_rate_hertz,
            frame_length=self._frame_length_samples,
            hop_length=self._hop_length_samples,
        )
        fundamental_frequency_hertz = self._sanitize_audio_samples(
            np.asarray(fundamental_frequency_hertz, dtype=np.float64)
        )
        voiced_flag = np.asarray(voiced_flag, dtype=bool)

        if fundamental_frequency_hertz.size < frame_count:
            padding_length = frame_count - fundamental_frequency_hertz.size
            fundamental_frequency_hertz = np.pad(
                fundamental_frequency_hertz,
                (0, padding_length),
                mode="constant",
                constant_values=0.0,
            )
            voiced_flag = np.pad(
                voiced_flag,
                (0, padding_length),
                mode="constant",
                constant_values=False,
            )
        else:
            fundamental_frequency_hertz = fundamental_frequency_hertz[:frame_count]
            voiced_flag = voiced_flag[:frame_count]

        fundamental_frequency_hertz[~voiced_flag] = 0.0
        fundamental_frequency_hertz = np.clip(
            fundamental_frequency_hertz,
            a_min=0.0,
            a_max=None,
        )
        return self._sanitize_audio_samples(fundamental_frequency_hertz)

    def _calculate_short_time_energy_levels(
        self,
        audio_samples: np.ndarray,
        audio_sample_rate_hertz: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute per-frame RMS and peak energy envelopes.

        Args:
            audio_samples: Mono audio waveform.
            audio_sample_rate_hertz: Sample rate in hertz.

        Returns:
            Tuple of (RMS energy per frame, peak energy per frame).
        """
        frames = librosa.util.frame(
            x=audio_samples,
            frame_length=self._frame_length_samples,
            hop_length=self._hop_length_samples,
            axis=0,
        )
        if frames.size == 0:
            return np.array([0.0], dtype=np.float64), np.array([0.0], dtype=np.float64)

        energy_root_mean_square = np.sqrt(np.mean(frames**2, axis=0))
        energy_peak = np.max(np.abs(frames), axis=0)
        energy_root_mean_square = self._sanitize_audio_samples(energy_root_mean_square)
        energy_peak = self._sanitize_audio_samples(energy_peak)
        return energy_root_mean_square, energy_peak

    def _downsample_prosody_series(
        self,
        fundamental_frequency_hertz: np.ndarray,
        energy_root_mean_square: np.ndarray,
        energy_peak: np.ndarray,
        frame_timestamps_seconds: np.ndarray,
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        """
        Decimate prosody series while preserving at least one frame.

        Args:
            fundamental_frequency_hertz: F0 contour in hertz.
            energy_root_mean_square: RMS energy envelope.
            energy_peak: Peak energy envelope.
            frame_timestamps_seconds: Frame center timestamps in seconds.

        Returns:
            Downsampled (F0, RMS, peak, timestamps) as Python lists.
        """
        downsample_indices = np.arange(
            0,
            len(frame_timestamps_seconds),
            self._prosody_downsample_factor,
            dtype=int,
        )
        if downsample_indices.size == 0:
            downsample_indices = np.array([0], dtype=int)

        return (
            self._numpy_array_to_float_list(
                fundamental_frequency_hertz[downsample_indices]
            ),
            self._numpy_array_to_float_list(energy_root_mean_square[downsample_indices]),
            self._numpy_array_to_float_list(energy_peak[downsample_indices]),
            self._numpy_array_to_float_list(frame_timestamps_seconds[downsample_indices]),
        )

    def _count_analysis_frames(self, audio_samples: np.ndarray) -> int:
        """Return the number of STFT frames for the configured hop length."""
        if audio_samples.size < self._frame_length_samples:
            return 1
        return 1 + (audio_samples.size - self._frame_length_samples) // self._hop_length_samples

    def _resolve_series_length(
        self,
        frame_timestamps_seconds: np.ndarray,
        fundamental_frequency_hertz: np.ndarray,
        energy_root_mean_square: np.ndarray,
        energy_peak: np.ndarray,
    ) -> int:
        """Align prosody series to a common minimum length of at least one frame."""
        series_length = min(
            len(frame_timestamps_seconds),
            len(fundamental_frequency_hertz),
            len(energy_root_mean_square),
            len(energy_peak),
        )
        return max(series_length, 1)

    @staticmethod
    def _sanitize_audio_samples(audio_samples: np.ndarray) -> np.ndarray:
        """
        Replace NaN and infinite values with zeros.

        Args:
            audio_samples: Input numeric array.

        Returns:
            Sanitized array of the same shape.
        """
        sanitized = np.nan_to_num(
            audio_samples,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        return np.asarray(sanitized, dtype=np.float64)

    @staticmethod
    def _numpy_array_to_float_list(values: np.ndarray) -> list[float]:
        """Convert a numeric array into a strict list of finite Python floats."""
        sanitized_values = AcousticFeatureExtractor._sanitize_audio_samples(values)
        return [float(value) for value in sanitized_values.tolist()]
