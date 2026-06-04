"""Prosody data contract."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ProsodyProfile(BaseModel):
    """Describes time-varying prosodic characteristics at a reduced temporal resolution."""

    model_config = ConfigDict(strict=True, extra="forbid")

    fundamental_frequency_hertz_downsampled: Annotated[
        list[float],
        Field(
            min_length=1,
            description="Downsampled fundamental frequency (F0) contour in hertz.",
        ),
    ]
    energy_root_mean_square_downsampled: Annotated[
        list[float],
        Field(
            min_length=1,
            description="Downsampled short-time RMS energy envelope.",
        ),
    ]
    energy_peak_downsampled: Annotated[
        list[float],
        Field(
            min_length=1,
            description="Downsampled short-time peak energy envelope.",
        ),
    ]
    frame_timestamps_seconds: Annotated[
        list[float],
        Field(
            min_length=1,
            description="Timestamps in seconds aligned to each downsampled prosody frame.",
        ),
    ]

    @model_validator(mode="after")
    def validate_prosody_series_have_matching_lengths(self) -> ProsodyProfile:
        series_lengths = {
            len(self.fundamental_frequency_hertz_downsampled),
            len(self.energy_root_mean_square_downsampled),
            len(self.energy_peak_downsampled),
            len(self.frame_timestamps_seconds),
        }
        if len(series_lengths) != 1:
            raise ValueError(
                "fundamental_frequency_hertz_downsampled, "
                "energy_root_mean_square_downsampled, "
                "energy_peak_downsampled, and "
                "frame_timestamps_seconds must share the same length."
            )
        return self

    @field_validator("fundamental_frequency_hertz_downsampled")
    @classmethod
    def validate_fundamental_frequencies_are_non_negative(
        cls,
        fundamental_frequency_hertz_downsampled: list[float],
    ) -> list[float]:
        if any(
            fundamental_frequency_hertz < 0.0
            for fundamental_frequency_hertz in fundamental_frequency_hertz_downsampled
        ):
            raise ValueError(
                "fundamental_frequency_hertz_downsampled must not contain negative values."
            )
        return fundamental_frequency_hertz_downsampled

    @field_validator("energy_root_mean_square_downsampled", "energy_peak_downsampled")
    @classmethod
    def validate_energy_metrics_are_non_negative(cls, energy_values: list[float]) -> list[float]:
        if any(energy_value < 0.0 for energy_value in energy_values):
            raise ValueError("energy metrics must not contain negative values.")
        return energy_values

    @field_validator("frame_timestamps_seconds")
    @classmethod
    def validate_frame_timestamps_are_monotonic_non_negative(
        cls,
        frame_timestamps_seconds: list[float],
    ) -> list[float]:
        if any(timestamp_seconds < 0.0 for timestamp_seconds in frame_timestamps_seconds):
            raise ValueError("frame_timestamps_seconds must not contain negative values.")
        for previous_index in range(1, len(frame_timestamps_seconds)):
            if (
                frame_timestamps_seconds[previous_index]
                < frame_timestamps_seconds[previous_index - 1]
            ):
                raise ValueError("frame_timestamps_seconds must be monotonically non-decreasing.")
        return frame_timestamps_seconds
