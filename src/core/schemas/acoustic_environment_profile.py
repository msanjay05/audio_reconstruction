"""Acoustic environment data contract."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator


class AcousticEnvironmentProfile(BaseModel):
    """Describes the stationary acoustic environment of a captured audio segment."""

    model_config = ConfigDict(strict=True, extra="forbid")

    reverberation_time_seconds_by_frequency_band: Annotated[
        list[float],
        Field(
            min_length=1,
            description=(
                "RT60 decay times in seconds, ordered from low to high frequency bands."
            ),
        ),
    ]
    noise_floor_decibels_mean: Annotated[
        float,
        Field(description="Mean noise floor level in decibels relative to full scale."),
    ]
    noise_floor_decibels_standard_deviation: Annotated[
        float,
        Field(
            ge=0.0,
            description="Standard deviation of noise floor measurements in decibels.",
        ),
    ]
    audio_sample_rate_hertz: Annotated[
        int,
        Field(gt=0, description="Sample rate of the source audio used to derive this profile."),
    ]

    @field_validator("reverberation_time_seconds_by_frequency_band")
    @classmethod
    def validate_reverberation_times_are_non_negative(
        cls,
        reverberation_time_seconds_by_frequency_band: list[float],
    ) -> list[float]:
        if any(
            reverberation_time_seconds < 0.0
            for reverberation_time_seconds in reverberation_time_seconds_by_frequency_band
        ):
            raise ValueError(
                "reverberation_time_seconds_by_frequency_band must not contain negative values."
            )
        return reverberation_time_seconds_by_frequency_band
