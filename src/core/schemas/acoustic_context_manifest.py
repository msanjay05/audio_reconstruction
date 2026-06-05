"""Acoustic context manifest data contract."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.language_detection.xtts_language_codes import SUPPORTED_XTTS_LANGUAGE_CODES

from .acoustic_environment_profile import AcousticEnvironmentProfile
from .prosody_profile import ProsodyProfile


class AcousticContextManifest(BaseModel):
    """Parent contract uniting acoustic environment, prosody, and reconstruction metadata."""

    model_config = ConfigDict(strict=True, extra="forbid")

    manifest_identifier: Annotated[
        UUID,
        Field(default_factory=uuid4, description="Unique identifier for this manifest."),
    ]
    created_at_utc: Annotated[
        datetime,
        Field(
            default_factory=lambda: datetime.now(timezone.utc),
            description="UTC timestamp when this manifest was materialized.",
        ),
    ]
    source_audio_duration_seconds: Annotated[
        float,
        Field(gt=0.0, description="Duration of the source audio segment in seconds."),
    ]
    processing_pipeline_version: Annotated[
        str,
        Field(
            min_length=1,
            description="Semantic version or build label of the pipeline that produced this manifest.",
        ),
    ]
    detected_spoken_language_code: Annotated[
        str,
        Field(
            min_length=2,
            description=(
                "XTTS language code detected from the source recording "
                "(e.g. en, hi). Synthesis uses this language exclusively."
            ),
        ),
    ]
    acoustic_environment_profile: AcousticEnvironmentProfile
    prosody_profile: ProsodyProfile
    source_audio_uri: Annotated[
        Optional[str],
        Field(
            default=None,
            description="Optional URI or path reference to the originating audio asset.",
        ),
    ]
    notes: Annotated[
        Optional[str],
        Field(default=None, description="Optional free-form annotations for downstream consumers."),
    ]

    @field_validator("detected_spoken_language_code")
    @classmethod
    def validate_detected_spoken_language_code_is_supported(
        cls,
        detected_spoken_language_code: str,
    ) -> str:
        normalized_code = detected_spoken_language_code.strip().lower()
        if normalized_code not in SUPPORTED_XTTS_LANGUAGE_CODES:
            raise ValueError(
                f"detected_spoken_language_code '{detected_spoken_language_code}' "
                "is not supported by XTTS v2."
            )
        return normalized_code

    @field_validator("created_at_utc")
    @classmethod
    def validate_created_at_is_timezone_aware(cls, created_at_utc: datetime) -> datetime:
        if created_at_utc.tzinfo is None:
            raise ValueError("created_at_utc must be timezone-aware.")
        return created_at_utc
