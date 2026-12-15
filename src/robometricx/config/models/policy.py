"""Settings for the project-local Direct EEF Agent."""

import os
from typing import Annotated, Literal

from pydantic import Field, SecretStr
from robometricx.policies.direct_eef import API_KEY_ENV

from robometricx.config.base import (
    FrozenModel, Name, NonNegativeFloat, NonNegativeInt, PositiveFloat, PositiveInt,
)

ImageHistory = Literal["recent", "full"]
PlanningMode = Literal["independent", "joint"]
CacheTtl = Literal["5m", "30m", "1h", "12h"]


def _environment_api_key() -> SecretStr:
    if key := os.environ.get(API_KEY_ENV):
        return SecretStr(key)
    raise ValueError(f"export {API_KEY_ENV}")


class TokenPrices(FrozenModel):
    input_per_million: NonNegativeFloat
    cached_input_per_million: NonNegativeFloat
    cache_write_per_million: dict[CacheTtl, NonNegativeFloat]
    output_per_million: NonNegativeFloat


class LongContextPricing(TokenPrices):
    threshold_tokens: PositiveInt


class ModelPricing(TokenPrices):
    currency: Annotated[str, Field(pattern=r"^[A-Z]{3}$")]
    service_tier: Name
    long_context: LongContextPricing | None = None


class DirectEefConfig(FrozenModel):
    planning_mode: PlanningMode = "joint"
    policy_name: Literal["Direct EEF Agent"]
    api_protocol: Literal["responses", "chat_completions"] = "responses"
    base_url: Annotated[str, Field(pattern=r"^https?://[^\s]+$")]
    api_key: SecretStr = Field(default_factory=_environment_api_key)
    model: Name
    reasoning_effort: Name | None
    image_history: ImageHistory
    max_llm_calls: NonNegativeInt
    timeout_s: PositiveFloat
    max_retries: NonNegativeInt
    camera_map: Annotated[dict[Name, Name], Field(min_length=1)]
    pricing: ModelPricing | None = None
