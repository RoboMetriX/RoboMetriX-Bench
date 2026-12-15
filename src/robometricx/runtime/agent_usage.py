from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ValidationError

from robometricx.config.base import NonNegativeInt
from robometricx.config.models.policy import CacheTtl, ModelPricing, TokenPrices


class _CacheWrites(BaseModel):
    ttl_5m_tokens: NonNegativeInt | None = None
    ttl_30m_tokens: NonNegativeInt | None = None
    ttl_1h_tokens: NonNegativeInt | None = None
    ttl_12h_tokens: NonNegativeInt | None = None

    def by_ttl(self) -> dict[CacheTtl, int]:
        counts: dict[CacheTtl, int | None] = {
            "5m": self.ttl_5m_tokens,
            "30m": self.ttl_30m_tokens,
            "1h": self.ttl_1h_tokens,
            "12h": self.ttl_12h_tokens,
        }
        return {ttl: count for ttl, count in counts.items() if count is not None}


class _InputDetails(BaseModel):
    cached_tokens: NonNegativeInt | None = None
    cache_write_tokens: NonNegativeInt | None = None
    cache_write_tokens_details: _CacheWrites | None = None


class _OutputDetails(BaseModel):
    reasoning_tokens: NonNegativeInt | None = None


class _ResponseUsage(BaseModel):
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    input_tokens_details: _InputDetails | None = None
    output_tokens_details: _OutputDetails | None = None


@dataclass
class _TokenTotals:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    cache_write_tokens_by_ttl: dict[CacheTtl, int] = field(default_factory=dict)
    output_tokens: int = 0
    reasoning_tokens: int = 0


class AgentUsage:
    def __init__(self, pricing: ModelPricing | None) -> None:
        self._pricing = pricing
        self._tokens = _TokenTotals()
        self._requests = 0
        self._successful_requests = 0
        self._call_complete = True
        self._requests_with_usage = 0
        self._priced_requests = 0
        self._estimated_amount = Decimal(0)
        self._unpriced_reasons: set[str] = set()

    def record(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "http_request":
            self._requests += 1
            self._call_complete = False
        elif kind == "http_response":
            self._successful_requests += 1
            self._call_complete = True
            try:
                usage = _ResponseUsage.model_validate(data["usage"])
            except ValidationError:
                return
            self._requests_with_usage += 1
            totals = self._tokens
            totals.input_tokens += usage.input_tokens
            totals.output_tokens += usage.output_tokens
            details = usage.input_tokens_details
            if details is not None:
                totals.cached_input_tokens += details.cached_tokens or 0
                totals.cache_write_tokens += details.cache_write_tokens or 0
                writes = details.cache_write_tokens_details
                if writes is not None:
                    for ttl, count in writes.by_ttl().items():
                        totals.cache_write_tokens_by_ttl[ttl] = totals.cache_write_tokens_by_ttl.get(ttl, 0) + count
            if usage.output_tokens_details is not None:
                totals.reasoning_tokens += usage.output_tokens_details.reasoning_tokens or 0
            amount = self._price(usage, data.get("service_tier"))
            if amount is not None:
                self._priced_requests += 1
                self._estimated_amount += amount

    def _price(self, usage: _ResponseUsage, service_tier: str | None) -> Decimal | None:
        pricing = self._pricing
        details = usage.input_tokens_details
        if pricing is None:
            return None
        if details is None or details.cached_tokens is None:
            self._unpriced_reasons.add("input_token_details_missing")
            return None
        if service_tier is not None and service_tier != pricing.service_tier:
            self._unpriced_reasons.add("service_tier_mismatch")
            return None
        prices: TokenPrices = pricing
        if pricing.long_context is not None and usage.input_tokens > pricing.long_context.threshold_tokens:
            prices = pricing.long_context
        write_tokens = details.cache_write_tokens
        if write_tokens is None:
            if prices.cache_write_per_million:
                self._unpriced_reasons.add("input_token_details_missing")
                return None
            write_tokens = 0
        writes = details.cache_write_tokens_details.by_ttl() if details.cache_write_tokens_details is not None else {}
        if write_tokens and not writes:
            self._unpriced_reasons.add("cache_write_details_missing")
            return None
        ordinary_input_tokens = usage.input_tokens - details.cached_tokens - write_tokens
        if ordinary_input_tokens < 0 or write_tokens != sum(writes.values()):
            self._unpriced_reasons.add("input_token_details_invalid")
            return None
        if any(count and ttl not in prices.cache_write_per_million for ttl, count in writes.items()):
            self._unpriced_reasons.add("cache_write_pricing_missing")
            return None
        counts_and_rates = [
            (ordinary_input_tokens, prices.input_per_million),
            (details.cached_tokens, prices.cached_input_per_million),
            (usage.output_tokens, prices.output_per_million),
        ]
        counts_and_rates.extend((count, prices.cache_write_per_million[ttl]) for ttl, count in writes.items() if count)
        return sum((count * Decimal(str(rate)) for count, rate in counts_and_rates), Decimal(0)) / 1_000_000

    def summary(self) -> dict[str, Any]:
        pricing = self._pricing
        return {
            "usage": {
                **asdict(self._tokens),
                "total_tokens": self._tokens.input_tokens + self._tokens.output_tokens,
                "requests": self._requests,
                "successful_requests": self._successful_requests,
                "requests_with_usage": self._requests_with_usage,
                "complete": self._call_complete and self._successful_requests == self._requests_with_usage,
            },
            "cost": {
                "estimated_amount": (
                    float(self._estimated_amount)
                    if pricing is not None and (self._priced_requests or not self._requests) else None
                ),
                "currency": pricing.currency if pricing is not None else None,
                "priced_requests": self._priced_requests,
                "complete": (
                    pricing is not None and self._call_complete
                    and self._successful_requests == self._priced_requests
                ),
                "unpriced_reasons": sorted(self._unpriced_reasons),
            },
        }
