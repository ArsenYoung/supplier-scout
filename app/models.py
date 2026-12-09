from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import (
    AnyHttpUrl,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
)

DEFAULT_MAX_SOURCE_CHARS = 12_000


class SourceDocument(BaseModel):
    id: str
    url: AnyHttpUrl
    title: str | None = None
    content: str

    @field_validator("id", "content")
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


def source_excerpt(source: SourceDocument, max_source_chars: int) -> tuple[str, str]:
    limit = max(0, max_source_chars)
    title = (source.title or "")[:limit]
    return title, source.content[:limit - len(title)]


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


class SearchRequest(BaseModel):
    product: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    region: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class EvidenceQuote(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    field: Literal[
        "name", "product", "product_match", "is_b2b", "location", "location_matches_region",
        "delivery_regions", "delivery_to_target", "phone", "email", "website", "price",
        "min_order", "delivery_terms",
    ]
    quote: str


class Evidence(EvidenceQuote):
    source_id: str


class SupplierDetails(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    name: str
    product: str
    product_match: Literal["exact", "related", "mismatch"] | None
    is_b2b: bool | None
    location: str | None
    delivery_regions: str | None
    phone: str | None
    email: str | None
    website: str | None
    price: str | None
    min_order: str | None
    delivery_terms: str | None

    @field_validator("name", "product")
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value


class SupplierFacts(SupplierDetails):
    location_matches_region: bool | None
    delivery_to_target: Literal["confirmed", "not_served"] | None


class SupplierCandidate(SupplierFacts):
    source_id: str
    source_url: AnyHttpUrl
    evidence: list[Evidence]


class GeoStatus(StrEnum):
    DELIVERY_CONFIRMED = "delivery_confirmed"
    LOCAL_DELIVERY_UNKNOWN = "local_delivery_unknown"
    NEEDS_CLARIFICATION = "needs_clarification"


class Supplier(SupplierDetails):
    product_match: Literal["exact", "related"]
    is_b2b: Literal[True]
    website: AnyHttpUrl | None
    evidence: list[Evidence]
    sources: dict[str, AnyHttpUrl]
    geo_status: GeoStatus
    contact_available: bool


class RecommendedSupplier(Supplier):
    recommendation: str


class SearchWarning(StrEnum):
    TAVILY_ERROR = "tavily_error"
    TAVILY_LIMIT = "tavily_limit"
    GEMINI_ERROR = "gemini_error"
    GEMINI_LIMIT = "gemini_limit"
    EXTRACTION_ERROR = "extraction_error"
    DEADLINE_EXCEEDED = "deadline_exceeded"


class SearchResult(BaseModel):
    status: Literal["success", "partial", "failed"]
    suppliers: list[RecommendedSupplier]
    warnings: list[SearchWarning]
    retrieved_at: AwareDatetime
    duration_ms: int = Field(ge=0)

    @field_validator("retrieved_at")
    @classmethod
    def normalize_retrieved_at(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)
