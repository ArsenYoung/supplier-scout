from typing import Annotated, Literal

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, StringConstraints, field_validator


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


class SupplierFacts(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    name: str
    product: str
    product_match: Literal["exact", "related", "mismatch"] | None
    is_b2b: bool | None
    location: str | None
    location_matches_region: bool | None
    delivery_regions: str | None
    delivery_to_target: Literal["confirmed", "not_served"] | None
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


class SupplierCandidate(SupplierFacts):
    source_id: str
    source_url: AnyHttpUrl
    evidence: list[Evidence]
