"""Minimal evidence validation for Supplier Scout MVP."""

from collections import Counter, defaultdict
from collections.abc import Sequence

from app.domain.validation import (
    _contains,
    _http_url,
    phone_key,
    email_key,
)
from app.models import (
    DEFAULT_MAX_SOURCE_CHARS,
    Evidence,
    GeoStatus,
    SearchRequest,
    SourceDocument,
    Supplier,
    SupplierCandidate,
    normalize_whitespace,
    source_excerpt,
)


OPTIONAL_FIELDS = (
    "location",
    "phone",
    "email",
    "website",
    "price",
    "min_order",
    "delivery_regions",
    "delivery_terms",
)

FORMAT_CHECKS = {
    "phone": phone_key,
    "email": email_key,
    "website": _http_url,
}


def _norm(value):
    return normalize_whitespace(value).casefold()


def _validate(candidate, source, request, title, content):
    if (
        candidate.source_id != source.id
        or candidate.source_url != source.url
    ):
        return "source_mismatch"

    if (
        candidate.is_b2b is not True
        or candidate.product_match not in ("exact", "related")
    ):
        return "b2b_or_product_mismatch"

    if (
        candidate.product_match == "related"
        and not _contains(candidate.product, request.product)
    ):
        return "related_product_mismatch"

    texts = (_norm(title), _norm(content))
    evidence = defaultdict(list)

    for item in candidate.evidence:
        quote = _norm(item.quote)
        if (
            item.source_id == source.id
            and quote
            and any(quote in text for text in texts)
        ):
            evidence[item.field].append(item)

    def matching(field):
        value = getattr(candidate, field)
        if not value:
            return []
        return [
            item for item in evidence[field]
            if _contains(item.quote, str(value))
        ]

    supported = {
        "name": matching("name"),
        "product": matching("product"),
        "is_b2b": evidence["is_b2b"],
    }

    if not supported["product"] and _contains(
        title, candidate.product
    ):
        supported["product"] = [
            Evidence(
                field="product",
                quote=title,
                source_id=source.id,
            )
        ]

    if (
        not supported["is_b2b"]
        and _contains(title, candidate.name)
        and _contains(title, candidate.product)
        and _contains(title, "оптом")
    ):
        supported["is_b2b"] = [
            Evidence(
                field="is_b2b",
                quote=title,
                source_id=source.id,
            )
        ]

    if not all(supported.values()):
        return "missing_required_evidence"

    supported["product_match"] = evidence["product_match"]
    values = {}

    for field in OPTIONAL_FIELDS:
        value = getattr(candidate, field)
        quotes = matching(field)
        check = FORMAT_CHECKS.get(field)

        if value and quotes and (
            check is None or check(str(value)) is not None
        ):
            values[field] = value
            supported[field] = quotes
        else:
            values[field] = None

    delivery = evidence["delivery_to_target"]

    if candidate.delivery_to_target == "not_served" and delivery:
        return "region_excluded"

    if candidate.delivery_to_target == "confirmed" and delivery:
        geo = GeoStatus.DELIVERY_CONFIRMED
        supported["delivery_to_target"] = delivery

    elif (
        candidate.location_matches_region is True
        and values["location"]
        and evidence["location_matches_region"]
    ):
        geo = GeoStatus.LOCAL_DELIVERY_UNKNOWN
        supported["location_matches_region"] = (
            evidence["location_matches_region"]
        )

    else:
        geo = GeoStatus.NEEDS_CLARIFICATION

    return Supplier(
        name=candidate.name,
        product=candidate.product,
        product_match=candidate.product_match,
        is_b2b=True,
        **values,
        sources={source.id: source.url},
        evidence=[
            item.model_copy()
            for items in supported.values()
            for item in items
        ],
        geo_status=geo,
        contact_available=bool(
            values["phone"] or values["email"]
        ),
    )


def validate_suppliers_with_rejections(
    candidates: Sequence[SupplierCandidate],
    source: SourceDocument,
    request: SearchRequest,
    *,
    max_source_chars: int = DEFAULT_MAX_SOURCE_CHARS,
) -> tuple[list[Supplier], Counter[str]]:
    title, content = source_excerpt(source, max_source_chars)
    suppliers = []
    rejections = Counter()

    for candidate in candidates:
        result = _validate(
            candidate, source, request, title, content
        )
        if isinstance(result, str):
            rejections[result] += 1
        else:
            suppliers.append(result)

    return suppliers, rejections


def validate_suppliers(
    candidates: Sequence[SupplierCandidate],
    source: SourceDocument,
    request: SearchRequest,
    *,
    max_source_chars: int = DEFAULT_MAX_SOURCE_CHARS,
) -> list[Supplier]:
    suppliers, _ = validate_suppliers_with_rejections(
        candidates, source, request,
        max_source_chars=max_source_chars,
    )
    return suppliers
