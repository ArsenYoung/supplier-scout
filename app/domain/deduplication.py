import json
import re
from collections import defaultdict
from collections.abc import Iterator, Sequence

from pydantic import AnyHttpUrl

from app.domain.validation import contact_evidence, email_key, phone_key
from app.models import Evidence, GeoStatus, Supplier, normalize_whitespace

_CONTACT_FIELDS = ("phone", "email", "website")
_GEO_FIELDS = ("location", "delivery_regions")
_COMMERCIAL_FIELDS = ("price", "min_order", "delivery_terms")
_REQUIRED_FIELDS = ("name", "product", "product_match", "is_b2b")
_OFFICIAL_SITE_LABEL = re.compile(r"\bофициальный сайт\b")
_STATUS_FIELDS = {
    GeoStatus.DELIVERY_CONFIRMED: "delivery_to_target",
    GeoStatus.LOCAL_DELIVERY_UNKNOWN: "location_matches_region",
}

type ValueKey = str | tuple[str, str]
type Identifier = tuple[str, ValueKey]


def _text_key(value: str) -> str:
    return normalize_whitespace(value).casefold()


def _value_key(field: str, value: str | AnyHttpUrl) -> ValueKey:
    text = str(value)
    if field == "phone":
        return phone_key(text.strip()) or text
    if field == "email":
        return email_key(text.strip()) or text
    if field == "website":
        return text
    return _text_key(text)


def _offer_key(supplier: Supplier) -> tuple[str | None, ...]:
    commercial = (supplier.price, supplier.min_order, supplier.delivery_terms)
    return (
        _text_key(supplier.name),
        _text_key(supplier.product),
        supplier.product_match,
        *(_text_key(value) if value is not None else None for value in commercial),
    )


def _field_evidence(supplier: Supplier, field: str) -> list[Evidence]:
    return [
        item for item in supplier.evidence
        if item.field == field and item.source_id in supplier.sources and item.quote.strip()
    ]


def _contact_support(supplier: Supplier, field: str) -> tuple[list[Evidence], bool]:
    value = getattr(supplier, field)
    if value is None:
        return [], False
    evidence = _field_evidence(supplier, field)
    return contact_evidence(
        field, str(value), supplier.name, evidence,
        [normalize_whitespace(item.quote) for item in evidence],
    )


def _identifiers(supplier: Supplier) -> set[Identifier]:
    identifiers = set()
    for field in _CONTACT_FIELDS:
        value = getattr(supplier, field)
        evidence, _ = _contact_support(supplier, field)
        if field == "website":
            evidence = [item for item in evidence if _OFFICIAL_SITE_LABEL.search(_text_key(item.quote))]
        if value is not None and evidence:
            identifiers.add((field, _value_key(field, value)))
    return identifiers


def _components(identifiers: list[set[Identifier]]) -> Iterator[list[int]]:
    pending = set(range(len(identifiers)))
    while pending:
        first = min(pending)
        pending.remove(first)
        group = [first]
        for index in group:
            matches = {other for other in pending if identifiers[index] & identifiers[other]}
            pending.difference_update(matches)
            group.extend(sorted(matches))
        yield group


def _shared_sources_agree_on_product_quotes(suppliers: Sequence[Supplier]) -> bool:
    first_quotes_by_url: dict[AnyHttpUrl, set[str]] = {}
    for supplier in suppliers:
        quotes_by_url: dict[AnyHttpUrl, set[str]] = {
            url: set() for url in supplier.sources.values()
        }
        for item in _field_evidence(supplier, "product"):
            url = supplier.sources[item.source_id]
            quotes_by_url[url].add(normalize_whitespace(item.quote))
        for url, quotes in quotes_by_url.items():
            first_quotes = first_quotes_by_url.get(url)
            if first_quotes is not None and (not quotes or quotes != first_quotes):
                return False
            first_quotes_by_url[url] = quotes
    return True


def _merge(suppliers: list[Supplier]) -> Supplier | None:
    if not _shared_sources_agree_on_product_quotes(suppliers):
        return None

    sources = {}
    for supplier in suppliers:
        for source_id, url in supplier.sources.items():
            if source_id in sources and sources[source_id] != url:
                return None
            sources[source_id] = url

    base = suppliers[0]
    evidence = [
        item for supplier in suppliers
        for field in _REQUIRED_FIELDS + _COMMERCIAL_FIELDS
        if getattr(supplier, field) is not None
        for item in _field_evidence(supplier, field)
    ]
    values = {}
    conflicting_fields = set()
    for field in _CONTACT_FIELDS + _GEO_FIELDS:
        matching = {}
        for supplier in suppliers:
            value = getattr(supplier, field)
            if value is None:
                continue
            if field in _CONTACT_FIELDS:
                quotes, _ = _contact_support(supplier, field)
            else:
                quotes = _field_evidence(supplier, field)
            if quotes:
                _, collected = matching.setdefault(_value_key(field, value), (value, []))
                collected.extend(quotes)

        values[field] = None
        if len(matching) > 1:
            conflicting_fields.add(field)
        elif matching:
            values[field], retained = next(iter(matching.values()))
            evidence.extend(retained)

    status = base.geo_status
    if conflicting_fields.intersection(_GEO_FIELDS) or any(row.geo_status != status for row in suppliers):
        status = GeoStatus.NEEDS_CLARIFICATION
    if status in _STATUS_FIELDS:
        evidence.extend(
            item for supplier in suppliers for item in _field_evidence(supplier, _STATUS_FIELDS[status])
        )

    unique_evidence = {(item.source_id, item.field, item.quote): item for item in evidence}
    merged = base.model_copy(update={
        **values,
        "sources": dict(sorted(sources.items())),
        "geo_status": status,
        "evidence": [unique_evidence[key] for key in sorted(unique_evidence)],
    })
    _, website_contact = _contact_support(merged, "website")
    merged.contact_available = bool(merged.phone or merged.email or website_contact)
    return merged


def _stable_key(supplier: Supplier) -> str:
    return json.dumps(supplier.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)


def deduplicate_suppliers(suppliers: Sequence[Supplier]) -> list[Supplier]:
    """Merge corroborated records of the same offer without mutating the inputs."""
    by_offer = defaultdict(list)
    for supplier in sorted(suppliers, key=_stable_key):
        by_offer[_offer_key(supplier)].append(supplier)

    result = []
    for rows in by_offer.values():
        identifiers = [_identifiers(row) for row in rows]
        for indices in _components(identifiers):
            group = [rows[index] for index in indices]
            if len(group) > 1 and set.intersection(*(identifiers[index] for index in indices)):
                merged = _merge(group)
                if merged is not None:
                    result.append(merged)
                    continue
            result.extend(group)

    return [supplier.model_copy(deep=True) for supplier in sorted(result, key=_stable_key)]
