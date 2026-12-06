import json
from collections.abc import Sequence
from hashlib import sha256

from app.models import GeoStatus, Supplier, normalize_whitespace

_GEO_PRIORITY = {
    GeoStatus.DELIVERY_CONFIRMED: 0,
    GeoStatus.LOCAL_DELIVERY_UNKNOWN: 1,
    GeoStatus.NEEDS_CLARIFICATION: 2,
}
_COMMERCIAL_PROMPTS = {
    "price": "Уточните цену.",
    "min_order": "Уточните минимальный заказ.",
    "delivery_terms": "Уточните условия доставки.",
}


def _missing_commercial_prompts(supplier: Supplier) -> list[str]:
    return [
        prompt
        for field, prompt in _COMMERCIAL_PROMPTS.items()
        if not (getattr(supplier, field) or "").strip()
    ]


def _tie_break_key(supplier: Supplier) -> tuple[str, str, tuple[str, ...], bytes]:
    source_urls = {source_id: str(url) for source_id, url in supplier.sources.items()}
    evidence = sorted(
        (source_urls.get(item.source_id, ""), item.field, item.quote)
        for item in supplier.evidence
    )
    facts = supplier.model_dump(mode="json", exclude={"sources", "evidence"})
    # A content digest breaks ties without giving an order to individual prices.
    content = json.dumps((facts, evidence), ensure_ascii=False, sort_keys=True)
    return (
        normalize_whitespace(supplier.name).casefold(),
        normalize_whitespace(supplier.product).casefold(),
        tuple(sorted(source_urls.values())),
        sha256(content.encode("utf-8")).digest(),
    )


def _ranking_key(
    supplier: Supplier,
) -> tuple[bool, int, bool, int, tuple[str, str, tuple[str, ...], bytes]]:
    return (
        supplier.product_match != "exact",
        _GEO_PRIORITY[supplier.geo_status],
        not supplier.contact_available,
        len(_missing_commercial_prompts(supplier)),
        _tie_break_key(supplier),
    )


def rank_suppliers(suppliers: Sequence[Supplier]) -> list[Supplier]:
    """Return a ranked list of validated suppliers."""
    return sorted(suppliers, key=_ranking_key)


def build_recommendation(supplier: Supplier) -> str:
    """Suggest how to follow up on a validated supplier."""
    exact = supplier.product_match == "exact"
    delivery_confirmed = supplier.geo_status == GeoStatus.DELIVERY_CONFIRMED

    prompts = []
    if exact and delivery_confirmed and supplier.contact_available:
        prompts.append("Приоритетный кандидат для связи.")
    if not delivery_confirmed:
        prompts.append("Уточните возможность доставки в ваш регион.")
    if not exact:
        prompts.append("Уточните характеристики товара.")
    if not supplier.contact_available:
        prompts.append("Проверьте исходную страницу, чтобы найти способ связи.")
    prompts.extend(_missing_commercial_prompts(supplier))
    return " ".join(prompts)
