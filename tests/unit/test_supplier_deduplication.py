from itertools import permutations

import pytest
from pydantic import AnyHttpUrl

from app.domain.deduplication import deduplicate_suppliers
from app.models import Evidence, GeoStatus, Supplier


def supplier(source_id, *, source_url=None, quotes=None, **fields):
    values = {
        "name": "Сырный двор",
        "product": "моцарелла",
        "product_match": "exact",
        "is_b2b": True,
        "location": None,
        "delivery_regions": None,
        "phone": None,
        "email": None,
        "website": None,
        "price": None,
        "min_order": None,
        "delivery_terms": None,
        "geo_status": GeoStatus.NEEDS_CLARIFICATION,
        **fields,
    }
    name = values["name"]
    product = values["product"]
    evidence = dict.fromkeys(
        ("name", "product", "product_match", "is_b2b"), f"{name}: {product} оптом.",
    )
    for field, label in {
        "phone": "Телефон", "email": "Email", "website": "Официальный сайт",
        "price": "Цена", "min_order": "Минимальный заказ", "delivery_terms": "Условия доставки",
        "location": "Склад", "delivery_regions": "Доставка",
    }.items():
        if values[field]:
            evidence[field] = f"{label} компании {name}: {values[field]}."
    evidence.update(quotes or {})
    return Supplier(
        **values,
        sources={source_id: AnyHttpUrl(source_url or f"https://sources.example/{source_id}")},
        evidence=[
            Evidence(source_id=source_id, field=field, quote=quote)
            for field, quote in evidence.items()
            if quote is not None
        ],
        contact_available=bool(values["phone"] or values["email"]),
    )


@pytest.mark.parametrize(
    ("field", "first_value", "second_value"),
    [
        ("phone", "8 (495) 123-45-67 доб. 19", "+7 495 123-45-67 доб. 19"),
        ("email", "sales@SUPPLIER.example", "sales@supplier.example"),
        ("website", AnyHttpUrl("https://COMPANY.example/wholesale"), AnyHttpUrl("https://company.example/wholesale")),
    ],
)
def test_matching_confirmed_identifiers_merge_and_preserve_original_evidence(field, first_value, second_value):
    first = supplier("a", **{field: first_value})
    second = supplier("b", name="СЫРНЫЙ  ДВОР", **{field: second_value})

    merged, = deduplicate_suppliers([first, second])

    assert merged.sources == first.sources | second.sources
    assert getattr(merged, field) in (first_value, second_value)
    assert {(item.source_id, item.field, item.quote) for item in merged.evidence} == {
        (item.source_id, item.field, item.quote) for row in (first, second) for item in row.evidence
    }


@pytest.mark.parametrize(
    ("first_fields", "second_fields"),
    [
        ({}, {}),
        ({"phone": "+7 495 123-45-67"}, {"name": "Молочный склад", "phone": "+7 495 123-45-67"}),
        ({"phone": "+7 495 123-45-67 доб. 19"}, {"phone": "+7 495 123-45-67 доб. 20"}),
        ({"email": "Sales@supplier.example"}, {"email": "sales@supplier.example"}),
        ({"website": AnyHttpUrl("https://catalog.example/a")}, {"website": AnyHttpUrl("https://catalog.example/b")}),
    ],
)
def test_weak_or_conflicting_identifiers_do_not_merge(first_fields, second_fields):
    first = supplier("a", source_url="https://catalog.example/", **first_fields)
    second = supplier("b", source_url="https://catalog.example/", **second_fields)

    assert len(deduplicate_suppliers([first, second])) == 2


@pytest.mark.parametrize(
    "quote",
    [None, "+7 495 123-45-67", "Сырный двор: +7 495 765-43-21"],
    ids=["missing", "isolated", "different-value"],
)
def test_identifier_without_matching_evidence_does_not_merge(quote):
    first = supplier("a", phone="+7 495 123-45-67")
    second = supplier("b", phone=first.phone, quotes={"phone": quote})

    assert len(deduplicate_suppliers([first, second])) == 2


def test_catalog_website_without_official_site_evidence_does_not_identify_company():
    website = AnyHttpUrl("https://catalog.example/")
    quote = f"Сырный двор в каталоге: {website}."
    rows = [supplier(source_id, website=website, quotes={"website": quote}) for source_id in ("a", "b")]

    assert len(deduplicate_suppliers(rows)) == 2


@pytest.mark.parametrize(
    "other_offer",
    [
        {"price": "450 ₽/кг", "min_order": "от 50 кг"},
        {"price": None, "min_order": "от 10 кг"},
        {"price": "500 ₽/кг", "min_order": "от 10 кг", "delivery_terms": "самовывоз"},
        {"price": "500 ₽/кг", "min_order": "от 10 кг", "product": "чеддер"},
    ],
)
def test_commercial_offers_stay_separate_even_for_same_company(other_offer):
    phone = "+7 495 123-45-67"
    first = supplier("a", phone=phone, price="500 ₽/кг", min_order="от 10 кг")
    second = supplier("b", phone=phone, **other_offer)

    result = deduplicate_suppliers([first, second])

    assert len(result) == 2
    assert first in result and second in result


@pytest.mark.parametrize("second_source_id", ["page", "other"], ids=["same-id", "different-id"])
def test_distinct_batches_on_one_page_stay_separate_with_unknown_commercial_terms(second_source_id):
    page = "https://catalog.example/offers"
    phone = "+7 495 123-45-67"
    first = supplier(
        "page", source_url=page, phone=phone,
        quotes={"product": "Сырный двор: моцарелла оптом, партия А."},
    )
    second = supplier(
        second_source_id, source_url=page, phone=phone,
        quotes={"product": "Сырный двор: моцарелла оптом, партия Б."},
    )

    result = deduplicate_suppliers([first, second])

    assert len(result) == 2
    assert first in result and second in result
    assert deduplicate_suppliers([second, first]) == result
    assert deduplicate_suppliers(result) == result


def test_same_page_duplicates_merge_with_matching_product_quote_sets():
    page = "https://catalog.example/offers"
    phone = "+7 495 123-45-67"
    offer = "Сырный двор: моцарелла оптом, партия А."
    details = "Партия А: моцарелла для пиццы."
    first = supplier("a", source_url=page, phone=phone, quotes={"product": offer})
    second = supplier("b", source_url=page, phone=phone, quotes={"product": details})
    first.evidence.append(Evidence(source_id="a", field="product", quote=details))
    spaced_offer = "  Сырный двор:  моцарелла оптом,\tпартия А. "
    second.evidence.extend([
        Evidence(source_id="b", field="product", quote=spaced_offer),
        Evidence(source_id="b", field="product", quote=details),
    ])

    result = deduplicate_suppliers([first, second])

    merged, = result
    assert merged.sources == first.sources | second.sources
    assert deduplicate_suppliers([second, first]) == result
    assert deduplicate_suppliers(result) == result


def test_same_page_records_with_overlapping_product_quote_sets_stay_separate():
    page = "https://catalog.example/offers"
    phone = "+7 495 123-45-67"
    first = supplier("a", source_url=page, phone=phone)
    second = supplier("b", source_url=page, phone=phone)
    second.evidence.append(Evidence(
        source_id="b", field="product", quote="Сырный двор: моцарелла, партия Б.",
    ))

    assert len(deduplicate_suppliers([first, second])) == 2


@pytest.mark.parametrize(
    "other_quote", [None, "Сырный двор: моцарелла оптом."], ids=["both-empty", "one-empty"],
)
def test_shared_page_requires_nonempty_product_quote_sets(other_quote):
    page = "https://catalog.example/offers"
    first = supplier(
        "a", source_url=page, phone="+7 495 123-45-67", quotes={"product": "   "},
    )
    second = supplier("b", source_url=page, phone=first.phone, quotes={"product": other_quote})

    assert len(deduplicate_suppliers([first, second])) == 2


def test_conflict_between_nonleading_group_members_keeps_whole_group_separate():
    phone = "+7 495 123-45-67"
    page = "https://catalog.example/offers"
    rows = [
        supplier("a", phone=phone),
        supplier("b", source_url=page, phone=phone, quotes={"product": "Моцарелла, партия А."}),
        supplier("c", source_url=page, phone=phone, quotes={"product": "Моцарелла, партия Б."}),
    ]

    result = deduplicate_suppliers(rows)

    assert len(result) == 3
    assert all(row in result for row in rows)
    assert all(deduplicate_suppliers(order) == result for order in permutations(rows))
    assert deduplicate_suppliers(result) == result


def test_chain_without_a_common_identifier_stays_separate_in_every_input_order():
    rows = [
        supplier("a", phone="+7 495 123-45-67"),
        supplier("b", phone="+7 495 123-45-67", email="sales@cheese.example"),
        supplier("c", email="sales@cheese.example"),
    ]

    result = deduplicate_suppliers(rows)

    assert len(result) == 3
    assert all(deduplicate_suppliers(order) == result for order in permutations(rows))
    assert deduplicate_suppliers(result) == result


def test_merge_fills_missing_fields_and_drops_conflicts_and_their_evidence():
    phone = "+7 495 123-45-67"
    first = supplier(
        "a", phone=phone, email="one@cheese.example", location="Москва", delivery_regions="Москва",
        geo_status=GeoStatus.DELIVERY_CONFIRMED, quotes={"delivery_to_target": "Доставка: Москва."},
    )
    second = supplier(
        "b", phone=phone, email="two@cheese.example", location="Тверь",
        website=AnyHttpUrl("https://cheese.example/"),
    )

    merged, = deduplicate_suppliers([first, second])

    assert merged.phone == phone
    assert merged.website == second.website
    assert merged.email is None
    assert merged.location is None
    assert merged.delivery_regions == "Москва"
    assert merged.geo_status is GeoStatus.NEEDS_CLARIFICATION
    assert merged.contact_available is True
    assert all(item.field not in {"email", "location", "delivery_to_target"} for item in merged.evidence)
    assert any(item.field == "website" and item.source_id == "b" for item in merged.evidence)


def test_contact_available_is_recomputed_if_conflicting_phones_are_discarded():
    website = AnyHttpUrl("https://cheese.example/")
    first = supplier("a", phone="+7 495 123-45-67", website=website)
    second = supplier("b", phone="+7 495 765-43-21", website=website)

    merged, = deduplicate_suppliers([first, second])

    assert merged.phone is None
    assert merged.website == website
    assert merged.contact_available is False


def test_source_id_collision_keeps_records_separate():
    first = supplier("same", source_url="https://first.example/", phone="+7 495 123-45-67")
    second = supplier("same", source_url="https://second.example/", phone=first.phone)

    assert len(deduplicate_suppliers([first, second])) == 2


def test_result_is_deterministic_idempotent_and_does_not_mutate_input():
    first = supplier("a", phone="8 495 123-45-67")
    second = supplier("b", phone="+7 495 123-45-67", email="sales@cheese.example")
    third = supplier("c", name="Молочный склад")
    rows = [first, second, first.model_copy(deep=True), third]
    before = [row.model_dump() for row in rows]

    result = deduplicate_suppliers(rows)

    assert len(result) == 2
    assert all(deduplicate_suppliers(order) == result for order in permutations(rows))
    assert deduplicate_suppliers(result) == result
    merged = next(row for row in result if row.name == first.name)
    assert len(merged.evidence) == len({(item.source_id, item.field, item.quote) for item in merged.evidence})
    merged.evidence[0].quote = "Локальное изменение"
    merged.sources.clear()
    assert [row.model_dump() for row in rows] == before


def test_empty_input_returns_empty_output():
    assert deduplicate_suppliers([]) == []
