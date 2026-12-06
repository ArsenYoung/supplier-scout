from itertools import permutations

import pytest
from pydantic import AnyHttpUrl

from app.domain.ranking import build_recommendation, rank_suppliers
from app.models import Evidence, GeoStatus, Supplier


def supplier(**overrides):
    values = {
        "name": "Сырный двор",
        "product": "Моцарелла",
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
        "geo_status": GeoStatus.DELIVERY_CONFIRMED,
        "contact_available": False,
        "sources": {"source": AnyHttpUrl("https://catalog.example/offer")},
        "evidence": [],
    }
    return Supplier(**(values | overrides))


COMMERCIAL_FIELDS = {
    "price": "800 руб./кг",
    "min_order": "10 кг",
    "delivery_terms": "По будням",
}

PREFERRED = "Приоритетный кандидат для связи."
CHECK_DELIVERY = "Уточните возможность доставки в ваш регион."
CHECK_PRODUCT = "Уточните характеристики товара."
CHECK_SOURCE = "Проверьте исходную страницу, чтобы найти способ связи."
COMMERCIAL_PROMPTS = {
    "price": "Уточните цену.",
    "min_order": "Уточните минимальный заказ.",
    "delivery_terms": "Уточните условия доставки.",
}


def test_exact_product_beats_related_even_with_weaker_delivery_contact_and_completeness():
    exact = supplier(geo_status=GeoStatus.NEEDS_CLARIFICATION)
    related = supplier(product_match="related", contact_available=True, **COMMERCIAL_FIELDS)

    assert rank_suppliers([related, exact]) == [exact, related]


@pytest.mark.parametrize(
    ("better", "worse"),
    [
        (GeoStatus.DELIVERY_CONFIRMED, GeoStatus.LOCAL_DELIVERY_UNKNOWN),
        (GeoStatus.LOCAL_DELIVERY_UNKNOWN, GeoStatus.NEEDS_CLARIFICATION),
    ],
)
def test_delivery_status_beats_contact_and_completeness(better, worse):
    first = supplier(geo_status=better)
    second = supplier(geo_status=worse, contact_available=True, **COMMERCIAL_FIELDS)

    assert rank_suppliers([second, first]) == [first, second]


def test_existing_contact_flag_beats_completeness():
    site = AnyHttpUrl("https://cheese.example/")
    contactable = supplier(website=site, contact_available=True)
    without_contact = supplier(website=site, **COMMERCIAL_FIELDS)

    assert rank_suppliers([without_contact, contactable]) == [contactable, without_contact]


@pytest.mark.parametrize("field", COMMERCIAL_FIELDS)
def test_each_commercial_field_counts_as_one(field):
    first = supplier(name="Янтарь", **{field: COMMERCIAL_FIELDS[field]})
    second = supplier(name="Агро", price="", min_order=" ", delivery_terms="\t")

    assert rank_suppliers([second, first]) == [first, second]


def test_commercial_completeness_counts_fields_without_price_preferences():
    three = supplier(name="Янтарь", **COMMERCIAL_FIELDS)
    two = supplier(name="Молочный двор", price="900 руб./кг", min_order="10 кг")
    one = supplier(name="Агро", price="100 руб./кг")
    assert rank_suppliers([one, three, two]) == [three, two, one]

    same_completeness = supplier(name="Берег", price="10 руб./кг")
    assert rank_suppliers([same_completeness, one]) == [one, same_completeness]


def test_rank_handles_empty_single_and_equal_records():
    first = supplier()
    equal = first.model_copy(deep=True)

    assert rank_suppliers([]) == []
    assert rank_suppliers([first]) == [first]
    assert rank_suppliers([equal, first]) == [first, equal]


def test_rank_is_permutation_independent_idempotent_and_preserves_input():
    first = supplier(name="Агро")
    second = supplier(name="Берег")
    third = supplier(name="Янтарь", product_match="related")
    expected = [first, second, third]

    for ordering in permutations(expected):
        rows = list(ordering)
        original = [row.model_copy(deep=True) for row in rows]
        ranked = rank_suppliers(rows)

        assert ranked == expected
        assert rank_suppliers(ranked) == ranked
        assert rows == original


def test_ties_use_source_urls_before_source_ids():
    first = supplier(sources={"z": AnyHttpUrl("https://catalog.example/a")})
    second = supplier(sources={"a": AnyHttpUrl("https://catalog.example/z")})

    assert rank_suppliers([second, first]) == [first, second]
    assert rank_suppliers([first, second]) == [first, second]


def test_tie_with_same_name_product_and_urls_ignores_ids_and_accumulation_order():
    def record(marker, source_ids, reverse=False):
        first_id, second_id = source_ids
        sources = [
            (first_id, AnyHttpUrl("https://catalog.example/a")),
            (second_id, AnyHttpUrl("https://catalog.example/b")),
        ]
        evidence = [
            Evidence(source_id=first_id, field="name", quote="Сырный двор"),
            Evidence(source_id=second_id, field="product", quote=f"Моцарелла: {marker}"),
        ]
        return supplier(
            sources=dict(reversed(sources) if reverse else sources),
            evidence=list(reversed(evidence)) if reverse else evidence,
        )

    a = record("A", ("a1", "a2"))
    b = record("B", ("b1", "b2"))
    expected = rank_suppliers([a, b])
    assert rank_suppliers([b, a]) == expected

    new_a = record("A", ("b2", "b1"), reverse=True)
    new_b = record("B", ("a2", "a1"), reverse=True)
    new_expected = [new_a if row == a else new_b for row in expected]
    original = [row.model_dump_json() for row in (a, b, new_a, new_b)]
    for ordering in ([new_a, new_b], [new_b, new_a]):
        assert rank_suppliers(ordering) == new_expected
    assert [row.model_dump_json() for row in (a, b, new_a, new_b)] == original


def test_tie_with_same_sources_and_evidence_uses_supplier_content():
    first = supplier(price="800 руб./кг")
    second = supplier(price="900 руб./кг")

    assert rank_suppliers([first, second]) == rank_suppliers([second, first])


def test_exact_product_with_confirmed_delivery_and_contact_is_priority():
    row = supplier(contact_available=True, **COMMERCIAL_FIELDS)
    original = row.model_copy(deep=True)

    assert build_recommendation(row) == PREFERRED
    assert build_recommendation(row) == PREFERRED
    assert row == original


@pytest.mark.parametrize("status", [GeoStatus.LOCAL_DELIVERY_UNKNOWN, GeoStatus.NEEDS_CLARIFICATION])
def test_recommendation_for_unconfirmed_delivery(status):
    row = supplier(geo_status=status, contact_available=True, **COMMERCIAL_FIELDS)

    assert build_recommendation(row) == CHECK_DELIVERY


def test_recommendation_for_related_product():
    row = supplier(product_match="related", contact_available=True, **COMMERCIAL_FIELDS)

    assert build_recommendation(row) == CHECK_PRODUCT


def test_recommendation_checks_source_when_website_has_no_confirmed_contact():
    row = supplier(website=AnyHttpUrl("https://cheese.example/"), **COMMERCIAL_FIELDS)

    assert build_recommendation(row) == CHECK_SOURCE


@pytest.mark.parametrize("field", COMMERCIAL_PROMPTS)
def test_priority_recommendation_also_calls_out_only_the_missing_commercial_field(field):
    values = COMMERCIAL_FIELDS | {field: None}
    row = supplier(contact_available=True, **values)

    assert build_recommendation(row) == f"{PREFERRED} {COMMERCIAL_PROMPTS[field]}"


def test_recommendation_combines_all_relevant_prompts_in_fixed_order():
    row = supplier(
        product_match="related", geo_status=GeoStatus.NEEDS_CLARIFICATION,
        price="", min_order=" ", delivery_terms=None,
    )

    assert build_recommendation(row) == " ".join([
        CHECK_DELIVERY, CHECK_PRODUCT, CHECK_SOURCE, *COMMERCIAL_PROMPTS.values(),
    ])
