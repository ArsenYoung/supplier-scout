from app.models import (
    Evidence,
    SearchRequest,
    SourceDocument,
    SupplierCandidate,
)
from app.services.search import (
    validate_suppliers_with_rejections,
)

SOURCE = SourceDocument(
    id="e4459897-95d9-4063-adc1-fce9320c200e",
    url="https://supplier.example/flour",
    title="Мука пшеничная оптом | Север",
    content=(
        "Мука пшеничная оптом.\n"
        "Телефон: +7 (495) 123-45-67\n"
        "Email: sales@supplier.example\n"
        "Цена: 120 руб.\n"
        "Минимальный заказ: 50 кг.\n"
        "Доставка по Москве."
    ),
)

REQUEST = SearchRequest(
    product="Мука пшеничная",
    region="Москва",
)

QUOTES = {
    "name": "Мука пшеничная оптом | Север",
    "product": "Мука пшеничная",
    "product_match": "Мука пшеничная",
    "is_b2b": "Мука пшеничная оптом.",
    "phone": "+7 (495) 123-45-67",
    "email": "sales@supplier.example",
    "price": "Цена: 120 руб.",
    "min_order": "Минимальный заказ: 50 кг.",
    "delivery_to_target": "Доставка по Москве.",
}

CANDIDATE = SupplierCandidate(
    location=None,
    delivery_regions=None,
    website=None,
    delivery_terms=None,
    location_matches_region=None,
    name="Север",
    product="Мука пшеничная",
    product_match="exact",
    is_b2b=True,
    phone="+7 (495) 123-45-67",
    email="sales@supplier.example",
    price="120 руб.",
    min_order="50 кг",
    delivery_to_target="confirmed",
    source_id=SOURCE.id,
    source_url=SOURCE.url,
    evidence=[
        Evidence(field=f, quote=q, source_id=SOURCE.id)
        for f, q in QUOTES.items()
    ],
)


def validate(candidate=CANDIDATE):
    return validate_suppliers_with_rejections(
        [candidate], SOURCE, REQUEST,
        max_source_chars=14000,
    )


def test_published_fields_preserved():
    rows, _ = validate()
    assert len(rows) == 1
    s = rows[0]
    assert s.phone == CANDIDATE.phone
    assert s.email == CANDIDATE.email
    assert s.price == "120 руб."
    assert s.min_order == "50 кг"
    assert s.contact_available
    assert s.geo_status == "delivery_confirmed"


def test_invented_value_removed():
    candidate = CANDIDATE.model_copy(
        update={"price": "999 руб."}
    )
    rows, _ = validate(candidate)
    assert rows[0].price is None


def test_title_supports_product():
    candidate = CANDIDATE.model_copy(update={
        "evidence": [
            e for e in CANDIDATE.evidence
            if e.field != "product"
        ],
    })
    rows, _ = validate(candidate)
    assert len(rows) == 1


def test_delivery_without_evidence_not_confirmed():
    candidate = CANDIDATE.model_copy(update={
        "evidence": [
            e for e in CANDIDATE.evidence
            if e.field != "delivery_to_target"
        ],
    })
    rows, _ = validate(candidate)
    assert rows[0].geo_status == "needs_clarification"


def test_foreign_source_rejected():
    candidate = CANDIDATE.model_copy(update={
        "source_id": "f4459897-95d9-4063-adc1-fce9320c200e",
    })
    rows, _ = validate(candidate)
    assert not rows
