import asyncio
import json
import logging
from unittest.mock import AsyncMock

import pytest

from app.clients.gemini import GeminiClient
from app.clients.tavily import TavilyClient
from app.config import Settings
from app.domain.validation import validate_suppliers
from app.models import Evidence, GeoStatus, SearchRequest, SourceDocument, Supplier, SupplierCandidate
from app.services.extractor import Extractor
from app.services.search import SearchService

REQUEST = SearchRequest(product="моцарелла", region="Москва")
SELLER = "Сырный двор"
OFFER = f"{SELLER}: моцарелла оптом."
REQUIRED_FIELDS = ("name", "product", "product_match", "is_b2b")


def document(*lines, title="Каталог поставщиков"):
    return SourceDocument(
        id="tavily-1",
        url="https://example.com/catalog",
        title=title,
        content="\n".join(lines),
    )


def candidate(source, *, offer=OFFER, quotes=None, **facts):
    evidence = dict.fromkeys(REQUIRED_FIELDS, offer)
    evidence.update(quotes or {})
    return SupplierCandidate(
        **{
            "name": SELLER,
            "product": "моцарелла",
            "product_match": "exact",
            "is_b2b": True,
            "location": None,
            "location_matches_region": None,
            "delivery_regions": None,
            "delivery_to_target": None,
            "phone": None,
            "email": None,
            "website": None,
            "price": None,
            "min_order": None,
            "delivery_terms": None,
            **facts,
        },
        source_id=source.id,
        source_url=source.url,
        evidence=[
            Evidence(source_id=source.id, field=field, quote=quote)
            for field, quote in evidence.items()
            if quote is not None
        ],
    )


def test_extractor_and_validator_preserve_explicit_company_contacts():
    title = "Сырный двор — оптовый каталог"
    product = "В ассортименте: моцарелла для пиццы."
    b2b = "Поставляем продукты оптом для кафе и ресторанов."
    phone = f'Телефон компании «{SELLER}»: +7 (495) 123-45-67.'
    email = f'Email компании «{SELLER}»: sales@cheese.example.'
    source = document(
        f"Главная Каталог О компании {b2b} {product} "
        f"Оплата и получение заказа Контакты {phone} {email}",
        title=title,
    )
    facts = {
        "name": SELLER,
        "product": "моцарелла для пиццы",
        "phone": "8 495 123 45 67",
        "email": "sales@cheese.example",
    }
    item = candidate(
        source,
        quotes={
            "name": title,
            "product": product,
            "product_match": product,
            "is_b2b": b2b,
            "phone": phone,
            "email": email,
        },
        **facts,
    )
    payload = item.model_dump(exclude={"source_id", "source_url"})
    payload["evidence"] = [entry.model_dump(exclude={"source_id"}) for entry in item.evidence]
    gemini = AsyncMock(spec=GeminiClient)
    gemini.generate_json.return_value = json.dumps({"suppliers": [payload]}, ensure_ascii=False)
    extracted = asyncio.run(Extractor(gemini).extract(source, REQUEST))

    assert len(extracted) == 1
    assert len(extracted[0].evidence) == len(item.evidence)
    supplier, = validate_suppliers(extracted, source, REQUEST)

    gemini.generate_json.assert_awaited_once()
    assert isinstance(supplier, Supplier)
    data = supplier.model_dump(mode="json")
    for field, value in facts.items():
        assert data[field] == value
    assert data["sources"] == {source.id: str(source.url)}
    assert data["geo_status"] == "needs_clarification"
    assert data["contact_available"] is True
    assert data["price"] is None
    assert {
        (entry["field"], entry["quote"], entry["source_id"]) for entry in data["evidence"]
    } == {(entry.field, entry.quote, source.id) for entry in item.evidence}


@pytest.mark.parametrize("field", REQUIRED_FIELDS)
def test_each_required_fact_needs_its_own_evidence(field):
    source = document(OFFER)
    item = candidate(source, quotes={field: None})

    assert validate_suppliers([item], source, REQUEST) == []


@pytest.mark.parametrize(
    "facts",
    [{"is_b2b": None}, {"is_b2b": False}, {"product_match": None}, {"product_match": "mismatch"}],
    ids=["unknown-b2b", "not-b2b", "unknown-product-match", "product-mismatch"],
)
def test_missing_or_negative_required_assessment_excludes_candidate(facts):
    source = document(OFFER)
    item = candidate(source, **facts)

    assert validate_suppliers([item], source, REQUEST) == []


def test_related_assessment_can_pass_when_published_product_meets_request():
    offer = f"{SELLER}: пищевые контейнеры 750 мл оптом."
    source = document(offer)
    item = candidate(source, offer=offer, product="пищевые контейнеры 750 мл", product_match="related")
    request = SearchRequest(product="пищевые контейнеры", region=REQUEST.region)

    supplier, = validate_suppliers([item], source, request)

    assert supplier.product == "пищевые контейнеры 750 мл"
    assert supplier.product_match == "related"


@pytest.mark.parametrize(
    ("requested", "published"),
    [
        ("пищевые контейнеры", "строительные контейнеры"),
        ("сливки 33%", "сливки 10%"),
    ],
)
def test_related_requires_literal_support_for_requested_product(requested, published):
    offer = f"{SELLER}: {published} оптом."
    source = document(offer)
    item = candidate(source, offer=offer, product=published, product_match="related")
    request = SearchRequest(product=requested, region=REQUEST.region)

    assert validate_suppliers([item], source, request) == []


@pytest.mark.parametrize("mismatch", ["candidate-id", "candidate-url", "evidence-id", "invented-quote"])
def test_rejects_wrong_provenance_for_required_fact(mismatch):
    source = document(OFFER)
    other = SourceDocument(id="other", url="https://other.example/catalog", content=OFFER)
    item = candidate(source)
    if mismatch == "candidate-id":
        item.source_id = other.id
    elif mismatch == "candidate-url":
        item.source_url = other.url
    else:
        name_evidence = item.evidence[0]
        if mismatch == "evidence-id":
            name_evidence.source_id = other.id
        else:
            name_evidence.quote = f"{SELLER}: пармезан оптом."

    assert validate_suppliers([item], source, REQUEST) == []


def test_removes_unverified_optionals_and_preserves_candidate():
    source = document(OFFER)
    item = candidate(source, price="500 ₽/кг", phone="+7 495 123-45-67")
    before = item.model_dump()

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.price is None
    assert supplier.phone is None
    assert supplier.contact_available is False
    assert {(entry.field, entry.quote) for entry in supplier.evidence} == {
        (field, OFFER) for field in REQUIRED_FIELDS
    }
    assert item.model_dump() == before


@pytest.mark.parametrize(("indexes", "rejection_reasons"), [
    pytest.param((0,), {"source_mismatch": 1}, id="source-mismatch"),
    pytest.param((1,), {"b2b_or_product_mismatch": 1}, id="b2b-or-product-mismatch"),
    pytest.param((2,), {"related_product_mismatch": 1}, id="related-product-mismatch"),
    pytest.param((3,), {"missing_required_evidence": 1}, id="missing-required-evidence"),
    pytest.param((4,), {"region_excluded": 1}, id="region-excluded"),
    pytest.param(
        (0, 3, 0, 4),
        {"source_mismatch": 2, "missing_required_evidence": 1, "region_excluded": 1},
        id="mixed-with-repeated-reason",
    ),
])
def test_search_reports_rejection_reasons_from_validation(monkeypatch, caplog, indexes, rejection_reasons):
    caplog.set_level(logging.INFO, logger="app")
    restriction = f"{SELLER}: моцарелла оптом, доставка в регион Москва не осуществляется."
    related_offer = f"{SELLER}: пармезан оптом."
    source = document(OFFER, restriction, related_offer)
    accepted = candidate(source, price="500 ₽/кг", phone="+7 495 123-45-67")
    rejected = [
        candidate(source).model_copy(update={"source_id": "other"}),
        candidate(source, is_b2b=False),
        candidate(source, product="пармезан", product_match="related", offer=related_offer),
        candidate(source, quotes={"name": None}),
        candidate(source, offer=restriction, delivery_to_target="not_served",
                  quotes={"delivery_to_target": restriction}),
    ]
    tavily = AsyncMock(spec=TavilyClient)
    tavily.search.side_effect = [[source], []]
    service = SearchService(tavily, AsyncMock(spec=GeminiClient), settings=Settings(_env_file=None))
    candidates = [accepted, *(rejected[index].model_copy(deep=True) for index in indexes)]
    monkeypatch.setattr(Extractor, "extract", AsyncMock(return_value=candidates))

    result = asyncio.run(service.search(REQUEST))

    supplier, = result.suppliers
    assert supplier.price is None
    assert supplier.phone is None
    records = [record for record in caplog.records
               if getattr(record, "event", None) == "search.stage_finished"
               and record.stage == "validation"]
    assert len(records) == 1, "Expected aggregate validation event"
    record = records[0]
    assert (record.accepted, record.rejected) == (1, len(indexes))
    assert record.rejection_reasons == rejection_reasons


def test_phone_in_source_must_be_supported_for_phone_field():
    contact = f"Телефон компании «{SELLER}»: +7 495 123-45-67."
    source = document(OFFER, contact)
    item = candidate(
        source,
        phone="+7 495 123-45-67",
        quotes={"email": contact},
    )

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.phone is None
    assert supplier.contact_available is False
    assert all(entry.field not in {"email", "phone"} for entry in supplier.evidence)


def test_quote_beyond_excerpt_cannot_confirm_phone():
    offer = "Сырный   двор: моцарелла оптом."
    title = "Каталог"
    phone = "+7 495 123-45-67"
    contact = f"Телефон компании «{SELLER}»: {phone}."
    source = document(offer, contact, title=title)
    item = candidate(source, phone=phone, quotes={"phone": contact})

    supplier, = validate_suppliers([item], source, REQUEST, max_source_chars=len(title) + len(offer))

    assert supplier.phone is None
    assert all(entry.field != "phone" for entry in supplier.evidence)


def test_other_seller_evidence_is_removed_even_if_only_one_candidate_was_extracted():
    foreign = "Молочный склад: моцарелла оптом, телефон +7 495 123-45-67, доставка: Москва."
    source = document(OFFER, foreign)
    item = candidate(
        source,
        phone="+7 495 123-45-67",
        delivery_regions="Москва",
        delivery_to_target="confirmed",
        quotes=dict.fromkeys(("phone", "delivery_regions", "delivery_to_target"), foreign),
    )

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.phone is None
    assert supplier.delivery_regions is None
    assert supplier.geo_status == "needs_clarification"
    assert all(entry.quote != foreign for entry in supplier.evidence)


def test_zilantia_title_confirms_delivery_with_location_unknown():
    title = "Филе куриной грудки оптом в Казани с доставкой и по лучшим ценам | Зилантия"
    product = "Филе куриной грудки"
    delivery = "в Казани с доставкой"
    content = (
        "О нас Клиентам Документы Отзывы Как стать клиентом Продукция Весь каталог "
        "Мясо Птица Яйцо Рыба Морепродукты Овощи, грибы Ягоды Масло, майонез Десерты "
        "Поставщикам Контакты Телефон: +7 906 115-31-41 Позвонить Заказать "
        "Овощи, грибы Ягоды Рыба Морепродукты Мясо Птица Яйцо Масло, майонез Десерты "
        "Говядина Свинина Баранина Конина Курица Индейка Утка Филе куриной грудки р. р. "
        "Добавить в заявку Филе грудки - это белое мясо куриной грудки без костей и кожи."
    )
    source = SourceDocument(id="zilantia", url="https://zilantia.ru/page72734327.html", title=title, content=content)
    item = candidate(
        source,
        name="Зилантия",
        product=product,
        delivery_regions="Казань",
        delivery_to_target="confirmed",
        quotes={
            "name": title,
            "product": product,
            "product_match": product,
            "is_b2b": "оптом",
            "delivery_regions": delivery,
            "delivery_to_target": delivery,
        },
    )

    supplier, = validate_suppliers([item], source, SearchRequest(product="куриное филе", region="Казань"))

    assert supplier.location is None
    assert supplier.delivery_regions == "Казань"
    assert supplier.geo_status == GeoStatus.DELIVERY_CONFIRMED
    assert any(entry.field == "delivery_to_target" and entry.quote == delivery for entry in supplier.evidence)


def test_title_with_delivery_only_to_another_city_discards_delivery_evidence():
    title = "Филе оптом в Казани с доставкой только по Самаре | Поставщик"
    offer = "Поставщик: филе оптом."
    delivery_quote = "в Казани с доставкой"
    source = document(offer, title=title)
    item = candidate(
        source,
        offer=offer,
        name="Поставщик",
        product="филе",
        delivery_regions="Казань",
        delivery_to_target="confirmed",
        quotes=dict.fromkeys(("delivery_regions", "delivery_to_target"), delivery_quote),
    )
    request = SearchRequest(product="филе", region="Казань")

    supplier, = validate_suppliers([item], source, request)

    assert supplier.delivery_regions is None
    assert supplier.geo_status == "needs_clarification"
    assert all(entry.field not in {"delivery_regions", "delivery_to_target"} for entry in supplier.evidence)


def test_title_restriction_before_offer_discards_delivery_evidence():
    title = (
        "Доставка только по Самаре. "
        "Филе оптом в Казани с доставкой и по лучшим ценам | Поставщик"
    )
    offer = "Поставщик: филе оптом."
    delivery_quote = "в Казани с доставкой"
    source = document(offer, title=title)
    item = candidate(
        source,
        offer=offer,
        name="Поставщик",
        product="филе",
        delivery_regions="Казань",
        delivery_to_target="confirmed",
        quotes=dict.fromkeys(("delivery_regions", "delivery_to_target"), delivery_quote),
    )
    request = SearchRequest(product="филе", region="Казань")

    supplier, = validate_suppliers([item], source, request)

    assert supplier.delivery_regions is None
    assert supplier.geo_status == "needs_clarification"
    assert all(entry.field not in {"delivery_regions", "delivery_to_target"} for entry in supplier.evidence)


def test_italian_catalog_general_delivery_phrase_does_not_confirm_any_seller():
    title = "Филе куриной грудки оптом в Казани с доставкой | Каталог поставщиков из Италии"
    offer1 = "Изделия из мяса птицы: филе грудки. MESMER SrL (Италия)"
    offer2 = "Готовые кулинарные изделия: Филе куриное по провансальски. Selva GmbH/Srl (Италия)"
    offer3 = "Куриная грудка (филе) запеченная. G. Bellentani 1821 S.p.A. (Италия)"
    delivery = "в Казани с доставкой"
    source = document(offer1, offer2, offer3, delivery, title=title)
    sellers = (
        ("MESMER SrL", "филе грудки", offer1),
        ("Selva GmbH/Srl", "Филе куриное по провансальски", offer2),
        ("G. Bellentani 1821 S.p.A.", "Куриная грудка (филе) запеченная", offer3),
    )
    items = [
        candidate(
            source,
            name=name,
            product=product,
            delivery_regions="Казань",
            delivery_to_target="confirmed",
            quotes={
                "name": name,
                "product": offer,
                "product_match": offer,
                "is_b2b": offer,
                "delivery_regions": delivery,
                "delivery_to_target": delivery,
            },
        )
        for name, product, offer in sellers
    ]

    suppliers = validate_suppliers(items, source, SearchRequest(product="куриное филе", region="Казань"))

    assert len(suppliers) == 3
    assert all(supplier.delivery_regions is None for supplier in suppliers)
    assert all(supplier.geo_status == GeoStatus.NEEDS_CLARIFICATION for supplier in suppliers)
    assert all(not any(entry.field in {"delivery_regions", "delivery_to_target"} for entry in supplier.evidence) for supplier in suppliers)


def test_company_title_does_not_override_explicit_foreign_contact():
    phone = "+7 495 123-45-67"
    foreign = f"Молочный склад: телефон {phone}."
    source = document(OFFER, foreign, title=f"Моцарелла — {SELLER}")
    item = candidate(source, phone=phone, quotes={"name": source.title, "phone": foreign})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.phone is None
    assert all(entry.field != "phone" for entry in supplier.evidence)


def test_seller_heading_without_colon_blocks_foreign_phone():
    phone = "+7 495 123-45-67"
    contact = f"Телефон: {phone}."
    source = document(OFFER, "", "Молочный склад", contact, title=f"{SELLER} — оптовый каталог")
    item = candidate(source, phone=phone, quotes={"phone": contact})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.phone is None
    assert supplier.contact_available is False
    assert all(entry.field != "phone" for entry in supplier.evidence)


@pytest.mark.parametrize(
    ("field", "value", "label"),
    [
        ("phone", "+7 495 123-45-67", "Телефон"),
        ("email", "sales@cheese.example", "Email"),
        ("website", "https://cheese.example/contacts", "Официальный сайт, форма связи"),
    ],
    ids=["phone", "email", "website"],
)
def test_contact_and_company_must_be_supported_in_the_same_quote(field, value, label):
    contact = f"{label}: {value}."
    source = document(OFFER, contact, title=f"{SELLER} — оптовый каталог")
    item = candidate(source, quotes={field: contact}, **{field: value})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert getattr(supplier, field) is None
    assert supplier.contact_available is False
    assert all(entry.field != field for entry in supplier.evidence)


def test_explicit_seller_switch_inside_flat_text_blocks_foreign_phone():
    phone = "+7 495 123-45-67"
    contact = f"Телефон: {phone}."
    source = document(f"{OFFER} Продавец: Молочный склад. {contact}", title=SELLER)
    item = candidate(source, phone=phone, quotes={"phone": contact})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.phone is None
    assert all(entry.field != "phone" for entry in supplier.evidence)


def test_repeated_contact_without_seller_context_is_ambiguous():
    contact = "Телефон отдела продаж: +7 495 123-45-67."
    source = document(OFFER, contact, "Молочный склад: моцарелла оптом.", contact)
    item = candidate(source, phone="+7 495 123-45-67", quotes={"phone": contact})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.phone is None
    assert supplier.contact_available is False


@pytest.mark.parametrize(
    ("field", "proposed", "published"),
    [
        ("phone", "123-45-67", f"Телефон компании «{SELLER}»: +7 495 123-45-67."),
        ("phone", "+7 495 123-45-67", f"Телефон компании «{SELLER}»: +7 495 123-45-67 доб. 109."),
        ("email", "sales@cheese.example", f"Email компании «{SELLER}»: sales@cheese.example.net."),
        ("website", "https://cheese.example", f"Официальный сайт компании «{SELLER}»: https://cheese.example.net."),
        ("website", "ftp://cheese.example/catalog", f"Официальный сайт компании «{SELLER}»: ftp://cheese.example/catalog."),
        ("price", "500 ₽/кг", "Цена: 1500 ₽/кг."),
        ("price", "500 ₽/упаковку", "Цена: 500 ₽/кг."),
        ("price", "500 ₽/кг", "Все цены: 500 USD/кг."),
        ("price", "500 ₽/кг", "Цена: от 500 ₽/кг при заказе от 10 кг."),
        ("price", "500 ₽/кг", "Цена: 500–600 ₽/кг."),
        ("min_order", "10 кг", "Минимальный заказ: от 10 коробок."),
        ("min_order", "10 кг", "Минимальный заказ: от 10 кг только для ресторанов."),
        ("delivery_terms", "Доставка бесплатно", "Доставка бесплатно при заказе от 20 кг."),
    ],
    ids=[
        "partial-phone", "missing-extension", "email-prefix", "website-prefix", "non-http-website",
        "partial-amount", "wrong-price-unit", "wrong-currency", "missing-price-conditions",
        "partial-range", "wrong-minimum-unit", "missing-minimum-conditions", "missing-delivery-conditions",
    ],
)
def test_optional_value_requires_full_match_to_published_value(field, proposed, published):
    offer = f"{OFFER} {published}"
    source = document(offer)
    item = candidate(source, offer=offer, quotes={field: offer}, **{field: proposed})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert getattr(supplier, field) is None
    assert all(entry.field != field for entry in supplier.evidence)
    assert supplier.contact_available is False


def test_preserves_confirmed_delivery_terms_with_their_conditions():
    terms = "Доставка бесплатно при заказе от 20 кг"
    offer = f"{OFFER} {terms}."
    source = document(offer)
    item = candidate(source, offer=offer, delivery_terms=terms, quotes={"delivery_terms": offer})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.delivery_terms == terms
    assert any(entry.field == "delivery_terms" and entry.quote == offer for entry in supplier.evidence)


def test_contact_page_of_seller_counts_as_contact():
    website = "https://cheese.example/contacts"
    offer = f"{OFFER} Официальный сайт компании «{SELLER}», форма связи: {website}"
    source = document(offer)
    item = candidate(source, offer=offer, website=website, quotes={"website": offer})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert str(supplier.website) == website
    assert supplier.contact_available is True


def test_official_website_without_contact_evidence_is_only_a_link():
    website = "https://cheese.example"
    offer = f"{OFFER} Официальный сайт компании «{SELLER}»: {website}"
    source = document(offer)
    item = candidate(source, offer=offer, website=website, quotes={"website": offer})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert str(supplier.website).rstrip("/") == website
    assert supplier.contact_available is False


def test_two_offers_from_same_seller_keep_their_own_terms():
    first = f"{SELLER}: моцарелла оптом, 500 ₽/кг при заказе от 10 кг."
    second = f"{SELLER}: моцарелла оптом, 450 ₽/кг при заказе от 50 кг."
    source = document(first, second)
    quotes = {"price": first, "min_order": second}
    mixed = candidate(
        source,
        offer=first,
        price="500 ₽/кг при заказе от 10 кг",
        min_order="от 50 кг",
        quotes=quotes,
    )
    separate = candidate(
        source,
        offer=second,
        price="450 ₽/кг при заказе от 50 кг",
        min_order="от 50 кг",
        quotes=dict.fromkeys(("price", "min_order"), second),
    )

    first_supplier, second_supplier = validate_suppliers([mixed, separate], source, REQUEST)

    assert first_supplier.min_order is None
    assert all(entry.field != "min_order" for entry in first_supplier.evidence)
    assert second_supplier.price == "450 ₽/кг при заказе от 50 кг"
    assert second_supplier.min_order == "от 50 кг"


@pytest.mark.parametrize(
    "second_heading",
    [f"{SELLER}: моцарелла оптом, партия Б", "Партия Б"],
    ids=["repeated-seller-and-product", "shared-heading"],
)
def test_price_quote_cannot_span_two_offers_when_only_one_was_extracted(second_heading):
    first = f"{SELLER}: моцарелла оптом, партия А, 500 ₽/кг."
    second = f"{second_heading}, 450 ₽/кг."
    source = document(first, second)
    item = candidate(source, offer=first, price="450 ₽/кг", quotes={"price": source.content})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.price is None
    assert all(entry.field != "price" for entry in supplier.evidence)


def test_price_of_another_product_does_not_belong_to_the_offer():
    price_quote = "Чеддер: 750 ₽/кг."
    source = document(f"{OFFER} {price_quote}")
    item = candidate(source, price="750 ₽/кг", quotes={"price": price_quote})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.price is None
    assert all(entry.field != "price" for entry in supplier.evidence)


def test_exclusion_attributed_to_another_seller_does_not_filter_candidate():
    foreign = "Молочный склад: моцарелла оптом. Доставку в Москву не осуществляем."
    source = document(OFFER, foreign)
    item = candidate(source, delivery_to_target="not_served", quotes={"delivery_to_target": foreign})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.geo_status == "needs_clarification"
    assert all(entry.quote != foreign for entry in supplier.evidence)


def test_exclusion_with_seller_product_and_target_in_its_quote_filters_offer():
    restriction = f"{SELLER}: моцарелла оптом, доставка в регион Москва не осуществляется."
    source = document(restriction)
    item = candidate(
        source,
        offer=restriction,
        delivery_to_target="not_served",
        quotes={"delivery_to_target": restriction},
    )

    assert validate_suppliers([item], source, REQUEST) == []


@pytest.mark.parametrize("delivery", ["confirmed", "not_served"])
@pytest.mark.parametrize(
    "offer",
    [OFFER, f"{SELLER}: моцарелла оптом, доставка."],
    ids=["offer-only", "label-without-territory"],
)
def test_delivery_assessment_needs_more_than_an_offer_quote(delivery, offer):
    source = document(offer)
    item = candidate(
        source, offer=offer, delivery_to_target=delivery, quotes={"delivery_to_target": offer},
    )

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.geo_status is GeoStatus.NEEDS_CLARIFICATION
    assert all(entry.field != "delivery_to_target" for entry in supplier.evidence)


def test_delivery_assessment_can_use_a_published_coverage_value():
    offer = f"{SELLER}: моцарелла оптом, доставка: вся Россия."
    source = document(offer)
    item = candidate(
        source,
        offer=offer,
        delivery_regions="вся Россия",
        delivery_to_target="confirmed",
        quotes=dict.fromkeys(("delivery_regions", "delivery_to_target"), offer),
    )

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.geo_status is GeoStatus.DELIVERY_CONFIRMED
    assert supplier.delivery_regions == "вся Россия"


def test_exclusion_without_offer_context_requires_clarification_even_with_local_address():
    address = f"{SELLER}: склад: Москва."
    restriction = "Доставку в Москву не осуществляем."
    source = document(f"{OFFER} {address} {restriction}")
    item = candidate(
        source,
        location="Москва",
        location_matches_region=True,
        delivery_to_target="not_served",
        quotes={
            "location": address,
            "location_matches_region": address,
            "delivery_to_target": restriction,
        },
    )

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.geo_status is GeoStatus.NEEDS_CLARIFICATION
    assert all(entry.field != "delivery_to_target" for entry in supplier.evidence)


def test_exclusion_for_another_offer_of_same_seller_does_not_filter_candidate():
    first_offer = f"{SELLER}: моцарелла оптом, партия А."
    second_offer = f"{SELLER}: моцарелла оптом, партия Б."
    restriction = f"{second_offer} Доставка в регион Москва не осуществляется."
    source = document(first_offer, restriction)
    first = candidate(
        source,
        offer=first_offer,
        delivery_to_target="not_served",
        quotes={"delivery_to_target": restriction},
    )
    second = candidate(
        source,
        offer=second_offer,
        delivery_to_target="not_served",
        quotes={"delivery_to_target": restriction},
    )

    supplier, = validate_suppliers([first, second], source, REQUEST)

    assert supplier.geo_status is GeoStatus.NEEDS_CLARIFICATION
    assert any(entry.field == "product" and entry.quote == first_offer for entry in supplier.evidence)
    assert all(entry.field != "delivery_to_target" for entry in supplier.evidence)


@pytest.mark.parametrize(
    ("delivery", "expected_status"),
    [
        (None, GeoStatus.LOCAL_DELIVERY_UNKNOWN),
        ("confirmed", GeoStatus.DELIVERY_CONFIRMED),
    ],
)
def test_geo_status_uses_supported_typed_assessments(delivery, expected_status):
    address = f"{SELLER}: склад: Москва."
    offer = f"{SELLER}: моцарелла оптом, доставка: Москва." if delivery else OFFER
    source = document(offer, address)
    item = candidate(
        source,
        offer=offer,
        location="Москва",
        location_matches_region=True,
        delivery_to_target=delivery,
        delivery_regions="Москва" if delivery else None,
        quotes={
            "location": address,
            "location_matches_region": address,
            "delivery_to_target": offer if delivery else None,
            "delivery_regions": offer if delivery else None,
        },
    )

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.geo_status is expected_status
    assert supplier.location == "Москва"
    assert supplier.delivery_regions == ("Москва" if delivery else None)


def test_u2b_location_is_preserved_with_separate_name_and_address_quotes():
    address = "г. Санкт-Петербург, ул. Салова, 27 лит Х"
    product = "Пищевые контейнеры"
    product_quote = "Пищевые контейнеры для кондитерских изделий"
    b2b_quote = "Кондитерская упаковка оптом и в розницу"
    title = f"{b2b_quote} в Санкт-Петербурге | {product_quote}"
    phone = "+7 (812) 602-98-97"
    email = "78@u2b.ru"
    # Контактный блок из supplier_scout_03_spb_diagnostic_2026-12-06.json.
    source = SourceDocument(
        id="4a81ee06-0a5f-4919-9416-6d2b50b4c45e",
        url="https://spb.u2b.ru/catalog/konditerskaya_upakovka",
        title=title,
        content="\n\n".join((
            '[![U2B](/upload/CPremier/9d9/03wx8jxvn5u3me25hxg923082s9vgtct.png "U2B")](/)',
            "Телефоны",
            f"[{phone}](tel:+78126029897)",
            "E-mail",
            f"[{email}](mailto:{email})",
            "Адрес",
            address,
        )),
    )
    item = candidate(
        source,
        name="U2B",
        product=product,
        location=address,
        location_matches_region=True,
        phone=phone,
        email=email,
        website="https://spb.u2b.ru",
        quotes={
            "name": "U2B",
            "product": title,
            "product_match": product_quote,
            "is_b2b": b2b_quote,
            "location": address,
            "location_matches_region": address,
            "phone": phone,
            "email": email,
        },
    )
    request = SearchRequest(product=product, region="Санкт-Петербург")

    supplier, = validate_suppliers([item], source, request)

    assert supplier.location == address
    assert supplier.geo_status is GeoStatus.LOCAL_DELIVERY_UNKNOWN


def test_location_from_another_seller_block_is_discarded():
    address = "г. Санкт-Петербург, ул. Тестовая, 10"
    source = document(
        f"Продавец: {SELLER}",
        OFFER,
        "",
        "Продавец: Молочный склад",
        "Молочный склад: моцарелла оптом.",
        f"Адрес: {address}",
    )
    item = candidate(
        source,
        location=address,
        location_matches_region=True,
        quotes={
            "name": SELLER,
            "location": address,
            "location_matches_region": address,
        },
    )
    request = SearchRequest(product=REQUEST.product, region="Санкт-Петербург")

    supplier, = validate_suppliers([item], source, request)

    assert supplier.location is None
    assert supplier.geo_status is GeoStatus.NEEDS_CLARIFICATION


def test_catalog_contacts_after_external_seller_logo_are_discarded():
    address = "г. Санкт-Петербург, ул. Каталожная, 12"
    source = document(
        OFFER,
        "",
        f"[![{SELLER}](/logos/seller.png)](https://seller.example/)",
        "Телефон",
        "+7 (812) 555-01-23",
        "Адрес",
        address,
    )
    item = candidate(
        source,
        location=address,
        location_matches_region=True,
        quotes={"name": SELLER, "location": address, "location_matches_region": address},
    )
    request = SearchRequest(product=REQUEST.product, region="Санкт-Петербург")

    supplier, = validate_suppliers([item], source, request)

    assert supplier.location is None
    assert supplier.geo_status is GeoStatus.NEEDS_CLARIFICATION
    assert all(entry.field not in {"location", "location_matches_region"} for entry in supplier.evidence)


def test_delivery_exclusion_for_another_product_does_not_filter_offer():
    other_product = "Чеддер не доставляем в Москву."
    source = document(f"{OFFER} {other_product}")
    item = candidate(source, delivery_to_target="not_served", quotes={"delivery_to_target": other_product})

    supplier, = validate_suppliers([item], source, REQUEST)

    assert supplier.product == "моцарелла"
    assert supplier.geo_status == "needs_clarification"
    assert all(entry.field != "delivery_to_target" for entry in supplier.evidence)
