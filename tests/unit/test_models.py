import pytest
from pydantic import ValidationError

from app.models import SearchRequest, SourceDocument


def test_source_document_round_trips_through_json():
    source = SourceDocument(
        id="source-1", url="https://example.com/supplier", content="Поставки оптом"
    )

    assert source.model_dump(mode="json") == {
        "id": "source-1",
        "url": "https://example.com/supplier",
        "title": None,
        "content": "Поставки оптом",
    }
    assert SourceDocument.model_validate_json(source.model_dump_json()) == source


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", "  "),
        ("content", ""),
        ("content", " \t "),
        ("url", "file:///tmp/source"),
        ("url", "/supplier"),
    ],
)
def test_source_document_rejects_invalid_fields(field, value):
    data = {
        "id": "source-1",
        "url": "https://example.com/supplier",
        "content": "Поставки оптом",
    }
    data[field] = value

    with pytest.raises(ValidationError) as error:
        SourceDocument.model_validate(data)

    assert error.value.errors()[0]["loc"] == (field,)


def test_search_request_accepts_product_and_region():
    request = SearchRequest(product="моцарелла", region="Москва")

    assert request.model_dump() == {"product": "моцарелла", "region": "Москва"}


@pytest.mark.parametrize(("field", "value"), [
    ("product", ""), ("region", " \t "), ("product", "а" * 201), ("region", "а" * 201),
])
def test_search_request_rejects_blank_and_oversized_fields(field, value):
    data = {"product": "моцарелла", "region": "Москва", field: value}

    with pytest.raises(ValidationError) as error:
        SearchRequest.model_validate(data)

    assert error.value.errors()[0]["loc"] == (field,)
