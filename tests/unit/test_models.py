import pytest
from pydantic import ValidationError

from app.models import SourceDocument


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
