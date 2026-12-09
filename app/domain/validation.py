import re
from collections import Counter, defaultdict
from collections.abc import Sequence

from pydantic import AnyHttpUrl, TypeAdapter, ValidationError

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

_EXTENSION_LABEL = r"(?:доб\.?|добавочный|ext\.?)"
_PHONE = re.compile(
    r"(?<![\w+])\+?\d(?:[ .()\-]*\d){9,14}"
    rf"(?:\s*{_EXTENSION_LABEL}\s*\d+)?(?![\w-])",
    re.IGNORECASE,
)
_EXTENSION = re.compile(rf"{_EXTENSION_LABEL}\s*(\d+)$", re.IGNORECASE)
_EXTENSION_START = re.compile(rf"\s*{_EXTENSION_LABEL}(?=\s|\d|\Z)", re.IGNORECASE)
_EMAIL = re.compile(r"(?<![\w.+@-])[\w.+%-]+@[a-z0-9-]+(?:\.[a-z0-9-]+)+", re.IGNORECASE)
_URL = re.compile(r"https?://[^\s<>\x22\x27«»]+", re.IGNORECASE)
_URL_TYPE = TypeAdapter(AnyHttpUrl)
_CURRENCY = re.compile(r"[₽$€]|(?<!\w)(?:руб|RUB|USD|EUR)(?!\w)", re.IGNORECASE)
_COMMERCIAL_PREFIXES = {
    "price": ("цена: ", "стоимость: "),
    "min_order": ("минимальный заказ: ", "при заказе "),
    "delivery_terms": ("условия доставки: ",),
}
_CONTACT_HEADING = re.compile(r"Контакты(?: компании)?(?:: ?| )(?P<name>.+)", re.IGNORECASE)
_LINKED_LOGO = re.compile(r"\[!\[(?P<name>[^\]]+)\]\([^()]+\)\]\(/\)")
_CONTACT_ENTRY = (
    rf"(?:Телефоны?\n(?:\[{_PHONE.pattern}\]\(tel:[+\d]+\)|{_PHONE.pattern})"
    rf"|(?:E-mail|Электронная почта)\n(?:\[{_EMAIL.pattern}\]\(mailto:[^\s)]+\)|{_EMAIL.pattern}))"
)
_ADDRESS_BLOCK = re.compile(
    rf"^(?P<heading>[^\n]+)\n(?P<contacts>(?:{_CONTACT_ENTRY}\n)*)"
    r"Адрес(?:\n|: *)(?P<address>[^\n]+)$",
    re.IGNORECASE | re.MULTILINE,
)


def _literal_pattern(value: str) -> str:
    return rf"(?<!\w){re.escape(normalize_whitespace(value))}(?!\w)"


def _contains(text: str, value: str) -> bool:
    value = normalize_whitespace(value)
    return bool(value and re.search(
        _literal_pattern(value), normalize_whitespace(text), re.IGNORECASE,
    ))


def phone_key(value: str) -> tuple[str, str] | None:
    if not _PHONE.fullmatch(value):
        return None
    extension = _EXTENSION.search(value)
    digits = re.sub(r"\D", "", value[:extension.start()] if extension else value)
    if len(digits) == 11 and digits[0] == "8" and not value.startswith("+"):
        digits = "7" + digits[1:]
    return digits, extension[1] if extension else ""


def email_key(value: str) -> tuple[str, str] | None:
    if not _EMAIL.fullmatch(value):
        return None
    local, domain = value.rsplit("@", 1)
    return local, domain.casefold()


def _http_url(value: str) -> AnyHttpUrl | None:
    try:
        url = _URL_TYPE.validate_python(value)
    except ValidationError:
        return None
    return url if url.username is None and url.password is None else None


_CONTACT_FORMATS = {
    "phone": (_PHONE, phone_key),
    "email": (_EMAIL, email_key),
    "website": (_URL, _http_url),
}


def contact_evidence(
    field: str, value: str, name: str, evidence: list[Evidence], texts: Sequence[str],
) -> tuple[list[Evidence], bool]:
    pattern, key = _CONTACT_FORMATS[field]
    expected = key(value.strip())
    if expected is None:
        return [], False

    # Match against the excerpt so a quote cannot omit an extension or URL suffix.
    occurrences = []
    for text in texts:
        for match in pattern.finditer(text):
            published = match[0].rstrip(".,;")
            if key(published) == expected:
                occurrences.append((text, match.start(), match.start() + len(published)))

    supported = []
    contact_page = False
    for item in evidence:
        quote = normalize_whitespace(item.quote)
        if not _contains(quote, name):
            continue
        prefixes = [
            text[match.start():start]
            for text, start, end in occurrences
            for match in re.finditer(re.escape(quote), text)
            if match.start() <= start and end <= match.end()
        ]
        if prefixes:
            supported.append(item)
        if field == "website":
            contact_page |= any(
                _contains(prefix, label)
                for prefix in prefixes
                for label in ("форма связи", "страница контактов")
            )
    return supported, contact_page


def _named_phone_evidence(
    value: str, name: str, evidence: list[Evidence], texts: tuple[str, str],
) -> list[Evidence]:
    expected = phone_key(value.strip())
    if expected is None:
        return []

    seller = " +".join(re.escape(part) for part in name.split())
    label = re.compile(
        rf'(?<!\w)Телефон(?: +компании)? +(?:«{seller}»|"{seller}"|{seller}) *: *\Z',
        re.IGNORECASE,
    )
    occurrences = 0
    named = []
    for text in texts:
        # Keep line boundaries and source offsets while allowing horizontal whitespace.
        searchable = re.sub(r"[^\S\r\n]", " ", text)
        for number in _PHONE.finditer(searchable):
            if phone_key(normalize_whitespace(number[0])) != expected:
                continue
            occurrences += 1
            start, end = number.span()
            if _EXTENSION_START.match(searchable, end):
                continue
            line_start = max(searchable.rfind("\n", 0, start), searchable.rfind("\r", 0, start)) + 1
            owner = label.search(searchable[line_start:start])
            if owner is not None:
                block = text[line_start + owner.start():end]
                punctuation = text[end:end + 1]
                named.append((block, normalize_whitespace(number[0]), punctuation))

    supported = []
    for item in evidence:
        for block, number, punctuation in named:
            quote = normalize_whitespace(item.quote)
            if punctuation in {".", ",", ";"}:
                quote = quote.removesuffix(punctuation)
            normalized_block = normalize_whitespace(block)
            if quote == normalized_block:
                supported.append(item)
                break
            if occurrences == 1 and quote.endswith(number) and normalized_block.endswith(quote):
                supported.append(item.model_copy(update={"quote": block}))
                break
    return supported


def _offer_evidence(
    evidence: list[Evidence], anchors: set[str], other_anchors: set[str],
) -> list[Evidence]:
    supported = []
    for item in evidence:
        quote = normalize_whitespace(item.quote)
        if any(anchor in quote for anchor in anchors) and not any(anchor in quote for anchor in other_anchors):
            supported.append(item)
    return supported


def _offer_anchors(candidate: SupplierCandidate, source: SourceDocument, texts: tuple[str, str]) -> set[str]:
    if candidate.source_id != source.id or candidate.source_url != source.url:
        return set()
    anchors = set()
    for item in candidate.evidence:
        if item.field != "product" or item.source_id != source.id:
            continue
        quote = normalize_whitespace(item.quote)
        if _contains(quote, candidate.name) and _contains(quote, candidate.product):
            if sum(text.count(quote) for text in texts) == 1:
                anchors.add(quote)
    return anchors


def _commercial_evidence(
    field: str,
    value: str,
    evidence: list[Evidence],
    texts: tuple[str, str],
    candidate: SupplierCandidate,
) -> list[Evidence]:
    value = normalize_whitespace(value).casefold().rstrip(".")
    if not value:
        return []
    supported = []
    for item in evidence:
        quote = normalize_whitespace(item.quote).rstrip(".")
        # A broad quote can span an offer that Gemini did not return as a candidate.
        if any(
            len(re.findall(_literal_pattern(label), quote, re.IGNORECASE)) > 1
            for label in {candidate.name, candidate.product}
        ):
            continue
        if field == "price" and len(_CURRENCY.findall(quote)) > 1:
            continue
        folded = quote.casefold()
        if not folded.endswith(value):
            continue
        prefix = folded[:-len(value)]
        delimited = prefix.endswith(_COMMERCIAL_PREFIXES[field])
        if field == "price" and prefix.endswith(", "):
            delimited |= bool(_CURRENCY.search(value))
        if field == "delivery_terms" and value.startswith(("доставка ", "самовывоз ")):
            delimited |= prefix.endswith((". ", ", ", ": "))
        if not delimited:
            continue
        if any(
            match.end() == len(text) or text[match.end():match.end() + 2] in {".", ". "}
            for text in texts
            for match in re.finditer(re.escape(quote), text)
        ):
            supported.append(item)
    return supported if len(supported) == len(evidence) else []


def _delivery_mentions(quote: str, territory: str) -> bool:
    quote = normalize_whitespace(quote)
    # Use the literal label as a conservative gate, leaving geographical meaning to Gemini.
    return any(
        _contains(quote[label.end():], territory)
        for label in re.finditer(_literal_pattern("доставка"), quote, re.IGNORECASE)
    )


def _title_delivery_mentions(quote: str, territory: str, offer: str, product: str, title: str) -> bool:
    quote = normalize_whitespace(quote)
    if quote == title:
        quote = offer
    quote_start = offer.find(quote)
    if not quote or quote_start < 0:
        return False

    city = normalize_whitespace(territory)
    if not city:
        return False
    # Match common prepositional forms without loosening the city boundary.
    ending = city[-1].casefold()
    suffixes = {"а": "е", "я": "е", "ь": "[еи]", "й": "е"}
    forms = [re.escape(city)]
    if ending in suffixes:
        forms.append(re.escape(city[:-1]) + suffixes[ending])
    elif ending in "бвгджзклмнпрстфхцчшщ":
        forms.append(re.escape(city) + "е")
    # Match the complete offer so text outside the quote cannot qualify delivery.
    product = re.escape(normalize_whitespace(product))
    match = re.fullmatch(
        rf"{product} оптом (?P<delivery>в (?:{'|'.join(forms)}) с доставкой)"
        r"(?:(?: | *[,–—-] *)(?:и )?по (?:лучшим |выгодным |низким |оптовым |доступным )?ценам)?"
        r" *[.!]?",
        offer,
        re.IGNORECASE,
    )
    return (
        match is not None
        and quote_start <= match.start("delivery")
        and match.end("delivery") <= quote_start + len(quote)
    )


def _location_blocks(content: str, name: str, address: str) -> list[str]:
    lines = "\n".join(normalize_whitespace(line) for line in content.splitlines() if line.strip())
    blocks = []
    for match in _ADDRESS_BLOCK.finditer(lines):
        heading = _CONTACT_HEADING.fullmatch(match["heading"])
        # A standalone logo identifies the owner only in a structured contact block.
        if heading is None and match["contacts"]:
            heading = _LINKED_LOGO.fullmatch(match["heading"])
        if heading is None or heading["name"].casefold() != name.casefold():
            continue
        if match["address"].casefold() == address.casefold():
            blocks.append(normalize_whitespace(match[0]))
    return blocks


def _geo_status(
    candidate: SupplierCandidate,
    region: str,
    evidence: dict[str, list[Evidence]],
    supported: dict[str, list[Evidence]],
    anchors: set[str],
    other_anchors: set[str],
    title: str,
) -> GeoStatus | None:
    offer, _, seller = title.rpartition(" | ")
    # A seller byline scopes the product title to one supplier.
    title_offer = (
        offer
        if seller.casefold() == normalize_whitespace(candidate.name).casefold()
        and not any(anchor in title for anchor in other_anchors)
        else ""
    )
    if candidate.delivery_regions:
        delivery_regions = [
            item for item in _offer_evidence(evidence["delivery_regions"], anchors, other_anchors)
            if _delivery_mentions(item.quote, candidate.delivery_regions)
        ]
        delivery_regions.extend(
            item for item in evidence["delivery_regions"]
            if item not in delivery_regions
            and _title_delivery_mentions(item.quote, candidate.delivery_regions, title_offer, candidate.product, title)
        )
        supported["delivery_regions"] = delivery_regions

    if candidate.delivery_to_target is not None:
        territories = (region,)
        if (
            candidate.delivery_to_target == "confirmed"
            and candidate.delivery_regions is not None
            and supported.get("delivery_regions")
        ):
            territories += (candidate.delivery_regions,)
        delivery = [
            item for item in _offer_evidence(evidence["delivery_to_target"], anchors, other_anchors)
            if any(_delivery_mentions(item.quote, territory) for territory in territories)
        ]
        if candidate.delivery_to_target == "confirmed":
            delivery.extend(
                item for item in evidence["delivery_to_target"]
                if item not in delivery
                and _title_delivery_mentions(item.quote, region, title_offer, candidate.product, title)
            )
        if not delivery:
            supported.pop("location_matches_region", None)
            return GeoStatus.NEEDS_CLARIFICATION
        if candidate.delivery_to_target == "not_served":
            return None
        supported["delivery_to_target"] = delivery
        supported.pop("location_matches_region", None)
        return GeoStatus.DELIVERY_CONFIRMED
    if (
        candidate.location_matches_region is True
        and supported.get("location")
        and supported.get("location_matches_region")
    ):
        return GeoStatus.LOCAL_DELIVERY_UNKNOWN

    supported.pop("location_matches_region", None)
    return GeoStatus.NEEDS_CLARIFICATION


def _validate_candidate(
    candidate: SupplierCandidate,
    source: SourceDocument,
    request: SearchRequest,
    texts: tuple[str, str],
    content: str,
    phone_texts: tuple[str, str],
    anchors: set[str],
    other_anchors: set[str],
) -> Supplier | str:
    if candidate.source_id != source.id or candidate.source_url != source.url:
        return "source_mismatch"
    if candidate.is_b2b is not True or candidate.product_match not in ("exact", "related"):
        return "b2b_or_product_mismatch"
    if candidate.product_match == "related" and not _contains(candidate.product, request.product):
        return "related_product_mismatch"

    evidence: dict[str, list[Evidence]] = defaultdict(list)
    for item in candidate.evidence:
        quote = normalize_whitespace(item.quote)
        if item.source_id == source.id and quote and any(quote in text for text in texts):
            evidence[item.field].append(item)

    supported = {
        "name": [item for item in evidence["name"] if _contains(item.quote, candidate.name)],
        "product": [item for item in evidence["product"] if _contains(item.quote, candidate.product)],
        "product_match": [
            item for item in evidence["product_match"] if _contains(item.quote, candidate.product)
        ],
        "is_b2b": evidence["is_b2b"],
    }
    if not all(supported.values()):
        return "missing_required_evidence"

    if candidate.location:
        name = normalize_whitespace(candidate.name)
        address = normalize_whitespace(candidate.location)
        blocks = _location_blocks(content, name, address)
        for field in ("location", "location_matches_region"):
            supported[field] = [
                item for item in evidence[field]
                if _contains(item.quote, address) and (
                    _contains(item.quote, name)
                    or any(normalize_whitespace(item.quote) in block for block in blocks)
                )
            ]

    complete_title = normalize_whitespace(phone_texts[0])
    geo_status = _geo_status(candidate, request.region, evidence, supported, anchors, other_anchors, complete_title)
    if geo_status is None:
        return "region_excluded"

    values = {
        field: getattr(candidate, field) if supported.get(field) else None
        for field in ("location", "delivery_regions")
    }
    website_contact = False
    for field in _CONTACT_FORMATS:
        value = getattr(candidate, field)
        values[field] = None
        if not value or not evidence[field]:
            continue
        if field == "phone":
            supported[field] = _named_phone_evidence(value, candidate.name, evidence[field], phone_texts)
        else:
            supported[field], contact_page = contact_evidence(
                field, value, candidate.name, evidence[field], texts,
            )
            website_contact |= contact_page
        if supported[field]:
            values[field] = _http_url(value) if field == "website" else value
    for field in _COMMERCIAL_PREFIXES:
        value = getattr(candidate, field)
        scoped = _offer_evidence(evidence[field], anchors, other_anchors)
        supported[field] = _commercial_evidence(field, value, scoped, texts, candidate) if value else []
        values[field] = value if supported[field] else None

    return Supplier(
        name=candidate.name,
        product=candidate.product,
        product_match=candidate.product_match,
        is_b2b=True,
        **values,
        evidence=[item.model_copy() for items in supported.values() for item in items],
        sources={source.id: source.url},
        geo_status=geo_status,
        contact_available=bool(values["phone"] or values["email"] or website_contact),
    )


def validate_suppliers(
    candidates: Sequence[SupplierCandidate],
    source: SourceDocument,
    request: SearchRequest,
    *,
    max_source_chars: int = DEFAULT_MAX_SOURCE_CHARS,
) -> list[Supplier]:
    suppliers, _ = validate_suppliers_with_rejections(
        candidates, source, request, max_source_chars=max_source_chars,
    )
    return suppliers


def validate_suppliers_with_rejections(
    candidates: Sequence[SupplierCandidate],
    source: SourceDocument,
    request: SearchRequest,
    *,
    max_source_chars: int,
) -> tuple[list[Supplier], Counter[str]]:
    title, content = source_excerpt(source, max_source_chars)
    texts = normalize_whitespace(title), normalize_whitespace(content)
    # Structural evidence needs complete lines and a complete title.
    if source.content[len(content):len(content) + 1] not in ("", "\n", "\r"):
        content = content.rpartition("\n")[0]
    phone_content = content
    if _EXTENSION_START.match(source.content, len(phone_content)):
        # The next line can continue the last visible number with an extension.
        phone_content = phone_content.rstrip().rpartition("\n")[0]
    phone_texts = (title if title == (source.title or "") else "", phone_content)
    # Offer-level evidence can extend a unique quoted product fragment, limited to one offer.
    offer_anchors = [_offer_anchors(candidate, source, texts) for candidate in candidates]
    all_anchors = set().union(*offer_anchors)
    suppliers = []
    rejections: Counter[str] = Counter()
    for candidate, anchors in zip(candidates, offer_anchors, strict=True):
        supplier = _validate_candidate(
            candidate, source, request, texts, content, phone_texts, anchors, all_anchors - anchors,
        )
        if isinstance(supplier, str):
            rejections[supplier] += 1
        else:
            suppliers.append(supplier)
    return suppliers, rejections
