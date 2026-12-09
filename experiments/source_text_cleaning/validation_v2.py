"""Experimental context-aware validation; deliberately not a production replacement.

Retains the existing validator and adds a narrow, fail-closed catalog path.
No network calls. Only evidence within the visible source excerpt is used.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from app.domain import validation as legacy
from app.models import (
    DEFAULT_MAX_SOURCE_CHARS, Evidence, GeoStatus, SearchRequest,
    SourceDocument, Supplier, SupplierCandidate, normalize_whitespace,
    source_excerpt,
)

_PRICE = re.compile(r'\d+(?:[.,]\d+)?\s*(?:₽|руб\.?|RUB|USD|EUR|\$|€)(?:\s*/\s*(?:шт\.?|кг|л|упак\.?))?', re.I)
_MINIMUM = re.compile(r'(?:Минимальная партия|Минимальный заказ):\s*(.+)', re.I)
_PRODUCT_LINK = re.compile(r'\[([^\[\]]+)\]\(/(?:catalog|product|products|goods|shop|item|items)/[^\s()]+\)')
_OWNER_MARKER = re.compile(r'^(?:#{1,6}\s+)?(?:Продавец|Поставщик|Контакты(?: компании)?|Магазин)\s*:\s*(.+)$', re.I)
_DELIVERY = re.compile(r'достав\w*|поставк\w*', re.I)
# Conservative blockers, not a general Russian-language negation parser.
_RESTRICTION = re.compile(r'\b(?:не|нет|без|кроме|исключ\w*|только|лишь|огранич\w*|при условии|по запросу|по согласованию|если|партн[её]р\w*|друг\w* продав\w*)\b', re.I)
# Explicitly bounded geography for this offline MVP experiment, not a gazetteer.
_RUSSIAN_TEST_REGIONS = frozenset({'москва', 'казань', 'санкт-петербург', 'россия'})
_NATIONWIDE = re.compile(r'(?:осуществляем доставку|доставляем|доставка)\s+по всей России', re.I)


def _norm(text: str) -> str:
    return normalize_whitespace(text)


def _lines(text: str) -> list[str]:
    return [_norm(line) for line in text.splitlines() if line.strip()]


def _visible(source: SourceDocument, limit: int) -> tuple[str, str]:
    title, content = source_excerpt(source, limit)
    # Do not use an incomplete structural line or title. Do not inspect hidden facts.
    if source.content[len(content):len(content)+1] not in ('', '\n', '\r'):
        content = content.rpartition('\n')[0]
    if legacy._EXTENSION_START.match(source.content, len(content)):
        content = content.rstrip().rpartition('\n')[0]
    return (title if title == (source.title or '') else ''), content


def _owner_blocks(content: str, name: str) -> list[tuple[str, str]]:
    """Reuse the original structured-address grammar, including its root-logo rule."""
    lines = '\n'.join(_lines(content))
    blocks = []
    for match in legacy._ADDRESS_BLOCK.finditer(lines):
        heading = legacy._CONTACT_HEADING.fullmatch(match['heading'])
        if heading is None and match['contacts']:
            heading = legacy._LINKED_LOGO.fullmatch(match['heading'])
        if heading is not None:
            blocks.append((heading['name'], match[0]))
    return [(owner, block) for owner, block in blocks if owner.casefold() == name.casefold()]


def _catalog_scope(content: str, name: str, candidates: Sequence[SupplierCandidate]) -> bool:
    """Only expand evidence on a page with a root-linked owner and labeled contacts.

    Explicit competing owners disable the extension. This is a heuristic, not a
    proof that an arbitrary site is not a marketplace.
    """
    name = _norm(name)
    if any(_norm(c.name).casefold() != name.casefold() for c in candidates):
        return False
    if not _owner_blocks(content, name):
        return False
    root_owner = False
    for line in _lines(content):
        logo = legacy._LINKED_LOGO.fullmatch(line)
        heading = legacy._CONTACT_HEADING.fullmatch(line)
        marker = _OWNER_MARKER.fullmatch(line)
        if logo:
            if logo['name'].casefold() != name.casefold():
                return False
            root_owner = True
        if heading and heading['name'].casefold() != name.casefold():
            return False
        if marker and marker[1].casefold() != name.casefold():
            return False
    return root_owner


def _field_evidence(candidate: SupplierCandidate, field: str, block: str) -> list[Evidence]:
    text = _norm(block)
    return [e for e in candidate.evidence if e.field == field
            and e.source_id == candidate.source_id and _norm(e.quote)
            and _norm(e.quote) in text]


def _contact(candidate: SupplierCandidate, field: str, blocks: list[tuple[str, str]]) -> list[Evidence]:
    value = getattr(candidate, field)
    if not value:
        return []
    pattern, key = legacy._CONTACT_FORMATS[field]
    expected = key(value.strip())
    if expected is None:
        return []
    for _, block in blocks:
        lines = block.splitlines()
        for i, line in enumerate(lines[:-1]):
            labels = ('телефон', 'телефоны') if field == 'phone' else ('e-mail', 'электронная почта')
            if line.casefold() not in labels:
                continue
            published = lines[i+1]
            # Only a visible value or a matching tel:/mailto: link, never a messenger URL.
            linked = re.fullmatch(r'\[([^\]]+)\]\((tel|mailto):([^\s)]+)\)', published, re.I)
            if linked:
                if linked[2].lower() != ('tel' if field == 'phone' else 'mailto'):
                    continue
                if key(linked[3]) != expected:
                    continue
                published = linked[1]
            if not pattern.fullmatch(published) or key(published) != expected:
                continue
            if field == 'phone' and i+2 < len(lines) and legacy._EXTENSION_START.match(lines[i+2]):
                continue
            for e in _field_evidence(candidate, field, block):
                if _norm(published) in _norm(e.quote):
                    return [e]
    return []


def _product_record(content: str, product: str) -> tuple[str, str, str | None] | None:
    """Recognize a complete price/name/stock/code/quantity catalog row.

    No search across neighboring cards; unrecognized layouts remain legacy-only.
    """
    lines = _lines(content)
    product = _norm(product)
    matches = []
    for i, line in enumerate(lines):
        link = _PRODUCT_LINK.fullmatch(line)
        label = link[1] if link else line
        if label == product:
            matches.append(i)
    if len(matches) != 1:
        return None
    i = matches[0]
    if i == 0 or not _PRICE.fullmatch(lines[i-1]):
        return None
    j = i + 1
    while j < len(lines) and lines[j] == '0' and j < i+3:
        j += 1
    if j+1 >= len(lines) or lines[j].casefold() != 'в наличии' or not re.fullmatch(r'Код:\s*[\w-]+', lines[j+1], re.I):
        return None
    j += 2
    minimum = None
    if j < len(lines) and (m := _MINIMUM.fullmatch(lines[j])):
        minimum = m[1]
        j += 1
    while j < len(lines) and re.fullmatch(r'Количество в (?:коробке|упаковке):\s*\d+\s*шт\.?', lines[j], re.I):
        j += 1
    return '\n'.join(lines[i-1:j]), lines[i-1], minimum


def _commercial(candidate: SupplierCandidate, record: tuple[str, str, str | None], field: str) -> list[Evidence]:
    block, price, minimum = record
    value = getattr(candidate, field)
    published = price if field == 'price' else minimum
    if not value or published is None or _norm(value) != published:
        return []
    for e in _field_evidence(candidate, field, block):
        quote = _norm(e.quote)
        if field == 'price' and legacy._contains(quote, price):
            # Evidence cannot cross into a second product or give a partial price.
            return [e]
        if field == 'min_order' and any(_norm(line) in quote for line in block.splitlines() if _MINIMUM.fullmatch(line)):
            return [e]
    return []


def _delivery_evidence(candidate: SupplierCandidate, request: SearchRequest, title: str,
                       content: str, supplier: Supplier) -> tuple[list[Evidence], list[Evidence]]:
    """Narrow support for explicit affirmative delivery statements.

    Nationwide scope requires a local region already present in the validated
    address and Gemini's confirmed geography. The experiment is limited to
    the explicitly listed Russian test localities; other nationwide targets remain
    unconfirmed until a general region map or another safe policy is provided.
    """
    if candidate.delivery_to_target != 'confirmed' or not candidate.delivery_regions:
        return [], []
    # Inspect entire visible lines around delivery, not just the quoted substring.
    delivery_lines = [line for line in _lines(title+'\n'+content) if _DELIVERY.search(line)]
    sentences = [sentence for line in delivery_lines
                 for sentence in re.split(r'(?<=[.!?])\s+', line)
                 if _DELIVERY.search(sentence)]
    if any(_RESTRICTION.search(sentence) for sentence in sentences):
        return [], []
    # Also block separate explicit exclusions, even on an adjacent line.
    if any(re.search(r'\b(?:кроме|исключая|за исключением|не обслуживаем|не отправляем|не возим)\b', line, re.I)
           for line in _lines(content)):
        return [], []
    target = _norm(request.region)
    scope = _norm(candidate.delivery_regions)
    nationwide = scope.casefold() == 'по всей россии'
    if nationwide:
        if target.casefold() not in _RUSSIAN_TEST_REGIONS:
            return [], []
        if not (supplier.location and candidate.location_matches_region is True and legacy._contains(supplier.location, target)):
            return [], []
        positive = _NATIONWIDE
    else:
        if scope.casefold() != target.casefold():
            return [], []
        positive = re.compile(r'(?:осуществляем доставку|доставляем|доставка)\s+(?:в\s+)?'+re.escape(target)+r'(?!\w)', re.I)
    for sentence in sentences:
        if not positive.search(sentence):
            continue
        regions = [e for e in _field_evidence(candidate, 'delivery_regions', sentence)
                   if legacy._contains(e.quote, scope) and positive.search(_norm(e.quote))]
        delivery = [e for e in _field_evidence(candidate, 'delivery_to_target', sentence)
                    if positive.search(_norm(e.quote))]
        if regions and delivery:
            return regions, delivery
    return [], []


def validate_suppliers_with_rejections(candidates: Sequence[SupplierCandidate], source: SourceDocument,
                                      request: SearchRequest, *, max_source_chars: int) -> tuple[list[Supplier], Counter[str]]:
    suppliers, rejected = legacy.validate_suppliers_with_rejections(candidates, source, request, max_source_chars=max_source_chars)
    title, content = _visible(source, max_source_chars)
    result = []
    for supplier in suppliers:
        matching = [c for c in candidates if c.name == supplier.name and c.product == supplier.product
                    and c.source_id == source.id and c.source_url == source.url]
        if len(matching) != 1 or not _catalog_scope(content, supplier.name, candidates):
            result.append(supplier)
            continue
        candidate = matching[0]
        record = _product_record(content, candidate.product)
        if record is None:
            result.append(supplier)
            continue
        # Re-evaluate these fields only in the recognized catalog path. In particular,
        # an email containing the brand name is not sufficient ownership evidence.
        blocks = _owner_blocks(content, _norm(candidate.name))
        supported = {f: _contact(candidate, f, blocks) for f in ('phone', 'email')}
        supported.update({f: _commercial(candidate, record, f) for f in ('price', 'min_order')})
        regions, delivery = _delivery_evidence(candidate, request, title, content, supplier)
        supported.update(delivery_regions=regions, delivery_to_target=delivery)
        updates = {f: getattr(candidate, f) if supported[f] else None for f in ('phone','email','price','min_order','delivery_regions')}
        geo = GeoStatus.DELIVERY_CONFIRMED if delivery else GeoStatus.NEEDS_CLARIFICATION
        if not delivery and supplier.geo_status == GeoStatus.LOCAL_DELIVERY_UNKNOWN:
            geo = GeoStatus.LOCAL_DELIVERY_UNKNOWN
        updates['geo_status'] = geo
        updates['evidence'] = [e.model_copy() for e in supplier.evidence if e.field not in supported] + [e.model_copy() for items in supported.values() for e in items]
        updates['contact_available'] = bool(updates['phone'] or updates['email'] or (
            supplier.website and supplier.contact_available and not (supplier.phone or supplier.email)))
        result.append(supplier.model_copy(update=updates))
    return result, rejected


def validate_suppliers(candidates: Sequence[SupplierCandidate], source: SourceDocument,
                       request: SearchRequest, *, max_source_chars: int = DEFAULT_MAX_SOURCE_CHARS) -> list[Supplier]:
    return validate_suppliers_with_rejections(candidates, source, request, max_source_chars=max_source_chars)[0]
