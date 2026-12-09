"""Offline MVP validation experiment, not a production replacement.

Reuse format and proven structured-record helpers, not the previous validation
pipeline. A seller's own page may support separate contact/delivery quotes;
ambiguous ownership fails closed. Prices/MOQ remain optional and conservative.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from urllib.parse import urlsplit

from app.domain import validation as formats
from app.models import (
    DEFAULT_MAX_SOURCE_CHARS, Evidence, GeoStatus, SearchRequest,
    SourceDocument, Supplier, SupplierCandidate, normalize_whitespace,
)
from experiments.source_text_cleaning import validation_v2 as structure

norm = normalize_whitespace
_B2B = re.compile(r'опт\w*|юридическ\w+\s+лиц\w*|horeca|поставк\w*\s+бизнесу', re.I)
_NEG = re.compile(r'\b(?:не|нет|кроме|исключ\w*|только|лишь|по запросу|по согласованию|если)\b', re.I)
# Reject clearly marked restrictions anywhere in the visible page. This is a
# conservative heuristic, not a general negation or marketplace classifier.
_EXCLUSION = re.compile(r'\b(?:кроме|исключая|за исключением|не обслуживаем|не отправляем|не возим)\b', re.I)
_DELIVERY = re.compile(r'\b(?:достав(?:ка|ку|кой|ляем|им|ляется|ляются|ить)|поставки)\s+(?:по|в|до)\s+', re.I)
# Bounded aliases for the existing evaluation regions, not an external gazetteer.
_REGIONS = {
    'санкт-петербург': r'(?:санкт-петербург(?:е|у|а|ом)?|спб)',
    'москва': r'москв(?:а|е|у|ы|ой)',
    'казань': r'казан(?:ь|и|ью)',
    'россия': r'росси(?:я|и|ю)',
}

def _region_pattern(region):
    return re.compile(r'(?<!\w)'+_REGIONS.get(norm(region).casefold(), re.escape(norm(region)))+r'(?!\w)', re.I)


def _visible(source, limit):
    # Use complete structural text for evidence, including the terminal number.
    return structure._visible(source, limit)


def _evidence(c, texts):
    fields = defaultdict(list)
    for e in c.evidence:
        q = norm(e.quote)
        if e.source_id == c.source_id and q and any(q in t for t in texts):
            fields[e.field].append(e)
    return fields


def _own_page(c, candidates, title, content):
    """Require positive ownership evidence, not just one LLM candidate."""
    name = norm(c.name)
    if any(norm(other.name).casefold() != name.casefold() for other in candidates):
        return False
    if re.search(r'\b(?:маркетплейс|агрегатор|объявления продавцов|другие продавцы)\b', content, re.I):
        return False
    for line in structure._lines(content):
        for pattern in (formats._LINKED_LOGO, formats._CONTACT_HEADING, structure._OWNER_MARKER):
            m = pattern.fullmatch(line)
            if m and norm(m.group(1)).casefold() != name.casefold():
                return False
    # A named contact block, a seller byline, or explicit self-identification.
    if structure._owner_blocks(content, name):
        return True
    byline = re.search(r'(?:\||[—–])\s*'+re.escape(name)+r'\s*$', title, re.I)
    producer = re.search(r'от\s+производителя\s+[«"]?'+re.escape(name)+r'[»"]?\s*$', title, re.I)
    self_id = re.search(r'(?:компания\s+[«"]?'+re.escape(name)+r'[»"]?\s+предлагает|клиентов\s+компании\s+[«"]?'+re.escape(name)+r'[»"]?)', content, re.I)
    return bool(byline or producer or self_id)


def _matching_contact(c, field, evidence, published):
    key = formats._CONTACT_FORMATS[field][1]
    value = getattr(c, field)
    if not value or key(value.strip()) is None or key(published) != key(value.strip()):
        return []
    return [e for e in evidence[field] if norm(published) in norm(e.quote)]


def _contacts(c, ev, title, content, owned, source):
    result = {f: [] for f in ('phone','email','website')}
    if not owned:
        return result
    blocks = structure._owner_blocks(content, norm(c.name))
    # If a structured owner block exists, do not fall back to unrelated header copies.
    if blocks:
        return {**result, **{f: structure._contact(c, f, blocks) for f in ('phone','email')}}
    name = re.escape(norm(c.name))
    text = norm(content)
    # Explicitly named prose contact, not a number merely somewhere on the page.
    named = re.compile(r'компани[яи]\s+[«"]?'+name+r'[»"]?\s+(?:по\s+)?телефон(?:у)?\s*:?\s*$', re.I)
    for m in formats._PHONE.finditer(text):
        if named.search(text[max(0,m.start()-250):m.start()]) and not formats._EXTENSION_START.match(text,m.end()):
            result['phone'].extend(_matching_contact(c,'phone',ev,m[0]))
    # Explicitly labeled phone link under a delivery/contact heading on own page.
    for match in re.finditer(r'(?im)^#{1,6}\s+(?:Условия доставки|Контакты)[^\n]*\n\s*\[([^\]\n]+)\]\(([^\s)]+)\)', content):
        label, link = match.groups()
        parsed = urlsplit(link)
        telephone = re.search(r'(?:^|/)tel:([+\d]+)$', link, re.I)
        if not telephone or (parsed.scheme != 'tel' and (parsed.scheme not in ('http','https') or parsed.hostname != urlsplit(str(source.url)).hostname)):
            continue
        if formats.phone_key(norm(label)) is not None and formats.phone_key(norm(label)) == formats.phone_key(telephone[1]):
            if not formats._EXTENSION_START.match(content, match.end()):
                result['phone'].extend(_matching_contact(c,'phone',ev,norm(label)))
    # Flat text header: explicit Contacts marker, followed immediately by a
    # cluster of actual phone/email entries. Never search later product/form text.
    header = re.match(r'(?is)^.{0,180}?\bКонтакты\s+(?:О компании\s+)?(?P<contacts>(?:\+?\d[\d ()+.-]{8,30}\d\s*|[\w.+%-]+@[\w.-]+\s*)+)', text)
    if header:
        cluster = header['contacts']
        for field in ('phone','email'):
            pattern = formats._CONTACT_FORMATS[field][0]
            for m in pattern.finditer(cluster):
                if field == 'phone' and formats._EXTENSION_START.match(text, header.start('contacts')+m.end()):
                    continue
                result[field].extend(_matching_contact(c,field,ev,m[0]))
    # Website remains optional. A naked domain or product URL isn't a contact page.
    for field in result:
        result[field] = list({(e.field,e.quote): e for e in result[field]}.values())
    return result


def _delivery(c, ev, request, title, content, owned):
    if not owned or c.delivery_to_target != 'confirmed':
        return [], []
    region = _region_pattern(request.region)
    # Inspect full clauses, not only model-selected fragments. Separate explicit
    # exclusions are vetoes, including a different line from the positive quote.
    if _EXCLUSION.search(content):
        return [], []
    clauses = [norm(s) for s in re.split(r'(?<=[.!?;])\s+|\n+', content) if s.strip()]
    for clause in clauses:
        # Negation must modify delivery, not e.g. payment or a different region.
        # Keep explicit nationwide restrictions and unknown-scope denials fail closed.
        if re.search(r'\b(?:не\s+(?:осуществля\w*\s+)?достав\w*|достав\w*[^.!?;]{0,90}\bне\s+(?:осуществля\w*|доступ\w*|предоставля\w*|возмож\w*|производ\w*))', clause, re.I):
            return [], []
        if _DELIVERY.search(clause) and (region.search(clause) or re.search(r'всей\s+России',clause,re.I)) and _NEG.search(clause):
            return [], []
    nationwide_target = norm(request.region).casefold() in _REGIONS and bool(region.search(title) or region.search(content))

    def supports(e):
        q = norm(e.quote)
        if _NEG.search(q):
            return False
        for m in _DELIVERY.finditer(q):
            tail = q[m.end():]
            if region.match(tail):
                return True
            if nationwide_target and re.match(r'(?:всей\s+России|городу\s+и\s+всей\s+России)',tail,re.I):
                return True
        return False

    # Accept a correct independent delivery_regions citation as evidence of the
    # geo status, even if Gemini attached an unrelated delivery_to_target quote.
    valid = [e for e in ev['delivery_to_target']+ev['delivery_regions'] if supports(e)]
    if not valid:
        return [], []
    status = [valid[0].model_copy(update={'field':'delivery_to_target'})]
    # Preserve a region string only if the cited text actually contains it.
    regions = [e for e in ev['delivery_regions'] if c.delivery_regions and formats._contains(e.quote,c.delivery_regions) and supports(e)]
    return regions, status


def _validate(c, candidates, source, request, title, content):
    if c.source_id != source.id or c.source_url != source.url:
        return 'source_mismatch'
    if c.is_b2b is not True or c.product_match not in ('exact','related'):
        return 'b2b_or_product_mismatch'
    # Preserve the existing related policy until it is separately agreed/tested.
    if c.product_match == 'related' and not formats._contains(c.product,request.product):
        return 'related_product_mismatch'
    ev = _evidence(c,(norm(title),norm(content)))
    supported = {f:[e for e in ev[f] if formats._contains(e.quote,c.name if f=='name' else c.product)] for f in ('name','product','product_match')}
    supported['is_b2b'] = [e for e in ev['is_b2b'] if _B2B.search(e.quote) and not _NEG.search(e.quote)]
    if not all(supported.values()):
        return 'missing_required_evidence'
    owned = _own_page(c,candidates,title,content)
    # Existing structural address policy is unchanged for this experiment.
    if c.location:
        blocks = formats._location_blocks(content,norm(c.name),norm(c.location))
        supported['location'] = [e for e in ev['location'] if formats._contains(e.quote,c.location) and (formats._contains(e.quote,c.name) or any(norm(e.quote) in block for block in blocks))]
    supported.update(_contacts(c,ev,title,content,owned,source))
    record = structure._product_record(content,c.product) if owned else None
    for field in ('price','min_order'):
        supported[field] = structure._commercial(c,record,field) if record else []
    regions, delivery = _delivery(c,ev,request,title,content,owned)
    supported['delivery_regions'], supported['delivery_to_target'] = regions, delivery
    geo = GeoStatus.DELIVERY_CONFIRMED if delivery else GeoStatus.NEEDS_CLARIFICATION
    # Explicit model-reported exclusion is never promoted to a positive result.
    # Until exclusion evidence semantics are generalized, reject conservatively.
    if c.delivery_to_target == 'not_served':
        # A model flag by itself is not grounds for excluding a supplier.
        denied = any(_region_pattern(request.region).search(e.quote)
                     and re.search(r'достав\w*', e.quote, re.I)
                     and _NEG.search(e.quote) for e in ev['delivery_to_target'])
        if owned and denied:
            return 'region_excluded' 
    if not delivery and c.location_matches_region is True and supported.get('location') and _region_pattern(request.region).search(c.location):
        geo = GeoStatus.LOCAL_DELIVERY_UNKNOWN
    values = {f:getattr(c,f) if supported.get(f) else None for f in ('phone','email','website','location','price','min_order','delivery_regions','delivery_terms')}
    return Supplier(name=c.name,product=c.product,product_match=c.product_match,is_b2b=True,**values,
                    evidence=[e.model_copy() for items in supported.values() for e in items],
                    sources={source.id:source.url},geo_status=geo,contact_available=bool(values['phone'] or values['email']))


def validate_suppliers_with_rejections(candidates: Sequence[SupplierCandidate], source: SourceDocument,
                                      request: SearchRequest, *, max_source_chars: int) -> tuple[list[Supplier],Counter[str]]:
    title, content = _visible(source,max_source_chars)
    suppliers, rejections = [], Counter()
    for c in candidates:
        result = _validate(c,candidates,source,request,title,content)
        if isinstance(result,str):
            rejections[result] += 1
        else:
            suppliers.append(result)
    return suppliers,rejections


def validate_suppliers(candidates: Sequence[SupplierCandidate], source: SourceDocument,
                       request: SearchRequest, *, max_source_chars: int = DEFAULT_MAX_SOURCE_CHARS) -> list[Supplier]:
    return validate_suppliers_with_rejections(candidates,source,request,max_source_chars=max_source_chars)[0]
