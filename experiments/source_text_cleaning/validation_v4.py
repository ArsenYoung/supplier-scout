"""Offline MVP validation experiment, not a production replacement.

Keep lexical provenance strict; semantic judgments remain the extractor's job.
Ambiguous ownership, optional commercial facts and geography fail closed.
The country/region mapping is intentionally limited to the existing test cases.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from urllib.parse import urlsplit

from app.domain import validation as fmt
from app.models import (DEFAULT_MAX_SOURCE_CHARS, Evidence, GeoStatus, SearchRequest,
                        SourceDocument, Supplier, SupplierCandidate, normalize_whitespace)
from experiments.source_text_cleaning import validation_v2 as structured
from experiments.source_text_cleaning import validation_v3 as previous

norm = normalize_whitespace
_B2B = re.compile(r'\b(?:опт\w*|юридическ\w+\s+лиц\w*|horeca|поставк\w*\s+бизнесу)\b', re.I)
_WHOLESALE = re.compile(r'\bопт\w*\b', re.I)
_THIRD_PARTY = re.compile(r'\b(?:маркетплейс|агрегатор|другие продавцы|объявления продавцов)\b', re.I)
_PARTNER = re.compile(r'\b(?:партн[её]р\w*|чуж\w*|покупател\w*|перевозчик\w*)\b', re.I)
_DENIAL = re.compile(r'\b(?:кроме|исключая|за исключением|не обслуживаем|не отправляем|не возим|не\s+(?:осуществля\w*\s+)?достав\w*|достав\w*[^.!?;]{0,90}\bне\s+(?:осуществля\w*|доступ\w*|предоставля\w*|возмож\w*|производ\w*))\b', re.I)
_DELIVERY = re.compile(r'\b(?:достав\w*\s+(?:осуществля\w*\s+)?(?:по|в|до)\s+)', re.I)
_COUNTRY = re.compile(r'(?:всей\s+России|РФ|России|городу\s+и\s+всей\s+России)(?!\w)', re.I)


def _name_matches(a, b):
    a, b = norm(a).casefold(), norm(b).casefold()
    return a == b or (len(b.split()) > 1 and a == ''.join(w[0] for w in b.split()))


def _scope(c, candidates, title, content):
    """Positive identification of a single seller; not a general site classifier."""
    if any(norm(x.name).casefold() != norm(c.name).casefold() for x in candidates):
        return False
    if _THIRD_PARTY.search(content):
        return False
    for line in structured._lines(content):
        for pattern in (fmt._LINKED_LOGO, fmt._CONTACT_HEADING, structured._OWNER_MARKER):
            m = pattern.fullmatch(line)
            if m and not _name_matches(c.name, m.group(1)):
                return False
    name = re.escape(norm(c.name))
    for marker in re.finditer(r'\b(?:Продавец|Поставщик|Контакты компании|Магазин)\s*:\s*', content, re.I):
        if not re.match(name+r'(?!\w)',content[marker.end():],re.I):
            return False
    title_owner = re.search(r'(?:\|\s*|[—–-]\s*|от\s+производителя\s+|поставщик\s+|интернет-магазине\s+)[«"]?'+name+r'[»"]?(?!\w)', title, re.I)
    body_owner = re.search(r'\b(?:компания|производитель|компании)\s+[«"]?'+name+r'[»"]?(?!\w)', content, re.I)
    return bool(title_owner or body_owner or previous._own_page(c,candidates,title,content))


def _proof(evs, field, quote, source_id):
    # Return an actual source span, not a fabricated or corrected quote.
    return Evidence(field=field,quote=quote,source_id=source_id)


def _contact_hits(c, field, ev, text):
    value = getattr(c,field)
    pattern,key = fmt._CONTACT_FORMATS[field]
    expected = key(value.strip()) if value else None
    if expected is None:
        return []
    hits=[]
    for m in pattern.finditer(text):
        if key(m[0]) != expected:
            continue
        if field=='phone' and fmt._EXTENSION_START.match(text,m.end()):
            continue
        hits.extend(e for e in ev[field] if norm(m[0]) in norm(e.quote) and norm(e.quote) in norm(text))
    return hits


def _contacts(c, ev, title, content, owned, source):
    # Retain strict structured contact blocks; never bypass a recognized block.
    out = previous._contacts(c,ev,title,content,owned,source)
    if not owned or structured._owner_blocks(content,norm(c.name)):
        return out
    text=norm(content)
    # Explicitly named contacts on a seller page (also usable on a seller's
    # listing). Limit to a short block ending at the next navigation boundary.
    named=re.search(r'\bКонтакты(?:\s+компании)?\s+'+re.escape(norm(c.name))+r'(?!\w)\s+(?P<block>[^#]{1,220})',text,re.I)
    if named:
        block=re.split(r'Написать нам|Товары и услуги|Отзывы',named['block'],maxsplit=1,flags=re.I)[0]
        if not _PARTNER.search(block):
            for f in ('phone','email'):
                out[f]=out[f] or _contact_hits(c,f,ev,block)
    # General site-header contact cluster: a labeled contact or a published
    # address on the very same hostname provides additional ownership context.
    # A naked number elsewhere on the page is not sufficient.
    header=text[:400]
    host=(urlsplit(str(source.url)).hostname or '').removeprefix('www.').casefold()
    email_anchor=any(m[0].rsplit('@',1)[1].casefold()==host for m in fmt._EMAIL.finditer(header))
    label=re.search(r'\bКонтакты\s+(?:Телефон\s*:\s*|О компании\s+)',header,re.I)
    if not _PARTNER.search(header) and (email_anchor or label):
        if email_anchor:
            for f in ('phone','email'):
                if f=='email' and (not c.email or c.email.rsplit('@',1)[-1].casefold()!=host):
                    continue
                out[f]=out[f] or _contact_hits(c,f,ev,header)
        elif label:
            m=fmt._PHONE.match(header,label.end())
            if m and not fmt._EXTENSION_START.match(header,m.end()):
                out['phone']=out['phone'] or _contact_hits(c,'phone',ev,header[label.start():m.end()])
    return out


def _delivery(c, ev, request, title, content, owned):
    if not owned or c.delivery_to_target!='confirmed':
        return [],[]
    if _DENIAL.search(title+'\n'+content) or re.search(r'\bдостав\w*[^.!?;\n]{0,90}\b(?:только\s+(?:по|в|до)|при условии)\b',title+'\n'+content,re.I):
        return [],[]
    region=previous._region_pattern(request.region)
    nationwide=norm(request.region).casefold() in previous._REGIONS
    def positive(q, in_title=False):
        if previous._NEG.search(q):
            return False
        for m in _DELIVERY.finditer(q):
            tail=q[m.end():]
            if region.match(tail) or (nationwide and _COUNTRY.match(tail)):
                return True
        # A seller's offer title may explicitly say "в Казани с доставкой".
        if in_title:
            for m in region.finditer(q):
                if re.match(r'\s+с\s+доставкой\b',q[m.end():],re.I):
                    return True
        return False
    valid=[]
    for e in ev['delivery_to_target']+ev['delivery_regions']:
        q=norm(e.quote)
        if positive(q,q in norm(title)):
            valid.append(e)
    if not valid:
        return [],[]
    regions=[e for e in ev['delivery_regions'] if c.delivery_regions and fmt._contains(e.quote,c.delivery_regions) and positive(norm(e.quote),norm(e.quote) in norm(title))]
    return regions,[valid[0].model_copy(update={'field':'delivery_to_target'})]


def _validate(c, candidates, source, request, title, content):
    if c.source_id!=source.id or c.source_url!=source.url:
        return 'source_mismatch'
    if c.is_b2b is not True or c.product_match not in ('exact','related'):
        return 'b2b_or_product_mismatch'
    # Do not loosen semantic acceptance on old Prompt v2 responses.
    if c.product_match=='related' and not fmt._contains(c.product,request.product):
        return 'related_product_mismatch'
    ev=previous._evidence(c,(norm(title),norm(content)))
    supported={f:[e for e in ev[f] if fmt._contains(e.quote,c.name if f=='name' else c.product)] for f in ('name','product')}
    if not all(supported.values()):
        return 'missing_required_evidence'
    owned=_scope(c,candidates,title,content)
    supported['is_b2b']=[e for e in ev['is_b2b'] if _B2B.search(e.quote) and not previous._NEG.search(e.quote)]
    # Explicit wholesale offer title is an independent source of B2B evidence.
    # No fuzzy matching or correction of Gemini's misspelled citation.
    if not supported['is_b2b'] and owned and fmt._contains(title,c.name) and all(fmt._contains(title,w) for w in re.findall(r'\w+',c.product)) and _WHOLESALE.search(title) and not previous._NEG.search(title):
        supported['is_b2b']=[_proof(ev,'is_b2b',title,c.source_id)]
    if not supported['is_b2b']:
        return 'missing_required_evidence'
    supported['product_match']=[e for e in ev['product_match'] if fmt._contains(e.quote,c.product)]
    if c.location:
        blocks=fmt._location_blocks(content,norm(c.name),norm(c.location))
        supported['location']=[e for e in ev['location'] if fmt._contains(e.quote,c.location) and (fmt._contains(e.quote,c.name) or any(norm(e.quote) in b for b in blocks))]
    supported.update(_contacts(c,ev,title,content,owned,source))
    # City-only value supported by an explicit address in an identified seller's
    # contact header, never by title or a delivery city alone.
    if owned and c.location and not supported.get('location') and supported.get('email'):
        header=norm(content)[:260]
        address=re.search(r'\bАдрес\s*:\s*([^@]{1,120})',header,re.I)
        if address and fmt._contains(address[1],c.location) and fmt._contains(request.region,c.location):
            city=re.search(r'(?<!\w)'+re.escape(norm(c.location))+r'(?!\w)',address[1],re.I)
            if city:
                supported['location']=[_proof(ev,'location',address[0][:address.start(1)-address.start()+city.end()],c.source_id)]
    record=structured._product_record(content,c.product) if owned else None
    for f in ('price','min_order'):
        supported[f]=structured._commercial(c,record,f) if record else []
    regions,delivery=_delivery(c,ev,request,title,content,owned)
    supported['delivery_regions'],supported['delivery_to_target']=regions,delivery
    geo=GeoStatus.DELIVERY_CONFIRMED if delivery else GeoStatus.NEEDS_CLARIFICATION
    if owned and c.delivery_to_target=='not_served' and any(previous._region_pattern(request.region).search(e.quote) and _DENIAL.search(e.quote) for e in ev['delivery_to_target']):
        return 'region_excluded'
    if not delivery and c.location_matches_region is True and supported.get('location') and previous._region_pattern(request.region).search(c.location):
        geo=GeoStatus.LOCAL_DELIVERY_UNKNOWN
    values={f:getattr(c,f) if supported.get(f) else None for f in ('phone','email','website','location','price','min_order','delivery_regions','delivery_terms')}
    return Supplier(name=c.name,product=c.product,product_match=c.product_match,is_b2b=True,**values,evidence=[e.model_copy() for items in supported.values() for e in items],sources={source.id:source.url},geo_status=geo,contact_available=bool(values['phone'] or values['email']))


def validate_suppliers_with_rejections(candidates: Sequence[SupplierCandidate], source: SourceDocument, request: SearchRequest, *, max_source_chars: int=DEFAULT_MAX_SOURCE_CHARS):
    title,content=structured._visible(source,max_source_chars)
    suppliers,rejections=[],Counter()
    for c in candidates:
        result=_validate(c,candidates,source,request,title,content)
        if isinstance(result,str):
            rejections[result]+=1
        else:
            suppliers.append(result)
    return suppliers,rejections


def validate_suppliers(candidates: Sequence[SupplierCandidate], source: SourceDocument, request: SearchRequest, *, max_source_chars: int=DEFAULT_MAX_SOURCE_CHARS):
    return validate_suppliers_with_rejections(candidates,source,request,max_source_chars=max_source_chars)[0]
