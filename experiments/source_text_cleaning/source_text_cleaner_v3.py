#!/usr/bin/env python3
"""Offline experimental cleaner v3 for Tavily text. Python 3.10+, stdlib only."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

LINK = re.compile(r'\[([^\[\]\n]+)\]\(([^()\s]+)(?:[ \t]+"([^"\n]*)")?\)')
IMAGE = re.compile(r'!\[([^\[\]\n]*)\]\(([^()\s]*)(?:[ \t]+"([^"\n]*)")?\)')
IMAGE_GROUP = re.compile(r'\[(.+)\]\(([^()\s]+)\)')
DATA_IMAGE = re.compile(r'data:image/[\w.+-]+;base64,[A-Za-z0-9+/]+={0,2}', re.I)
PRICE = re.compile(r'\d[\d \u00a0\u202f]*(?:[.,]\d+)?\s*(?:₽|руб\.?|RUB|USD|EUR|\$|€)(?:\s*(?:/|за)\s*(?:шт\.?|кг|л|упак\.?))?', re.I)
PRODUCT_PATH = re.compile(r'^/(?:catalog|product|products|goods|shop|item|items)/.+', re.I)
SORT_LABEL = re.compile(r'(?:с начала алфавита|с конца алфавита|сначала (?:непопулярные|популярные|дешевые|дешёвые|дорогие|новые)|по (?:цене|популярности|названию))', re.I)

# Recognize both the visible UI label and its route; do not match arbitrary prose.
UI_ROUTES = {
    "cart": ({"корзина", "0", "cart", "basket"}, r"(?:basket|cart)", {"корзина пуста", "корзина", "cart", "basket"}),
    "favorites": ({"избранное", "избранные", "0", "favorites", "wishlist"}, r"(?:personal/)?(?:favorite|favorites|wishlist)", {"избранные товары", "избранные", "избранное", "favorites", "wishlist"}),
    "compare": ({"сравнение", "0", "compare"}, r"(?:catalog/)?compare(?:\.php)?", {"список сравниваемых элементов", "сравнение", "compare"}),
    "account": ({"войти", "кабинет", "личный кабинет", "авторизация", "регистрация", "login", "sign in", "register"}, r"(?:personal|account|login|registration|register|auth|signin)", {"войти", "кабинет", "личный кабинет", "авторизация", "регистрация", "login", "sign in", "register"}),
    "navigation": ({"главная", "каталог", "новости", "вакансии", "блог", "home", "news", "careers", "blog"}, r"(?:|catalog|(?:company/)?(?:news|vacancy|vacancies|careers)|blog)", {"главная", "каталог", "новости", "вакансии", "блог", "home", "news", "careers", "blog"}),
}
# More precise mapping for navigation (never strip a supplier's name on a root URL).
NAV_PATHS = {
    "главная": {""}, "home": {""}, "каталог": {"catalog"},
    "новости": {"news", "company/news"}, "news": {"news", "company/news"},
    "вакансии": {"vacancy", "vacancies", "careers", "company/vacancy", "company/vacancies"},
    "careers": {"careers", "vacancies"}, "блог": {"blog"}, "blog": {"blog"},
}
UI_TEXT = {"быстрый просмотр", "quick view"}
TEMPLATE = re.compile(r'#PROP\\?_VALUE#')
COMMENT = re.compile(r'<!--\s*(?:THE END)?\s*-->', re.I)
FORM_ERRORS = {"обязательное поле не заполнено", "поле e-mail заполнено с ошибкой", "поле телефона заполнено с ошибкой"}

def local_url(url, source_url):
    try:
        u = urlsplit(url)
        if u.scheme or u.netloc:
            if u.scheme not in ("http", "https") or not u.netloc or u.netloc.lower() != urlsplit(source_url).netloc.lower():
                return None
        elif not url.startswith("/") or url.startswith("//"):
            return None
        return u
    except ValueError:
        return None

def ui_link(m, source_url):
    label, url, title = m.groups()
    u = local_url(url, source_url)
    if u is None:
        return None
    label = label.strip().casefold()
    label = re.sub(r'^0\s+(?=\S)', '', label)
    title = (title or "").strip().casefold()
    path = u.path.strip("/").casefold()
    if SORT_LABEL.fullmatch(label) and re.search(r'(?:^|&)(?:sort|orderby|order_by)=', u.query, re.I) and not u.fragment and not title:
        return "sorting"
    if u.query or u.fragment:
        return None
    for reason, (labels, route, titles) in UI_ROUTES.items():
        if label not in labels or (title and title not in titles):
            continue
        if reason == "navigation":
            if path in NAV_PATHS.get(label, set()) and (not title or title == label):
                return reason
        elif re.fullmatch(route, path):
            if label != "0" or title:
                return reason
    return None

def ui_row(line, source_url):
    value = re.sub(r'^\s*[*+-]\s+', '', line.strip())
    matches = list(LINK.finditer(value))
    if not matches or LINK.sub("", value).strip():
        return None
    reasons = [ui_link(m, source_url) for m in matches]
    if all(reasons):
        return "+".join(dict.fromkeys(reasons))
    return None

def image_parts(m):
    alt, src, title = m.groups()
    # Keep the textual alt and distinct title; do not discard numeric labels.
    # Empty destination is intentional: this is text for an LLM, not a web page.
    if title and title != alt:
        return f'![{alt}]( "{title}")'
    return f'![{alt}]()'

def product_link(m, source_url):
    if not m or m.group(3):
        return False
    u = local_url(m.group(2), source_url)
    return u is not None and not u.query and not u.fragment and bool(PRODUCT_PATH.fullmatch(u.path))

def clean_text(text, source_url=""):
    # Line endings are normalized to LF; no text outside matched rules is rewritten.
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    changes = []
    category_pairs = []
    def change(i, new, rule):
        old = lines[i]
        if new != old:
            changes.append({"rule": rule, "line": i+1, "before": old, "after": new})
            lines[i] = new

    # First recognize UI, before altering links. Match entire lines only.
    quick = Counter(v.strip().casefold() for v in lines)
    has_sort = any(ui_row(v, source_url) == "sorting" for v in lines)
    has_price = any(PRICE.fullmatch(v.strip()) for v in lines)
    for i, line in enumerate(lines):
        v = line.strip()
        low = v.casefold()
        reason = ui_row(line, source_url)
        if reason:
            change(i, "", "ui:" + reason)
        elif has_price and quick[low] >= 2 and low in UI_TEXT:
            change(i, "", "quick_view")
        elif has_sort and SORT_LABEL.fullmatch(v):
            change(i, "", "sort_label")
        elif TEMPLATE.fullmatch(v):
            change(i, "", "template")
        elif COMMENT.fullmatch(v):
            change(i, "", "technical_comment")
        elif quick[low] >= 2 and low in FORM_ERRORS:
            change(i, "", "form_error")

    # Exact empty-cart widget, never remove isolated zeroes or arbitrary numbers.
    active = [i for i, line in enumerate(lines) if line.strip()]
    for a,b,c in zip(active, active[1:], active[2:]):
        if tuple(lines[i].strip().casefold() for i in (a,b,c)) == (
            "в вашей корзине", "нет товаров", "товаров: 0"
        ):
            for i in (a,b,c):
                change(i, "", "empty_cart")

    # Multi-line category card: image alt == visible name, then a count
    # closes the same Markdown link. Require all three structural signals.
    active = [i for i, line in enumerate(lines) if line.strip()]
    for a,b,c in zip(active, active[1:], active[2:]):
        head = lines[a].strip()
        img = IMAGE.fullmatch(head[1:]) if head.startswith("[!") else None
        tail = re.fullmatch(r'(\d+\s+(?:товар(?:а|ов)?|products?|items?))\]\(([^()\s]+)\)', lines[c].strip(), re.I)
        if not img or not tail:
            continue
        alt, src, title = img.groups()
        dest = local_url(tail.group(2), source_url)
        if (alt and alt == lines[b].strip() and (not title or title == alt)
                and (DATA_IMAGE.fullmatch(src) or src == "about:blank" or not src)
                and dest is not None and not dest.query and not dest.fragment
                and PRODUCT_PATH.fullmatch(dest.path)):
            change(a, "", "duplicate_category_image")
            change(c, tail.group(1), "category_url")
            category_pairs.append((b, c))

    # A row made entirely of local catalogue links: preserve every label,
    # order and spacing; never change links embedded in prose.
    for i, line in enumerate(lines):
        matches = list(LINK.finditer(line))
        if (len(matches) >= 2 and not LINK.sub("", line).strip()
                and all(product_link(m, source_url) for m in matches)):
            change(i, LINK.sub(lambda m: m.group(1), line), "catalogue_link_row")

    # Repeated image destination and product destination: keep image labels,
    # remove only the duplicate target and image technical markup.
    active = [i for i, line in enumerate(lines) if line.strip()]
    for a,b,c in zip(active, active[1:], active[2:]):
        group = IMAGE_GROUP.fullmatch(lines[a].strip())
        link = LINK.fullmatch(lines[c].strip())
        if not (group and PRICE.fullmatch(lines[b].strip()) and product_link(link, source_url)):
            continue
        body, target = group.groups()
        if target != link.group(2):
            continue
        imgs = list(IMAGE.finditer(body))
        if not imgs or IMAGE.sub("", body).strip():
            continue
        # Do not alter real image URLs here; only placeholders or empty destinations.
        if not all(DATA_IMAGE.fullmatch(m.group(2)) or m.group(2) == "about:blank" or not m.group(2) for m in imgs):
            continue
        change(a, IMAGE.sub(image_parts, body), "duplicate_product_image_url")

    # Product link with a price on the preceding nonblank line.
    previous = ""
    for i, line in enumerate(lines):
        v = line.strip()
        m = LINK.fullmatch(v)
        if product_link(m, source_url) and PRICE.fullmatch(previous):
            change(i, line.replace(v, m.group(1), 1), "product_url")
        if v:
            previous = v

    # Strip embedded image data only from Markdown image markup.
    # Preserve all linked logos to '/' and images with other actual URLs.
    for i, line in enumerate(lines):
        if re.search(r'\]\(/\s*\)', line):  # possible root-linked ownership marker
            continue
        def strip_data(m):
            if DATA_IMAGE.fullmatch(m.group(2)) or m.group(2) == "about:blank":
                return image_parts(m)
            return m.group(0)
        change(i, IMAGE.sub(strip_data, line), "image_data")


    # V2: pagination only if every link points to the same local route,
    # with an explicit page-number parameter matching its visible number.
    for i, line in enumerate(lines):
        value = line.strip()
        matches = list(LINK.finditer(value))
        rest = LINK.sub("", value).strip()
        if len(matches) < 2 or (rest and not re.fullmatch(r"\d+", rest)):
            continue
        pages = []
        for m in matches:
            u = local_url(m.group(2), source_url)
            q = (re.fullmatch(r"(pagen_\d+|page|paged|p)=(\d+)", u.query, re.I)
                 if u is not None and not u.fragment else None)
            if not q or m.group(3) or m.group(1).strip() != q.group(2):
                break
            pages.append((u.path, q.group(1).casefold(), int(q.group(2))))
        if (len(pages) == len(matches)
                and len({(p, k) for p, k, _ in pages}) == 1
                and len({n for _, _, n in pages}) == len(pages)):
            change(i, "", "pagination")

    # V2: compact only a verified product record. Require a price, a
    # substantive name, explicit item code and quantity fields.
    # Keep all numbers, and preserve blank lines between records.
    active = [i for i, line in enumerate(lines) if line.strip()]
    field = re.compile(
        r"(?:в наличии|нет в наличии|под заказ|in stock|out of stock|"
        r"(?:код|артикул|sku|минимальная партия|минимальный заказ|"
        r"количество в (?:коробке|упаковке)|moq)\s*:\s*\S.*|0)",
        re.I,
    )
    code = re.compile(r"(?:код|артикул|sku)\s*:\s*\S", re.I)
    qty = re.compile(
        r"(?:минимальная партия|минимальный заказ|количество в (?:коробке|упаковке)|moq)\s*:\s*\S",
        re.I,
    )
    for j in range(len(active) - 3):
        a, b = active[j:j+2]
        name = lines[b].strip()
        if (not PRICE.fullmatch(lines[a].strip())
                or len(name) < 8 or not re.search(r"[^\W\d_]", name)
                or name.startswith(("#", "!", "[", "*", "<"))
                or field.fullmatch(name)):
            continue
        k = j + 2
        while k < len(active) and field.fullmatch(lines[active[k]].strip()):
            k += 1
        fields = [lines[t].strip() for t in active[j+2:k]]
        if not (any(code.match(v) for v in fields) and any(qty.match(v) for v in fields)):
            continue
        # An image-only row immediately preceding a verified product.
        if j:
            t = active[j-1]
            row = lines[t].strip()
            imgs = list(IMAGE.finditer(row))
            if (imgs and not IMAGE.sub("", row).strip()
                    and all(not m.group(2) for m in imgs)):
                labels = []
                seen = set()
                norm = lambda v: " ".join(v.split()).casefold()
                for m in imgs:
                    for label in (m.group(1), m.group(3)):
                        if not label:
                            continue
                        key = norm(label)
                        if key == norm(name) or key in seen:
                            continue
                        # Opaque 32-digit hex image IDs, only within
                        # a verified product with a separate explicit code.
                        if (re.fullmatch(r"[0-9a-f]{32}", label, re.I)
                                and re.search(r"\d", label)
                                and re.search(r"[a-f]", label, re.I)):
                            continue
                        seen.add(key)
                        labels.append(label)
                change(t, "Фото: " + " | ".join(labels) if labels else "",
                       "product_image_labels")
                if lines[t]:
                    for pos in range(t + 1, a):
                        if lines[pos] is not None and not lines[pos].strip():
                            change(pos, None, "v3_photo_inner_blank")
        # Delete only blank lines INSIDE this record. Mark them separately
        # so the final join can omit them without changing other lines.
        for t in range(a + 1, active[k-1]):
            if not lines[t].strip():
                change(t, None, "product_inner_blank")

    # V2: simplify unambiguous descriptive catalogue links in prose.
    # Do not touch images, contact links, external links, or nested links.
    for i, line in enumerate(lines):
        if line is None or "![" in line:
            continue
        def strip_catalogue(m):
            label = m.group(1)
            if (product_link(m, source_url)
                    and re.search(r"[^\W\d_]", label)
                    and len(label.strip("* ")) >= 8
                    and len(label.split()) >= 2
                    and label.casefold().strip("* ") not in
                        {"подробнее", "читать далее", "смотреть все", "перейти сюда"}):
                return label
            return m.group(0)
        change(i, LINK.sub(strip_catalogue, line), "descriptive_catalogue_link")

    # V3: compact only the category name/count pairs verified above.
    # Keep the blank line between different category cards.
    for a, b in category_pairs:
        for i in range(a + 1, b):
            if lines[i] is not None and not lines[i].strip():
                change(i, None, "v3_category_inner_blank")

    # V3: shorten a recognized local navigation link, retaining the exact
    # visible label and list marker. Never strip contact/ownership links,
    # root destinations, external links, or distinct titles.
    nav = {
        "акции": {"sales", "offers", "promotions"},
        "компания": {"company", "about"},
        "о компании": {"company", "about", "about-us"},
        "сотрудники": {"company/staff", "staff", "team"},
        "отзывы": {"company/reviews", "reviews"},
        "франшиза": {"company/franchise", "franchise"},
        "статьи": {"blog", "articles"},
        "услуги": {"services"},
        "образы": {"lookbooks"},
        "about us": {"about", "about-us", "company"},
        "services": {"services"},
        "reviews": {"reviews", "company/reviews"},
    }
    menu_line = re.compile(r"([ \t]*[*+-][ \t]+)(.+)")
    for i, line in enumerate(lines):
        if line is None:
            continue
        entry = menu_line.fullmatch(line)
        if not entry:
            continue
        m = LINK.fullmatch(entry.group(2))
        if not m:
            continue
        label, url, title = m.groups()
        u = local_url(url, source_url)
        if (u is not None and not u.query and not u.fragment
                and u.path.strip("/").casefold() in nav.get(label.casefold(), set())
                and (title is None or title == label)):
            change(i, entry.group(1) + label, "v3_menu_link")

    # V3: a redundant bold wrapper around a list heading. Only a
    # complete, balanced four-asterisk wrapper around ordinary text.
    bold = re.compile(r"([ \t]*[*+-][ \t]+)\*{4}([^*\[\]\n]+)\*{4}")
    for i, line in enumerate(lines):
        if line is None:
            continue
        m = bold.fullmatch(line)
        if m and m.group(2).strip():
            change(i, m.group(1) + "**" + m.group(2) + "**", "v3_redundant_bold")

    # V3: a linked placeholder image with a nonempty descriptive label
    # becomes a normal link. Keep its target, and never touch a root link
    # (possible supplier ownership marker) or an external destination.
    for i, line in enumerate(lines):
        if line is None:
            continue
        group = IMAGE_GROUP.fullmatch(line.strip())
        if not group:
            continue
        body, target = group.groups()
        m = IMAGE.fullmatch(body)
        u = local_url(target, source_url)
        if (m and not m.group(2) and m.group(1).strip()
                and (not m.group(3) or m.group(3) == m.group(1))
                and u is not None and u.path.strip("/")
                and not u.query and not u.fragment):
            # Restrict to promotions, not images that could identify a seller.
            if re.fullmatch(r"/(?:sales|promotions|offers)/[^/]+/?", u.path, re.I):
                change(i, line.replace(line.strip(), f"[{m.group(1)}]({target})", 1),
                       "v3_promotion_image")

    # Collapse runs of blank lines to one blank line; keep paragraph boundaries.
    # Line-by-line audit retains original line positions for all changes.
    result = []
    blank = False
    for i, line in enumerate(lines):
        if line is None:
            continue
        if not line.strip():
            if blank:
                changes.append({"rule": "extra_blank_line", "line": i+1, "before": line, "after": None})
                continue
            blank = True
        else:
            blank = False
        result.append(line)
    return "\n".join(result), changes

def get_docs(path, title):
    if path.suffix.lower() == ".txt":
        return [{"title": title, "url": "", "source_id": None, "text": path.read_bytes().decode("utf-8"), "field": "txt"}]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict) and isinstance(data.get("audit"), dict) and "selected_documents" in data["audit"]:
        rows = data["audit"]["selected_documents"]
    elif isinstance(data, dict) and "results" in data:
        rows = data["results"]
    elif isinstance(data, dict) and "selected_documents" in data:
        rows = data["selected_documents"]
    elif isinstance(data, dict) and ("raw_content" in data or "content" in data):
        rows = [data]
    else:
        raise ValueError("Unsupported JSON schema: expected results or selected_documents")
    if not isinstance(rows, list) or not rows:
        raise ValueError("No source documents")
    docs = []
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Document {i}: expected object")
        field = next((k for k in ("raw_content", "content") if isinstance(row.get(k), str) and row[k].strip()), None)
        if field is None:
            raise ValueError(f"Document {i}: no nonempty raw_content/content")
        title, url = row.get("title") or "", row.get("url") or ""
        if not isinstance(title, str) or not isinstance(url, str):
            raise ValueError(f"Document {i}: title/url must be strings")
        docs.append({"title": title, "url": url, "source_id": row.get("source_id") or row.get("id"), "text": row[field], "field": field})
    return docs

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="New output directory (must not exist)")
    parser.add_argument("--title", default="", help="Title for TXT, used for character limit")
    parser.add_argument("--limit", type=int, default=12000)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    docs = get_docs(args.input, args.title)
    report, outputs = [], []
    for i, doc in enumerate(docs, 1):
        original = doc["text"]
        cleaned, changes = clean_text(original, doc["url"])
        if clean_text(cleaned, doc["url"])[0] != cleaned:
            raise RuntimeError(f"Document {i}: cleaner is not idempotent")
        if len(cleaned) > len(original):
            raise RuntimeError(f"Document {i}: unexpected growth")
        limit = max(0, args.limit - len(doc["title"]))
        # Diagnostic only, not written as additional truncated text files.
        item = {k: v for k,v in doc.items() if k != "text"}
        item.update({"document": i, "original_chars": len(original), "cleaned_chars": len(cleaned),
                     "saved_chars": len(original)-len(cleaned),
                     "reduction_pct": round(100*(1-len(cleaned)/len(original)),2) if original else 0,
                     "content_limit": limit, "fits_limit": len(cleaned)<=limit,
                     "above_limit": max(0,len(cleaned)-limit),
                     "sha256_original": hashlib.sha256(original.encode()).hexdigest(),
                     "line_endings_normalized": "\r" in original,
                     "rules": dict(Counter(c["rule"] for c in changes)), "changes": changes})
        report.append(item)
        outputs.append((original, cleaned))
    args.output.mkdir(parents=True, exist_ok=False)
    for i, ((original, cleaned), item) in enumerate(zip(outputs, report), 1):
        folder = args.output / f"doc_{i:02d}"
        folder.mkdir()
        (folder / "original.txt").write_bytes(original.encode())
        (folder / "cleaned.txt").write_bytes(cleaned.encode())
        print(f"{i:02d} | {item['original_chars']} -> {item['cleaned_chars']} | "
              f"-{item['reduction_pct']:.2f}% | above limit: {item['above_limit']} | {item['url']}")
        print("   ", item["rules"])
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "cleaned_documents.json").write_text(json.dumps([
        {"source_id": doc["source_id"], "url": doc["url"], "title": doc["title"], "content": cleaned}
        for doc, (_, cleaned) in zip(docs, outputs)
    ], ensure_ascii=False, indent=2), encoding="utf-8")
    print("Output:", args.output)
    print("Idempotence: PASS for all documents")

if __name__ == "__main__":
    main()
