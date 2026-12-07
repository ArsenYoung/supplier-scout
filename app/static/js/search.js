"use strict";

const form = document.querySelector("#search-form");
const submitButton = form.querySelector('button[type="submit"]');
const loading = document.querySelector("#search-loading");
const message = document.querySelector("#search-message");
const retrieved = document.querySelector("#search-retrieved");
const results = document.querySelector("#search-results");

const unknown = "Не указано";
const geography = {
    delivery_confirmed: "Доставка подтверждена источником",
    local_delivery_unknown: "Местный поставщик, доставка не указана",
    needs_clarification: "Требует уточнения",
};
const errorMessages = {
    422: "Укажите товар и регион. В каждом поле должно быть от 1 до 200 символов.",
    429: "Уже выполняется другой поиск. Повторите запрос чуть позже.",
    503: "Поиск временно недоступен. Повторите запрос позже.",
    504: "Поиск не успел завершиться. Попробуйте ещё раз.",
};
const dateFormat = new Intl.DateTimeFormat("ru-RU", {
    dateStyle: "medium",
    timeStyle: "short",
});

function element(tag, className, value) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (value !== undefined) node.textContent = value;
    return node;
}

function httpLink(value) {
    if (typeof value !== "string") return null;

    let url;
    try {
        url = new URL(value);
    } catch {
        return null;
    }
    if (url.protocol !== "https:" && url.protocol !== "http:") return null;

    const link = element("a", "link-success text-break", url.href);
    link.href = url.href;
    return link;
}

function sourceList(sources) {
    const list = element("ul", "list-unstyled mb-0");
    for (const value of Object.values(sources)) {
        const link = httpLink(value);
        if (link) {
            const item = element("li");
            item.append(link);
            list.append(item);
        }
    }
    return list.childElementCount ? list : null;
}

function supplierCard(supplier) {
    const column = element("div", "col-12 col-lg-6");
    const card = element("article", "card h-100 shadow-sm");
    const body = element("div", "card-body");
    body.append(element("h2", "h5 card-title text-break", supplier.name));

    const fields = [
        ["Товар", supplier.product],
        ["Местоположение", supplier.location],
        ["Регионы доставки", supplier.delivery_regions],
        ["Доставка в регион запроса", geography[supplier.geo_status]],
        ["Телефон", supplier.phone],
        ["Email", supplier.email],
        ["Сайт", httpLink(supplier.website)],
        ["Цена", supplier.price],
        ["Минимальный заказ", supplier.min_order],
        ["Условия доставки", supplier.delivery_terms],
        ["Рекомендация", supplier.recommendation],
        ["Источники", sourceList(supplier.sources)],
    ];
    const details = element("dl", "row mb-0");
    for (const [label, value] of fields) {
        const definition = element("dd", "col-sm-7 text-break");
        definition.append(value || unknown);
        details.append(element("dt", "col-sm-5", label), definition);
    }

    body.append(details);
    card.append(body);
    column.append(card);
    return column;
}

function showMessage(text, tone) {
    message.className = "alert alert-" + tone;
    message.textContent = text;
    message.hidden = false;
}

function renderResult(result) {
    const timestamp = new Date(result.retrieved_at);
    const time = element("time", "", dateFormat.format(timestamp));
    time.dateTime = result.retrieved_at;
    retrieved.replaceChildren("Сведения получены: ", time);
    retrieved.hidden = false;

    for (const supplier of result.suppliers) {
        results.append(supplierCard(supplier));
    }

    if (result.status === "partial") {
        showMessage(result.suppliers.length
            ? "Поиск выполнен частично. Показаны доступные результаты."
            : "Поиск выполнен частично. В обработанных источниках подходящих поставщиков нет.",
        "warning");
    } else if (result.suppliers.length === 0) {
        showMessage("Подходящие поставщики не найдены", "secondary");
    }
}

form.addEventListener("submit", async event => {
    event.preventDefault();
    if (submitButton.disabled) return;

    const data = new FormData(form);
    const query = { product: data.get("product"), region: data.get("region") };

    submitButton.disabled = true;
    loading.hidden = false;
    message.hidden = true;
    retrieved.hidden = true;
    results.replaceChildren();

    try {
        const response = await fetch(form.action, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(query),
        });
        if (!response.ok) {
            showMessage(errorMessages[response.status] || "Не удалось выполнить поиск.", "danger");
            return;
        }
        renderResult(await response.json());
    } catch {
        showMessage("Не удалось выполнить поиск. Повторите запрос.", "danger");
    } finally {
        loading.hidden = true;
        submitButton.disabled = false;
    }
});
