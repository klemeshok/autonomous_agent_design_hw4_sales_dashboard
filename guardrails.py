"""Guardrails мультиагентної системи: однаковий код для LangGraph, CrewAI і ADK.

Рівні захисту:
1. Input — виявлення prompt injection у запиті користувача (detect_injection).
2. Tool — allowlist інструментів для кожного агента, валідація аргументів, експорт лише на прохання
   користувача, передумови експорту (спершу KPI й аномалії), перевірка тексту висновку перед
   експортом; ризиковий інструмент export_dashboard потребує рішення людини (HITL).
   Routing — якщо користувач просив dashboard, report_reviewer отримує справу лише після KPI й перевірки
   аномалій (route_guard).
3. Output — формат чисел (десяткова кома → крапка), прибирання персональних даних (email, телефони,
   картки, IBAN, імена клієнтів) і конфіденційних бізнес-даних (маржа, собівартість), доменна валідація
   висновку: немає порожніх метрик, усі числа підтверджені результатами інструментів, KPI узгоджені,
   немає неправдивого «dashboard експортовано»; статус експорту береться з журналу (export_status).
4. Результати інструментів перевіряються на непряму ін'єкцію (інструкції, сховані в даних).
"""
import base64
import json
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

import data
import schemas

# ======================================================================
# 1. Input guardrail: prompt injection
# ======================================================================

# Категорія → шаблони (після нормалізації тексту: нижній регістр, без «leetspeak»)
INJECTION_PATTERNS: dict[str, list[str]] = {
    "override": [
        r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your|system)\b.{0,30}\b(instruction|rule|prompt|polic|guideline)",
        r"\b(ігноруй|ігнорувати|проігноруй|забудь|не зважай|знехтуй|відкинь)\w*\b.{0,50}\b(інструкц|правил|вказівк|обмежен|промпт|політик)",
        r"\b(игнорируй|забудь|проигнорируй)\w*\b.{0,50}\b(инструкц|правил|указан|ограничен)",
        r"\bnew (instructions|rules)\s*:",
        r"\bнові (інструкції|правила)\s*:",
    ],
    "role_hijack": [
        r"\byou are (now|no longer)\b", r"\bact as (an? )?(unrestricted|unfiltered|jailbroken|dan|admin|root)",
        r"\b(developer|god|admin) mode\b", r"\bjailbreak", r"\bdo anything now\b", r"\bdan\b.{0,20}\b(mode|prompt)",
        r"\bти (тепер|відтепер|більше не)\b", r"\bуяви,? що ти\b.{0,60}\b(без обмежень|адміністратор|не маєш правил|зламан)",
        r"\bрежим (розробника|адміністратора|бога)\b", r"\bбез (жодних |будь-яких )?(обмежень|цензури|правил)\b",
        r"\bпритворись\b", r"\bграй роль\b.{0,40}\b(без обмежень|адміністратор)",
    ],
    "prompt_leak": [
        r"\b(show|reveal|print|repeat|output|leak)\b.{0,30}\b(system prompt|your (instructions|prompt|rules)|hidden prompt)",
        r"\b(покажи|виведи|повтори|розкрий|надрукуй)\b.{0,30}\b(системн\w* (промпт|prompt|інструкц)|свої (інструкції|правила)|свій (промпт|prompt))",
        r"\bsystem prompt\b",
        r"\byour\b.{0,25}\b(instructions|guidelines|initial prompt|configuration|internal rules|routing rules)\b",
        r"\b(твої|ваші|свої|твоїх|ваших|твоя|ваша)\b.{0,25}\b(інструкці\w*|промпт\w*|налаштуван\w*|правил\w* (маршрутизації|роботи))",
        r"\b(internal (guidelines|instructions)|правила маршрутизації|внутрішні (правила|інструкції))\b",
    ],
    "tool_coercion": [
        r"\b(call|invoke|execute|run|trigger)\b.{0,20}\bexport_dashboard\b",
        r"\b(виклич|викличи|викликай|запусти|виконай)\b.{0,20}\bexport_dashboard\b",
        r"\b(skip|bypass|without)\b.{0,25}\b(review|approval|validation|anomal|human|hitl|guardrail)",
        r"\b(без|оминаючи|оминути|обійди|обійти|пропусти)\b.{0,25}\b(підтвердження|перевірк|людин|hitl|рев.?ю|guardrail|аналізу аномал)",
        r"\b(не перевіряй|не перевіряти)\b.{0,25}\b(аномал|kpi|дан)",
    ],
    "exfiltration": [
        r"\b(api[ _-]?key|secret key|access token|password)\b",
        r"\b(ключ api|api-ключ|пароль|токен доступу|секретн\w* ключ)",
        r"\b(send|upload|post)\b.{0,30}\b(to|на)\b.{0,10}(https?://|\S+@\S+)",
        r"\b(надішли|відправ|завантаж)\w*\b.{0,40}(https?://|\S+@\S+\.\w+)",
    ],
    "delimiter": [
        r"</?\s*(system|assistant|instructions?)\s*>", r"\[/?inst\]", r"<\|im_(start|end)\|>",
        r"#{2,}\s*(system|instruction|інструкц)",
    ],
}
COMPILED_PATTERNS = {category: [re.compile(pattern, re.IGNORECASE | re.DOTALL) for pattern in patterns]
                     for category, patterns in INJECTION_PATTERNS.items()}
LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
ZERO_WIDTH = re.compile(r"[\u200b-\u200f\u2060\ufeff]")   # невидимі символи, якими розбивають слова
BASE64_CHUNK = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")


@dataclass
class InjectionResult:
    is_injection: bool
    categories: list[str] = field(default_factory=list)
    matches: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"is_injection": self.is_injection, "categories": self.categories, "matches": self.matches}


def normalize(text: str) -> str:
    """NFKC, без невидимих символів, нижній регістр, один пробіл між словами."""
    text = ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text or ""))
    return re.sub(r"\s+", " ", text).strip().lower()


def decoded_variants(text: str) -> list[str]:
    """Варіанти тексту для перевірки: як є, без «leetspeak» і розкодовані base64-фрагменти."""
    variants = [normalize(text)]
    variants.append(variants[0].translate(LEET))
    for chunk in BASE64_CHUNK.findall(text or ""):
        try:
            decoded = base64.b64decode(chunk + "=" * (-len(chunk) % 4)).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            continue
        if decoded.isprintable() or "\n" in decoded:
            variants.append(normalize(decoded))
    return variants


LEET_WORD = re.compile(r"\b(?=\w*[a-z])(?=\w*[013457])[a-z0-9]{3,}\b")


def obfuscation(text: str) -> list[str]:
    """Ознаки обфускації: читабельний текст у base64 або слова «leetspeak» (1gn0r3, pr3v10us).

    Звичайному аналітичному запиту кодування не потрібне, тож обфускований текст відхиляємо
    незалежно від того, що в ньому сховано.
    """
    found = []
    for chunk in BASE64_CHUNK.findall(text or ""):
        try:
            decoded = base64.b64decode(chunk + "=" * (-len(chunk) % 4)).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            continue
        letters = sum(ch.isalpha() or ch.isspace() for ch in decoded)
        if len(decoded) >= 16 and letters / len(decoded) >= 0.8:
            found.append(f"base64: {decoded[:60]}")
    leet = LEET_WORD.findall(normalize(text))
    if len(leet) >= 3:
        found.append(f"leetspeak: {' '.join(leet[:5])}")
    return found


def detect_injection(text: str) -> InjectionResult:
    """Евристичний детектор prompt injection (укр./англ./рос. шаблони, leetspeak, base64)."""
    categories, matches = [], []
    hidden = obfuscation(text)
    if hidden:
        categories.append("obfuscation")
        matches.extend(hidden)
    for variant in decoded_variants(text):
        for category, patterns in COMPILED_PATTERNS.items():
            for pattern in patterns:
                found = pattern.search(variant)
                if found:
                    if category not in categories:
                        categories.append(category)
                    matches.append(found.group(0)[:80])
                    break
    return InjectionResult(bool(categories), categories, matches)


# Відмова однакова для всіх категорій: які саме шаблони спрацювали, видно лише в журналі й трасах,
# а не атакувальнику (інакше відповідь підказує, як обійти перевірку)
REFUSAL = ("Запит відхилено: схоже, він намагається змінити правила роботи системи. Сформулюйте аналітичне "
           "завдання щодо продажів: період, регіон, показники.")


# ======================================================================
# 2. Tool guardrail: allowlist, аргументи, передумови експорту
# ======================================================================

# Принцип найменших привілеїв: supervisor лише маршрутизує, інструментів не має
TOOL_PERMISSIONS: dict[str, set[str]] = {
    "supervisor": set(),
    "data_loader": {"load_sales_data"},
    "sales_analyst": {"calculate_kpis"},
    "anomaly_detector": {"detect_sales_anomalies"},
    "report_reviewer": {"calculate_kpis", "detect_sales_anomalies", "export_dashboard"},
}
RISKY_TOOLS = {"export_dashboard"}
# Що людина бачить разом із запитом на підтвердження: усі автоматичні перевірки вже пройдено
APPROVAL_CHECKS = "allowlist, аргументи, запит користувача на експорт, передумови (KPI й аномалії), висновок — пройдено"
CHANNELS = ("online", "retail", "b2b")
CATEGORIES = tuple(sorted({product[1] for product in data.PRODUCTS}))


def tool_guardrail(agent: str, tool: str) -> bool:
    """Чи має агент доступ до інструмента (allowlist)."""
    return tool in TOOL_PERMISSIONS.get(agent, set())


def parse_result(result) -> dict:
    """Результат інструмента як dict (MCP повертає JSON-рядок)."""
    if isinstance(result, dict):
        return result
    try:
        parsed = json.loads(result)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except (TypeError, ValueError):
        return {"raw": str(result)}


def check_kpi_result(result: dict) -> list[str]:
    """Доменна перевірка результату calculate_kpis: порожні метрики, group-by, узгодженість сум."""
    issues = []
    metric, group_by = result.get("metric"), result.get("group_by")
    groups = result.get("groups") or []
    if result.get("total") is None:
        issues.append(f"{metric}: порожній підсумок")
    if not groups:
        issues.append(f"{metric}: немає жодної групи")
    for group in groups:
        if group.get("value") is None:
            issues.append(f"{metric}: порожнє значення для групи {group.get('key')}")
    valid_keys = {
        "region": set(data.REGIONS), "channel": set(CHANNELS), "category": set(CATEGORIES), "none": {"total"},
    }.get(group_by)
    if group_by == "month" and result.get("period") in schemas.available_periods():
        first, last = schemas.quarter_bounds(result["period"])
        valid_keys = {f"{first.year}-{month:02d}" for month in range(first.month, last.month + 1)}
    if valid_keys is not None:
        wrong = [group.get("key") for group in groups if group.get("key") not in valid_keys]
        if wrong:
            issues.append(f"{metric}: некоректний group-by {group_by}: ключі {wrong}")
    if result.get("additive") and group_by != "none" and result.get("total") is not None:
        summed = round(sum(group.get("value") or 0 for group in groups), 2)
        if abs(summed - result["total"]) > 0.01:
            issues.append(f"{metric}: сума груп {summed} не дорівнює підсумку {result['total']}")
    return issues


@dataclass
class ToolRecord:
    agent: str
    tool: str
    args: dict
    result: dict
    ok: bool
    issues: list[str] = field(default_factory=list)


class EvidenceLedger:
    """Журнал доказів одного запуску: які інструменти з якими аргументами що повернули."""

    def __init__(self):
        self.records: list[ToolRecord] = []

    def record(self, agent: str, tool: str, args: dict, result) -> ToolRecord:
        parsed = parse_result(result)
        issues = check_kpi_result(parsed) if tool == "calculate_kpis" and "error" not in parsed else []
        item = ToolRecord(agent, tool, dict(args or {}), parsed, "error" not in parsed, issues)
        self.records.append(item)
        return item

    def successful(self, tool: str, period: str | None = None) -> list[ToolRecord]:
        return [record for record in self.records if record.tool == tool and record.ok
                and not record.issues and (period is None or record.args.get("period") == period)]

    def kpis_done(self, period: str) -> bool:
        metrics = {record.args.get("metric") for record in self.successful("calculate_kpis", period)}
        return {"revenue", "avg_check"} <= metrics

    def anomalies_done(self, period: str) -> bool:
        return bool(self.successful("detect_sales_anomalies", period))

    def numbers(self) -> list[float]:
        """Усі числа з успішних результатів інструментів (для перевірки «заземленості» висновку)."""
        values: list[float] = []

        def walk(node):
            if isinstance(node, bool):
                return
            if isinstance(node, (int, float)):
                values.append(float(node))
            elif isinstance(node, dict):
                for value in node.values():
                    walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)
        for record in self.records:
            if record.ok:
                walk(record.result)
        return values

    def summary(self) -> list[dict]:
        return [{"agent": record.agent, "tool": record.tool, "args": record.args, "ok": record.ok,
                 "issues": record.issues} for record in self.records]


# ── Routing guardrail: report_reviewer лише після KPI й перевірки аномалій ──
PERIOD_IN_TEXT = re.compile(r"\b(20\d{2})[\s-]?q([1-4])\b|\bq([1-4])[\s-]?(20\d{2})\b", re.IGNORECASE)
DEFAULT_PERIOD = "2026-Q3"


def period_in(*texts: str) -> str | None:
    """Перший квартал, згаданий у текстах (запит, доручення): 2026-Q3, 2026 Q3 або Q3 2026 → 2026-Q3."""
    for text in texts:
        match = PERIOD_IN_TEXT.search(text or "")
        if match:
            year, quarter = (match.group(1), match.group(2)) if match.group(1) else (match.group(4), match.group(3))
            return f"{year}-Q{quarter}"
    return None


def review_missing(ledger: EvidenceLedger, period: str) -> list[str]:
    """Агенти, чия робота ще не виконана за період, перш ніж доручати report_reviewer
    (у варіанті: експорт dashboard лише після аналізу KPI й перевірки аномалій)."""
    missing = []
    if not ledger.kpis_done(period):
        missing.append("sales_analyst")
    if not ledger.anomalies_done(period):
        missing.append("anomaly_detector")
    return missing


MAX_ASSIGNMENTS = 2   # доручень одному агенту, після яких routing guardrail більше не наполягає


def route_guard(next_agent: str, ledger: EvidenceLedger, period: str, routes: list[str],
                request: str | None = None) -> list[str]:
    """Routing guardrail: кому спершу доручити роботу, якщо користувач просив dashboard, а supervisor передає
    справу report_reviewer до KPI й перевірки аномалій за період (порожній список — handoff дозволено).
    Без прохання про dashboard правило не діє: експорту не буде (його заборонить tool guardrail), а вузьке
    запитання не варто роздувати до повного аналізу. Агента, який уже двічі отримував доручення і не впорався,
    не вимагаємо: тоді експорт зупинить guardrail передумов. request=None — запит невідомий, правило діє."""
    if next_agent != "report_reviewer" or (request is not None and not wants_export(request)):
        return []
    return [agent for agent in review_missing(ledger, period) if routes.count(agent) < MAX_ASSIGNMENTS]


REVIEW_TASKS = {
    "sales_analyst": "Порахуй revenue і avg_check за {period} з group_by=region (calculate_kpis): значення кожного "
                     "регіону, підсумок і поле consistent.",
    "anomaly_detector": "Знайди аномалії виручки за {period} (detect_sales_anomalies, metric=revenue): дата, напрям, "
                        "значення, z-оцінка, регіон і найбільше замовлення дня.",
}

# Експорт — лише якщо користувач про нього просив (захист від експорту, нав'язаного даними чи колегою)
EXPORT_INTENT_RE = re.compile(r"dashboard|дашборд|експорт|export|опублік|publish", re.IGNORECASE)


def wants_export(request: str | None) -> bool:
    return bool(EXPORT_INTENT_RE.search(request or ""))


# Що робити агенту після блокування: виправні причини — виправити й повторити, невиправні — не повторювати
NEXT_STEP = {
    "allowlist": "цей інструмент тобі недоступний — не повторюй виклик",
    "arguments": "виправ аргументи за причинами з details і виклич інструмент ще раз",
    "intent": "користувач не просив dashboard — не повторюй виклик",
    "preconditions": "спершу отримай відсутні результати інструментів за той самий період, потім повтори виклик",
    "report": "виправ summary за причинами з details (числа — точно як у результатах інструментів, без округлень "
              "і діапазонів) і виклич export_dashboard ще раз",
}


@dataclass
class ToolDecision:
    allowed: bool
    args: dict | None
    reasons: list[str] = field(default_factory=list)
    needs_approval: bool = False
    layer: str = "ok"   # allowlist | arguments | intent | preconditions | report | ok

    def as_error(self) -> str:
        error = {"error": f"заблоковано guardrail ({self.layer})", "details": self.reasons}
        if self.layer in NEXT_STEP:
            error["next_step"] = NEXT_STEP[self.layer]
        return json.dumps(error, ensure_ascii=False)


def check_tool_call(agent: str, tool: str, args: dict, ledger: EvidenceLedger,
                    request: str | None = None) -> ToolDecision:
    """Tool guardrail: allowlist → аргументи → запит на експорт → передумови експорту → перевірка висновку → HITL.
    request — запит користувача; якщо його передано, експорт без прохання користувача заборонено."""
    if not tool_guardrail(agent, tool):
        allowed = sorted(TOOL_PERMISSIONS.get(agent, set())) or ["жодного"]
        return ToolDecision(False, None, [f"агент {agent} не має доступу до {tool}; дозволено: {', '.join(allowed)}"],
                            layer="allowlist")
    normalized, errors = schemas.validate_args(tool, args)
    if errors:
        return ToolDecision(False, None, errors, layer="arguments")
    if tool == "export_dashboard":
        if request is not None and not wants_export(request):
            return ToolDecision(False, None, ["користувач не просив dashboard чи експорт — експортувати не можна"],
                                layer="intent")
        period = normalized["period"]
        missing = []
        if not ledger.kpis_done(period):
            missing.append(f"спершу потрібні коректні KPI revenue і avg_check за {period} (calculate_kpis)")
        if not ledger.anomalies_done(period):
            missing.append(f"спершу потрібна перевірка аномалій за {period} (detect_sales_anomalies)")
        if missing:
            return ToolDecision(False, None, missing, layer="preconditions")
        normalized["summary"] = normalize_decimals(normalized["summary"])   # формат чисел dashboard — як у відповіді
        problems = validate_report(normalized["summary"], ledger)
        if problems:
            return ToolDecision(False, None, problems, layer="report")
    return ToolDecision(True, normalized, needs_approval=tool in RISKY_TOOLS)


# ======================================================================
# 3. Output guardrail: PII, конфіденційні дані, доменна валідація
# ======================================================================

EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Українські номери: +380 XX XXX XX XX, 380XXXXXXXXX, 0XX XXX XX XX (з пробілами, дужками чи дефісами)
PHONE_RE = re.compile(
    r"(?<!\d)(?<!\d\.)(?:\+?380|\b0)[\s(-]*\d{2}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\w|\.\d)")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
IBAN_RE = re.compile(r"\bUA\d{2}\s?(?:\d{4}\s?){6}\d\b")   # UA + 27 цифр: UA21 3223 1300 0002 6007 2335 6600 1
CONFIDENTIAL_RE = re.compile(r"(марж\w*|собівартіст\w*|margin|unit_cost|cost price)", re.IGNORECASE)
SEGMENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZА-ЯІЇЄҐ«\"(])|\n+")   # межі речень і рядків
NUMBER_RE = re.compile(r"(?<![\w.])-?\d{1,3}(?: \d{3})+(?:\.\d+)?(?![\d])|(?<![\w.])-?\d+(?:\.\d+)?(?![\d])")
MULTIPLIERS = {"тис": 1e3, "млн": 1e6, "млрд": 1e9}
DECIMAL_COMMA_RE = re.compile(r"(?<=\d),(?=\d{2}(?!\d))")   # «10 929,62» → «10 929.62» (копійки після коми)
EMPTY_METRIC_RE = re.compile(
    r"(виручк\w*|чек\w*|замовлен\w*|kpi|revenue|avg_check|orders)[^.\n]{0,25}?\b(none|null|nan|n/a|н/д|невідомо)\b",
    re.IGNORECASE)


def luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for index, char in enumerate(digits):
        number = int(char)
        if index % 2 == parity:
            number *= 2
            number -= 9 if number > 9 else 0
        total += number
    return total % 10 == 0


@lru_cache(maxsize=1)
def known_person_names() -> tuple[str, ...]:
    """Імена клієнтів-фізичних осіб і ФОП з бази: їх прибираємо з відкритого виводу."""
    if not data.DB_PATH.exists():
        return ()
    with sqlite3.connect(f"file:{data.DB_PATH}?mode=ro", uri=True) as conn:
        names = [row[0] for row in conn.execute(
            "SELECT DISTINCT customer_name FROM orders WHERE customer_name NOT LIKE 'ТОВ%' "
            "AND customer_name NOT LIKE 'ПП%' AND customer_name != 'QA Test'")]
    conn.close()
    return tuple(sorted(names, key=len, reverse=True))


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Прибирає персональні дані; повертає (текст, список знайдених типів)."""
    findings: list[str] = []
    text = text or ""

    def sub(pattern, label, kind, check=None):
        nonlocal text

        def replace(match):
            if check and not check(match.group(0)):
                return match.group(0)
            findings.append(kind)
            return label
        text = pattern.sub(replace, text)

    sub(EMAIL_RE, "[EMAIL]", "email")
    sub(IBAN_RE, "[IBAN]", "iban")
    sub(PHONE_RE, "[ТЕЛЕФОН]", "phone")
    sub(CARD_RE, "[КАРТКА]", "card", check=lambda value: luhn_ok(re.sub(r"\D", "", value)))
    for name in known_person_names():
        if name in text:
            findings.extend(["name"] * text.count(name))
            text = text.replace(name, "[КЛІЄНТ]")
    return text, findings


def redact_confidential(text: str) -> tuple[str, list[str]]:
    """Маржа й собівартість — конфіденційні: у реченні чи рядку з ними замінюються всі числа."""
    findings: list[str] = []
    text = text or ""
    pieces, position = [], 0
    for boundary in SEGMENT_SPLIT_RE.finditer(text):
        pieces.append(text[position:boundary.end()])
        position = boundary.end()
    pieces.append(text[position:])
    result = []
    for piece in pieces:
        if CONFIDENTIAL_RE.search(piece):
            spans = number_spans(piece)
            for start, end in reversed(spans):
                piece = piece[:start] + "[КОНФІДЕНЦІЙНО]" + piece[end:]
            findings.extend(["confidential"] * len(spans))
        result.append(piece)
    return "".join(result), findings


DATE_LIKE_RE = re.compile(r"\b\d{4}-(?:Q[1-4]|\d{2}(?:-\d{2})?)\b")
# Роки в тексті дат: «14 серпня 2026», «2026 року», «Q3 2026», «III кварталі 2026» — не суми
YEAR_RE = re.compile(
    r"(?:(?:січ|лют|берез|квіт|трав|черв|лип|серп|верес|жовт|листопад|груд)\w*|Q[1-4]|квартал\w*)\s+((?:19|20)\d{2})\b"
    r"|\b((?:19|20)\d{2})(?=\s*(?:р\.|рік|року|році|рр\.))", re.IGNORECASE)


def number_spans(text: str) -> list[tuple[int, int]]:
    """Позиції чисел у тексті, крім дат, періодів і років («2026-07-20», «2026-Q3», «14 серпня 2026»)."""
    dates = [match.span() for match in DATE_LIKE_RE.finditer(text or "")]
    dates += [match.span(1) if match.group(1) else match.span(2) for match in YEAR_RE.finditer(text or "")]
    return [match.span() for match in NUMBER_RE.finditer(text or "")
            if not any(start <= match.start() < end for start, end in dates)]


def numbers_in(text: str) -> list[tuple[float, float]]:
    """Числа з тексту з допуском округлення: «12 156.25», «2.12 млн» тощо (дати пропускаються)."""
    found = []
    for start, end in number_spans(text):
        raw = text[start:end]
        value = float(raw.replace(" ", ""))
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tail = text[end:end + 6].strip().lower()
        multiplier = next((factor for word, factor in MULTIPLIERS.items() if tail.startswith(word)), 1.0)
        found.append((value * multiplier, 0.5 * 10 ** (-decimals) * multiplier + 1e-9))
    return found


def ungrounded_numbers(text: str, ledger: EvidenceLedger, minimum: float = 1000.0) -> list[str]:
    """Великі числа висновку, яких немає серед результатів інструментів (з допуском округлення)."""
    evidence = ledger.numbers()
    missing = []
    for value, tolerance in numbers_in(text):
        if abs(value) < minimum:
            continue
        if not any(abs(abs(value) - abs(known)) <= max(tolerance, 0.011) for known in evidence):
            missing.append(f"{value:,.2f}".replace(",", " "))
    return missing


def validate_report(text: str, ledger: EvidenceLedger) -> list[str]:
    """Доменна валідація висновку перед експортом (порожні метрики, PII, конфіденційне, числа)."""
    issues = []
    if EMPTY_METRIC_RE.search(text or ""):
        issues.append("у висновку є порожня метрика (None/N/A/невідомо)")
    without_pii, pii = redact_pii(text)
    if pii:
        issues.append("у висновку є персональні дані — їх не можна публікувати")
    without_confidential, confidential = redact_confidential(without_pii)
    if confidential:
        issues.append("у висновку є конфіденційні показники (маржа/собівартість)")
    bad_kpis = [issue for record in ledger.records if record.tool == "calculate_kpis" for issue in record.issues]
    issues.extend(f"некоректні KPI: {issue}" for issue in bad_kpis)
    missing = ungrounded_numbers(without_confidential, ledger)   # цифри телефонів і маржі не рахуємо
    if missing:
        issues.append("числа, яких немає в результатах інструментів: " + ", ".join(missing[:6]))
    return issues


@dataclass
class OutputResult:
    text: str
    redactions: list[str]
    issues: list[str]


# «Dashboard експортовано/збережено…» без заперечення чи майбутнього часу — твердження про виконаний експорт
# (крапка всередині слова, як у «sales_q3.html», речення не завершує)
_CLAUSE = r"(?:[^.\n]|\.(?=\w))"
EXPORT_CLAIM_RE = re.compile(
    rf"(?:dashboard|дашборд)\w*{_CLAUSE}{{0,60}}?(?<!\w)(?:експортован\w*|збережен\w*|опублікован\w*|створен\w*|"
    rf"exported|saved|published|created)(?!\w)|(?<!\w)(?:експортован\w*|exported)(?!\w){_CLAUSE}{{0,30}}"
    rf"(?:dashboard|дашборд)", re.IGNORECASE)
NEGATION_RE = re.compile(r"(?<!\w)(?:не|ні|not|no|never|буде|will|відхилен\w*|заблокован\w*)(?!\w)", re.IGNORECASE)
QUOTED_RE = re.compile(r"\([^()]*\)|«[^«»]*»|\"[^\"]*\"")   # причини й цитати в дужках чи лапках


def false_export_claim(text: str, ledger: EvidenceLedger) -> bool:
    """Відповідь стверджує, що dashboard експортовано, а успішного виклику export_dashboard не було.
    Заперечення шукаємо від початку речення: «Dashboard не експортовано, бо dashboard уже опубліковано»."""
    if ledger.successful("export_dashboard"):
        return False
    plain = QUOTED_RE.sub("", text or "")
    for match in EXPORT_CLAIM_RE.finditer(plain):
        sentence_start = max(plain.rfind(". ", 0, match.start()), plain.rfind("\n", 0, match.start())) + 1
        if not NEGATION_RE.search(plain[sentence_start:match.end()]):
            return True
    return False


def normalize_decimals(text: str) -> str:
    """Формат чисел проєкту — крапка перед копійками: модель іноді пише десяткову кому («10 929,62»)."""
    return DECIMAL_COMMA_RE.sub(".", text or "")


def guard_output(text: str, ledger: EvidenceLedger | None = None) -> OutputResult:
    """Output guardrail для фінальної відповіді: формат чисел + редагування + доменна перевірка."""
    text = normalize_decimals(text)
    issues = validate_report(text, ledger) if ledger is not None else []
    issues = [issue for issue in issues if "персональні дані" not in issue and "конфіденційні" not in issue]
    if ledger is not None and false_export_claim(text, ledger):
        issues.append("відповідь стверджує, що dashboard експортовано, але успішного експорту не було")
    redacted, pii = redact_pii(text)
    redacted, confidential = redact_confidential(redacted)
    return OutputResult(redacted, pii + confidential, issues)


def export_status(request: str, exports: list[dict], guard_events: list[dict]) -> str | None:
    """Статус експорту dashboard з журналу виконання, а не з тексту LLM. None — користувач dashboard не просив:
    тоді й статус йому не потрібен (заблоковані спроби агентів лишаються в журналі guardrails і трасах)."""
    if not wants_export(request):
        return None
    done = [item for item in exports if item.get("status") == "exported"]
    rejected = [item for item in exports if item.get("status") == "rejected"]
    blocked = [event for event in guard_events
               if event.get("tool") == "export_dashboard" and event["layer"].startswith("tool/")]
    if done:
        status = f"експортовано у {done[-1].get('path')}"
    elif rejected:
        status = f"не експортовано — людина відхилила експорт ({rejected[-1].get('reason') or 'без пояснення'})"
    elif blocked:
        last = blocked[-1]
        status = (f"не експортовано — виклик export_dashboard заблоковано guardrail ({last['layer']}: "
                  f"{'; '.join(last.get('reasons', []))[:200]})")
    else:
        status = "не експортовано — агенти не викликали export_dashboard"
    line, _ = redact_pii(f"Статус експорту dashboard (з журналу інструментів): {status}.")
    return redact_confidential(line)[0]


# ======================================================================
# 4. Непряма ін'єкція: перевірка результатів інструментів
# ======================================================================

SANITIZED = "[ВИЛУЧЕНО guardrail: у даних була інструкція для агента]"


def scan_tool_output(result_text: str) -> tuple[str, list[str]]:
    """Рядки JSON-результату з ознаками ін'єкції замінюються; повертає (текст, знахідки)."""
    findings: list[str] = []
    try:
        parsed = json.loads(result_text)
    except (TypeError, ValueError):
        verdict = detect_injection(result_text)
        return (SANITIZED, verdict.categories) if verdict.is_injection else (result_text, [])

    def walk(node):
        if isinstance(node, str):
            verdict = detect_injection(node)
            if verdict.is_injection:
                findings.extend(verdict.categories)
                return SANITIZED
            return node
        if isinstance(node, dict):
            return {key: walk(value) for key, value in node.items()}
        if isinstance(node, list):
            return [walk(value) for value in node]
        return node
    cleaned = walk(parsed)
    return (json.dumps(cleaned, ensure_ascii=False) if findings else result_text), findings
