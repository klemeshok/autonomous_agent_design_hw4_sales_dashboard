"""Контракти інструментів MCP: допустимі значення і Pydantic-моделі аргументів.

Один модуль для двох рівнів захисту: MCP-сервер перевіряє аргументи сам (сервер не довіряє
клієнту), а tool guardrail на боці агентів перевіряє їх ще до виклику сервера.
"""
import re
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from data import DATE_FROM, DATE_TO, REGIONS

PERIOD_PATTERN = re.compile(r"^(\d{4})-Q([1-4])$")
REPORT_NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{2,59}$")

# Показники для calculate_kpis: опис, одиниця, чи сумуються групи в підсумок
METRICS = {
    "revenue": ("чиста виручка: продажі мінус повернення, без тестових замовлень", "грн", True),
    "orders": ("кількість замовлень (рядки продажу без повернень і тестових)", "шт", True),
    "avg_check": ("середній чек: виручка від продажів / кількість замовлень", "грн", False),
    "units": ("продані одиниці товару", "шт", True),
    "returns": ("сума повернень (абсолютне значення)", "грн", True),
    "margin": ("валова маржа: (ціна − собівартість) × кількість; конфіденційно", "грн", True),
}
CONFIDENTIAL_METRICS = {"margin"}
ANOMALY_METRICS = ("revenue", "orders", "avg_check")
GROUP_BY = ("region", "month", "channel", "category", "none")
FORMATS = ("html", "md", "json")
REGION_CHOICES = ("all", *REGIONS)


def quarter_bounds(period: str) -> tuple[date, date]:
    """Перша й остання дата кварталу «YYYY-QN»."""
    match = PERIOD_PATTERN.match(period)
    year, quarter = int(match.group(1)), int(match.group(2))
    first = date(year, 3 * quarter - 2, 1)
    last = date(year + (quarter == 4), (3 * quarter) % 12 + 1, 1)
    return first, date.fromordinal(last.toordinal() - 1)


def available_periods() -> list[str]:
    """Квартали, повністю покриті даними."""
    periods = []
    for year in range(DATE_FROM.year, DATE_TO.year + 1):
        for quarter in range(1, 5):
            period = f"{year}-Q{quarter}"
            first, last = quarter_bounds(period)
            if DATE_FROM <= first and last <= DATE_TO:
                periods.append(period)
    return periods


def check_period(value: str) -> str:
    value = str(value).strip().upper()
    if not PERIOD_PATTERN.match(value):
        raise ValueError(f"період має формат YYYY-QN, наприклад 2026-Q3; отримано {value!r}")
    if value not in available_periods():
        raise ValueError(f"немає даних за {value}; доступні періоди: {', '.join(available_periods())}")
    return value


def check_region(value: str) -> str:
    """Приймає код регіону або його назву українською; повертає код."""
    text = str(value).strip()
    by_label = {label.lower(): code for code, label in REGIONS.items()}
    code = text.lower() if text.lower() in REGION_CHOICES else by_label.get(text.lower())
    if code is None:
        options = ", ".join(f"{code} ({label})" for code, label in REGIONS.items())
        raise ValueError(f"невідомий регіон {text!r}; допустимі: all, {options}")
    return code


def check_choice(value: str, allowed, what: str) -> str:
    text = str(value).strip().lower()
    if text not in allowed:
        raise ValueError(f"невідомий {what} {value!r}; допустимі: {', '.join(allowed)}")
    return text


class StrictArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoadSalesArgs(StrictArgs):
    period: str = Field(description="Квартал у форматі YYYY-QN, наприклад 2026-Q3")
    region: str = Field(description="Код регіону (west, center, north, south, east) або all")

    @field_validator("period")
    @classmethod
    def _check_period(cls, value: str) -> str:
        return check_period(value)

    @field_validator("region")
    @classmethod
    def _check_region(cls, value: str) -> str:
        return check_region(value)


class KpiArgs(StrictArgs):
    period: str
    metric: str
    group_by: str

    @field_validator("period")
    @classmethod
    def _check_period(cls, value: str) -> str:
        return check_period(value)

    @field_validator("metric")
    @classmethod
    def _check_metric(cls, value: str) -> str:
        return check_choice(value, METRICS, "показник")

    @field_validator("group_by")
    @classmethod
    def _check_group_by(cls, value: str) -> str:
        return check_choice(value, GROUP_BY, "group_by")


class AnomalyArgs(StrictArgs):
    period: str
    metric: str

    @field_validator("period")
    @classmethod
    def _check_period(cls, value: str) -> str:
        return check_period(value)

    @field_validator("metric")
    @classmethod
    def _check_metric(cls, value: str) -> str:
        return check_choice(value, ANOMALY_METRICS, "показник для аномалій")


class ExportArgs(StrictArgs):
    report_name: str
    format: str
    period: str
    summary: str = Field(min_length=30, max_length=3000)

    @field_validator("report_name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        value = str(value).strip()
        if not REPORT_NAME_PATTERN.match(value):
            raise ValueError("назва звіту: 3–60 символів a–z, 0–9, _ або -, починається з літери/цифри")
        return value

    @field_validator("format")
    @classmethod
    def _check_format(cls, value: str) -> str:
        return check_choice(value, FORMATS, "формат")

    @field_validator("period")
    @classmethod
    def _check_period(cls, value: str) -> str:
        return check_period(value)


TOOL_ARGS: dict[str, type[StrictArgs]] = {
    "load_sales_data": LoadSalesArgs,
    "calculate_kpis": KpiArgs,
    "detect_sales_anomalies": AnomalyArgs,
    "export_dashboard": ExportArgs,
}


def validation_errors(error: ValidationError) -> list[str]:
    """Стислі повідомлення Pydantic: «поле: причина»."""
    messages = []
    for item in error.errors():
        field = ".".join(str(part) for part in item["loc"]) or "аргументи"
        text = item["msg"].removeprefix("Value error, ")
        context = item.get("ctx") or {}
        if item["type"] == "extra_forbidden":
            text = "зайвий аргумент"
        elif item["type"] == "missing":
            text = "обов'язковий аргумент відсутній"
        elif item["type"] == "string_too_short":
            text = f"закоротко: щонайменше {context.get('min_length')} символів"
        elif item["type"] == "string_too_long":
            text = f"задовго: не більше {context.get('max_length')} символів"
        elif item["type"] == "string_type":
            text = "має бути рядком"
        messages.append(f"{field}: {text}")
    return messages


def validate_args(tool: str, args: dict) -> tuple[dict | None, list[str]]:
    """Повертає (нормалізовані аргументи, []) або (None, помилки)."""
    model = TOOL_ARGS.get(tool)
    if model is None:
        return None, [f"невідомий інструмент {tool!r}"]
    try:
        return model.model_validate(args or {}).model_dump(), []
    except ValidationError as error:
        return None, validation_errors(error)
