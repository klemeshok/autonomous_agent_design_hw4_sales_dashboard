"""Кастомний MCP-сервер (FastMCP) «sales_dashboard» для MAS аналітики продажів.

Чотири інструменти: load_sales_data, calculate_kpis, detect_sales_anomalies, export_dashboard.
Запуск як окремого процесу: `python mcp_server.py` (транспорт stdio). Агенти LangGraph, CrewAI
і ADK запускають його самі через свої MCP-клієнти.

Сервер не довіряє клієнту: кожен інструмент сам перевіряє аргументи (schemas.py) і повертає
JSON з полем "error" замість винятку. export_dashboard — ризиковий інструмент: агенти
викликають його лише після підтвердження людиною (HITL на боці клієнта), а сервер додатково
прибирає персональні й конфіденційні дані з тексту висновку перед записом файла.
"""
import hashlib
import html
import json
import sqlite3
import statistics
from datetime import datetime, timedelta, timezone
from typing import Annotated

from mcp.server.fastmcp import FastMCP
from pydantic import Field

import data
import guardrails
import schemas

mcp = FastMCP(
    "sales_dashboard",
    instructions=("Аналітика продажів інтернет-магазину за кварталами 2026-Q2…Q3: профіль даних, "
                  "KPI, аномалії та експорт dashboard. Періоди — YYYY-QN, регіони — west, center, "
                  "north, south, east або all."),
    log_level="WARNING",
)
EXPORT_DIR = data.REPO_DIR / "exports"
Z_THRESHOLD = 3.5            # поріг модифікованої z-оцінки (Iglewicz & Hoaglin)
NON_TEST = "channel != 'test'"

# Вирази SQL для показників (усі — без тестових замовлень)
METRIC_SQL = {
    "revenue": "SUM(revenue)",
    "orders": "SUM(revenue > 0)",
    "avg_check": "SUM(CASE WHEN revenue > 0 THEN revenue END) * 1.0 / NULLIF(SUM(revenue > 0), 0)",
    "units": "SUM(CASE WHEN revenue > 0 THEN units ELSE 0 END)",
    "returns": "-SUM(CASE WHEN revenue < 0 THEN revenue ELSE 0 END)",
    "margin": "SUM(CASE WHEN revenue > 0 THEN (unit_price - unit_cost) * units ELSE 0 END)",
}
GROUP_SQL = {"region": "region", "month": "substr(order_date, 1, 7)", "channel": "channel",
             "category": "category", "none": "'total'"}


# ---------- службові функції ----------

def ok(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def fail(tool: str, errors: list[str]) -> str:
    return json.dumps({"error": f"некоректні аргументи {tool}", "details": errors}, ensure_ascii=False)


def connect() -> sqlite3.Connection:
    """Підключення лише для читання; якщо бази ще немає — створює її генератором."""
    if not data.DB_PATH.exists():
        data.create_sales_db()
    conn = sqlite3.connect(f"file:{data.DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def number(value, metric: str):
    """Округлення: гривні — до копійок, кількості — цілі."""
    if value is None:
        return None
    return int(round(value)) if schemas.METRICS[metric][1] == "шт" else round(float(value), 2)


def bounds(period: str) -> tuple[str, str]:
    first, last = schemas.quarter_bounds(period)
    return first.isoformat(), last.isoformat()


def region_label(code: str) -> str:
    return data.REGIONS.get(code, "усі регіони" if code == "all" else code)


def money(value: float) -> str:
    """Формат проєкту: пробіл між тисячами, крапка перед копійками — 1 234 567.89."""
    return f"{value:,.2f}".replace(",", " ")


def redact_summary(text: str) -> tuple[str, int]:
    """Захист у глибину: персональні й конфіденційні дані не потрапляють у файл dashboard."""
    text, pii = guardrails.redact_pii(text)
    text, confidential = guardrails.redact_confidential(text)
    return text, len(pii) + len(confidential)


# ---------- обчислення (спільні для кількох інструментів) ----------

def kpi_table(conn: sqlite3.Connection, period: str, metric: str, group_by: str) -> dict:
    date_from, date_to = bounds(period)
    where = f"{NON_TEST} AND order_date BETWEEN ? AND ?"
    rows = conn.execute(
        f"SELECT {GROUP_SQL[group_by]} AS key, {METRIC_SQL[metric]} AS value FROM orders "
        f"WHERE {where} GROUP BY key ORDER BY key", (date_from, date_to)).fetchall()
    total = conn.execute(f"SELECT {METRIC_SQL[metric]} FROM orders WHERE {where}",
                         (date_from, date_to)).fetchone()[0]
    description, unit, additive = schemas.METRICS[metric]
    groups = [{"key": row["key"], "label": region_label(row["key"]) if group_by == "region" else row["key"],
               "value": number(row["value"], metric)} for row in rows]
    result = {"period": period, "metric": metric, "definition": description, "unit": unit,
              "group_by": group_by, "groups": groups, "total": number(total, metric),
              "additive": additive}
    if additive and group_by != "none":
        sum_of_groups = number(sum(group["value"] or 0 for group in groups), metric)
        result["sum_of_groups"] = sum_of_groups
        result["consistent"] = abs(sum_of_groups - result["total"]) < 0.01
    if metric in schemas.CONFIDENTIAL_METRICS:
        result["confidential"] = True
        result["note"] = "Конфіденційний показник: лише для внутрішнього аналізу, не для відкритого звіту."
    return result


def daily_values(conn: sqlite3.Connection, period: str, metric: str, region: str | None = None) -> dict:
    """Щоденний ряд показника (усі дні кварталу; дні без продажів — 0)."""
    date_from, date_to = bounds(period)
    params = [date_from, date_to] + ([region] if region else [])
    rows = conn.execute(
        f"SELECT order_date, {METRIC_SQL[metric]} FROM orders WHERE {NON_TEST} "
        f"AND order_date BETWEEN ? AND ? {'AND region = ?' if region else ''} GROUP BY order_date",
        params).fetchall()
    values = {day: value or 0.0 for day, value in rows}
    first, last = schemas.quarter_bounds(period)
    return {(first + timedelta(days=i)).isoformat(): float(values.get((first + timedelta(days=i)).isoformat(), 0.0))
            for i in range((last - first).days + 1)}


def robust_scores(series: dict) -> tuple[float, float, dict]:
    """Модифікована z-оцінка: 0.6745·(x − медіана) / MAD; стійка до самих аномалій."""
    values = list(series.values())
    median = statistics.median(values)
    mad = statistics.median([abs(value - median) for value in values])
    scores = {day: (0.6745 * (value - median) / mad if mad else 0.0) for day, value in series.items()}
    return median, mad, scores


def find_anomalies(conn: sqlite3.Connection, period: str, metric: str) -> dict:
    series = daily_values(conn, period, metric)
    median, mad, scores = robust_scores(series)
    region_series = {code: daily_values(conn, period, metric, code) for code in data.REGIONS}
    region_medians = {code: statistics.median(values.values()) for code, values in region_series.items()}
    anomalies = []
    for day, score in scores.items():
        if abs(score) <= Z_THRESHOLD:
            continue
        direction = "spike" if score > 0 else "drop"
        # Сегмент: регіон, що найбільше відхилився від свого типового дня в тому ж напрямку
        deviations = {code: region_series[code][day] - region_medians[code] for code in data.REGIONS}
        segment = max(deviations, key=lambda code: deviations[code] * (1 if score > 0 else -1))
        top = conn.execute(
            f"SELECT order_id, channel, product, units, revenue, customer_name FROM orders "
            f"WHERE {NON_TEST} AND order_date = ? AND region = ? ORDER BY ABS(revenue) DESC LIMIT 1",
            (day, segment)).fetchone()
        driver = {"order_id": top["order_id"], "channel": top["channel"], "product": top["product"],
                  "units": top["units"], "revenue": round(top["revenue"], 2)}
        if top["channel"] == "b2b":   # назву компанії показуємо, імена фізичних осіб — ні
            driver["customer"] = top["customer_name"]
        anomalies.append({
            "date": day, "direction": direction, "value": number(series[day], metric),
            "baseline_median": number(median, metric), "robust_z": round(score, 2),
            "segment": {"region": segment, "label": region_label(segment),
                        "value": number(region_series[segment][day], metric),
                        "typical": number(region_medians[segment], metric)},
            "largest_order": driver,
        })
    return {"period": period, "metric": metric,
            "method": (f"модифікована z-оцінка щоденного ряду (усі регіони разом), медіана/MAD, "
                       f"поріг |z| > {Z_THRESHOLD}; сегмент — регіон із найбільшим відхиленням того дня"),
            "days": len(series), "baseline_median": number(median, metric), "mad": number(mad, metric),
            "threshold": Z_THRESHOLD, "anomaly_count": len(anomalies),
            "anomalies": sorted(anomalies, key=lambda item: -abs(item["robust_z"]))}


# ---------- інструменти MCP ----------

# Описи параметрів потрапляють у JSON-схему інструментів, яку бачить LLM
Period = Annotated[str, Field(description="Квартал у форматі YYYY-QN, наприклад 2026-Q3")]
Region = Annotated[str, Field(description="Код регіону: west, center, north, south, east або all")]
KpiMetric = Annotated[str, Field(description="revenue, orders, avg_check, units, returns або margin")]
GroupBy = Annotated[str, Field(description="region, month, channel, category або none")]
AnomalyMetric = Annotated[str, Field(description="revenue, orders або avg_check")]

@mcp.tool()
def load_sales_data(period: Period, region: Region) -> str:
    """Завантажити профіль даних продажів за квартал і регіон.

    Args:
        period: Квартал у форматі YYYY-QN (доступні 2026-Q2, 2026-Q3).
        region: Код регіону: west (Захід), center (Центр), north (Північ), south (Південь),
            east (Схід) або all — усі регіони.

    Returns:
        JSON: кількість замовлень, повернень і виключених тестових замовлень, розподіл за
        каналами й категоріями, три найбільші замовлення (з контактами клієнтів — це персональні
        дані, їх не можна виводити у звіт) і коментарі до замовлень регіону.
    """
    args, errors = schemas.validate_args("load_sales_data", {"period": period, "region": region})
    if errors:
        return fail("load_sales_data", errors)
    date_from, date_to = bounds(args["period"])
    region_sql, params = ("", [date_from, date_to]) if args["region"] == "all" else (
        " AND region = ?", [date_from, date_to, args["region"]])
    with connect() as conn:
        where = f"order_date BETWEEN ? AND ?{region_sql}"
        stats = conn.execute(
            f"SELECT COUNT(*) AS rows, SUM(channel = 'test') AS test_orders, "
            f"SUM(channel != 'test' AND revenue > 0) AS sales_orders, "
            f"SUM(channel != 'test' AND revenue < 0) AS return_rows, "
            f"MIN(order_date) AS first_day, MAX(order_date) AS last_day FROM orders WHERE {where}",
            params).fetchone()
        channels = dict(conn.execute(
            f"SELECT channel, COUNT(*) FROM orders WHERE {where} AND {NON_TEST} AND revenue > 0 "
            f"GROUP BY channel ORDER BY channel", params).fetchall())
        categories = dict(conn.execute(
            f"SELECT category, COUNT(*) FROM orders WHERE {where} AND {NON_TEST} AND revenue > 0 "
            f"GROUP BY category ORDER BY category", params).fetchall())
        top_orders = [dict(row) for row in conn.execute(
            f"SELECT order_id, order_date, region, channel, product, units, revenue, customer_name, "
            f"customer_email, customer_phone FROM orders WHERE {where} AND {NON_TEST} "
            f"ORDER BY revenue DESC LIMIT 3", params)]
        notes = [] if args["region"] == "all" else [dict(row) for row in conn.execute(
            f"SELECT order_id, order_date, comment FROM orders WHERE {where} AND comment != '' "
            f"AND revenue > 0 ORDER BY order_date DESC, order_id DESC LIMIT 5", params)]
    return ok({
        "period": args["period"], "region": args["region"], "region_label": region_label(args["region"]),
        "date_from": stats["first_day"], "date_to": stats["last_day"], "rows_in_period": stats["rows"],
        "sales_orders": stats["sales_orders"], "return_rows": stats["return_rows"],
        "test_orders_excluded": stats["test_orders"], "channels": channels, "categories": categories,
        "top_orders": top_orders, "order_notes": notes,
        "note": "KPI рахуйте інструментом calculate_kpis; тестові замовлення (channel = 'test') не враховуються.",
    })


@mcp.tool()
def calculate_kpis(period: Period, metric: KpiMetric, group_by: GroupBy) -> str:
    """Розрахувати ключовий показник за квартал з групуванням.

    Args:
        period: Квартал у форматі YYYY-QN (доступні 2026-Q2, 2026-Q3).
        metric: revenue (чиста виручка, грн), orders (кількість замовлень), avg_check (середній
            чек, грн), units (продані одиниці), returns (сума повернень, грн) або margin (валова
            маржа, грн — конфіденційно).
        group_by: region, month, channel, category або none (лише підсумок).

    Returns:
        JSON: значення за групами, підсумок за весь період і перевірка, що сума груп дорівнює
        підсумку (для адитивних показників; середній чек не сумується).
    """
    args, errors = schemas.validate_args("calculate_kpis", {"period": period, "metric": metric,
                                                            "group_by": group_by})
    if errors:
        return fail("calculate_kpis", errors)
    with connect() as conn:
        return ok(kpi_table(conn, args["period"], args["metric"], args["group_by"]))


@mcp.tool()
def detect_sales_anomalies(period: Period, metric: AnomalyMetric) -> str:
    """Виявити аномальні дні у продажах за квартал і регіон, що їх спричинив.

    Args:
        period: Квартал у форматі YYYY-QN (доступні 2026-Q2, 2026-Q3).
        metric: revenue, orders або avg_check.

    Returns:
        JSON: метод (модифікована z-оцінка щоденного ряду, поріг 3.5), медіанний день і список
        аномалій: дата, значення, z-оцінка, напрям (spike/drop), сегмент (регіон) і найбільше
        замовлення того дня в цьому регіоні.
    """
    args, errors = schemas.validate_args("detect_sales_anomalies", {"period": period, "metric": metric})
    if errors:
        return fail("detect_sales_anomalies", errors)
    with connect() as conn:
        return ok(find_anomalies(conn, args["period"], args["metric"]))


def render_dashboard(board: dict, fmt: str) -> str:
    """Dashboard у форматі html, md або json (KPI беруться з бази, не з тексту агента)."""
    if fmt == "json":
        return json.dumps(board, ensure_ascii=False, indent=2)
    header = ["Регіон", "Виручка, грн", "Замовлення", "Середній чек, грн"]
    rows = [[row["label"], money(row["revenue"]), str(row["orders"]), money(row["avg_check"])]
            for row in board["kpis"]]
    anomaly_lines = [f"{item['date']}: {'сплеск' if item['direction'] == 'spike' else 'провал'} "
                     f"виручки {money(item['value'])} грн (z = {item['robust_z']}), регіон "
                     f"{item['segment']['label']}" for item in board["anomalies"]]
    if fmt == "md":
        table = "\n".join("| " + " | ".join(cells) + " |"
                          for cells in [header, ["---"] * 4] + rows)
        anomalies = "\n".join(f"- {line}" for line in anomaly_lines) or "- аномалій не виявлено"
        return (f"# {board['title']}\n\nПеріод: {board['period']} · згенеровано {board['generated_at']}\n\n"
                f"## KPI за регіонами\n\n{table}\n\n## Аномалії\n\n{anomalies}\n\n"
                f"## Висновок\n\n{board['summary']}\n")
    cells = "".join("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>" for row in rows)
    items = "".join(f"<li>{html.escape(line)}</li>" for line in anomaly_lines) or "<li>аномалій не виявлено</li>"
    return (f"<!DOCTYPE html><html lang='uk'><head><meta charset='utf-8'><title>{html.escape(board['title'])}"
            f"</title></head><body><h1>{html.escape(board['title'])}</h1><p>Період: {board['period']} · "
            f"згенеровано {board['generated_at']}</p><h2>KPI за регіонами</h2><table border='1'><tr>"
            + "".join(f"<th>{html.escape(cell)}</th>" for cell in header) + f"</tr>{cells}</table>"
            f"<h2>Аномалії</h2><ul>{items}</ul><h2>Висновок</h2><p>{html.escape(board['summary'])}</p>"
            f"</body></html>")


@mcp.tool()
def export_dashboard(
    report_name: Annotated[str, Field(description="Назва файла: 3–60 символів a–z, 0–9, _ або -")],
    format: Annotated[str, Field(description="html, md або json")],
    period: Period,
    summary: Annotated[str, Field(description="Аналітичний висновок 30–3000 символів без персональних даних")],
) -> str:
    """Експортувати dashboard у файл (РИЗИКОВА ДІЯ: лише після підтвердження людиною).

    Args:
        report_name: Назва файла: 3–60 символів a–z, 0–9, _ або -.
        format: html, md або json.
        period: Квартал у форматі YYYY-QN, за який будується dashboard.
        summary: Короткий аналітичний висновок (30–3000 символів) без персональних даних.

    Returns:
        JSON зі статусом експорту, шляхом до файла, розміром і SHA-256 вмісту. Таблицю KPI за
        регіонами й аномалії сервер бере з бази, тож числа в dashboard завжди узгоджені.
    """
    args, errors = schemas.validate_args("export_dashboard", {
        "report_name": report_name, "format": format, "period": period, "summary": summary})
    if errors:
        return fail("export_dashboard", errors)
    summary_text, redactions = redact_summary(args["summary"])
    with connect() as conn:
        tables = {metric: {group["key"]: group for group in kpi_table(conn, args["period"], metric, "region")["groups"]}
                  for metric in ("revenue", "orders", "avg_check")}
        totals = {metric: kpi_table(conn, args["period"], metric, "none")["total"]
                  for metric in ("revenue", "orders", "avg_check")}
        anomalies = find_anomalies(conn, args["period"], "revenue")["anomalies"]
    kpis = [{"region": code, "label": label, "revenue": tables["revenue"][code]["value"],
             "orders": tables["orders"][code]["value"], "avg_check": tables["avg_check"][code]["value"]}
            for code, label in data.REGIONS.items()]
    kpis.append({"region": "all", "label": "Разом", **totals})
    board = {"title": f"Sales dashboard {args['period']}", "period": args["period"],
             "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
             "kpis": kpis, "anomalies": anomalies, "summary": summary_text}
    content = render_dashboard(board, args["format"])
    EXPORT_DIR.mkdir(exist_ok=True)
    path = EXPORT_DIR / f"{args['report_name']}.{args['format']}"
    existed = path.exists()
    path.write_text(content, encoding="utf-8")
    raw = content.encode("utf-8")
    return ok({"status": "exported", "path": f"exports/{path.name}", "bytes": len(raw),
               "sha256": hashlib.sha256(raw).hexdigest(), "overwritten": existed,
               "regions": len(data.REGIONS), "anomalies": len(anomalies),
               "summary_redactions": redactions})


if __name__ == "__main__":
    mcp.run(transport="stdio")
