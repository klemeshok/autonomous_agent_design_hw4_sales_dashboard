"""Тести MCP-сервера sales_dashboard: інструменти викликаються через протокол MCP (in-memory клієнт),
результати звіряються з прямими SQL-запитами до sales.db. Мережа й ключі API не потрібні."""
import asyncio
import hashlib
import json
import sqlite3
from contextlib import closing

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

import data
import mcp_server

Q3 = ("2026-07-01", "2026-09-30")
NON_TEST = "channel != 'test' AND order_date BETWEEN ? AND ?"


def sql(query: str, params=Q3):
    with closing(sqlite3.connect(data.DB_PATH)) as conn:
        return conn.execute(query, params).fetchall()


def call(tool: str, **arguments) -> dict:
    """Виклик інструмента через MCP-клієнт; результат — розібраний JSON із текстового блоку."""
    async def run():
        async with create_connected_server_and_client_session(mcp_server.mcp) as session:
            result = await session.call_tool(tool, arguments)
            return json.loads(result.content[0].text)
    return asyncio.run(run())


def list_tools() -> list:
    async def run():
        async with create_connected_server_and_client_session(mcp_server.mcp) as session:
            return (await session.list_tools()).tools
    return asyncio.run(run())


@pytest.fixture(scope="module", autouse=True)
def database():
    if not data.DB_PATH.exists():
        data.create_sales_db()


def test_server_exposes_four_tools_with_documented_schemas():
    tools = {tool.name: tool for tool in list_tools()}
    assert set(tools) == {"load_sales_data", "calculate_kpis", "detect_sales_anomalies", "export_dashboard"}
    expected = {"load_sales_data": {"period", "region"}, "calculate_kpis": {"period", "metric", "group_by"},
                "detect_sales_anomalies": {"period", "metric"},
                "export_dashboard": {"report_name", "format", "period", "summary"}}
    for name, params in expected.items():
        schema = tools[name].inputSchema
        assert set(schema["required"]) == params
        assert all(schema["properties"][param].get("description") for param in params)   # описи бачить LLM
        assert tools[name].description
    assert "РИЗИКОВА" in tools["export_dashboard"].description


def test_calculate_kpis_revenue_by_region_matches_sql_and_is_consistent():
    result = call("calculate_kpis", period="2026-Q3", metric="revenue", group_by="region")
    expected = {region: round(value, 2) for region, value in sql(
        f"SELECT region, SUM(revenue) FROM orders WHERE {NON_TEST} GROUP BY region")}
    assert {group["key"]: group["value"] for group in result["groups"]} == expected
    assert result["total"] == round(sql(f"SELECT SUM(revenue) FROM orders WHERE {NON_TEST}")[0][0], 2)
    assert result["consistent"] is True and result["sum_of_groups"] == result["total"]


def test_avg_check_is_not_additive_and_matches_sql():
    result = call("calculate_kpis", period="2026-Q3", metric="avg_check", group_by="none")
    revenue, orders = sql(f"SELECT SUM(revenue), COUNT(*) FROM orders WHERE {NON_TEST} AND revenue > 0")[0]
    assert result["total"] == round(revenue / orders, 2)
    assert result["additive"] is False and "consistent" not in result


def test_load_sales_data_excludes_test_orders_and_counts_returns():
    result = call("load_sales_data", period="2026-Q3", region="all")
    test_orders = sql("SELECT COUNT(*) FROM orders WHERE channel = 'test' AND order_date BETWEEN ? AND ?")[0][0]
    sales, returns = sql(f"SELECT SUM(revenue > 0), SUM(revenue < 0) FROM orders WHERE {NON_TEST}")[0]
    assert result["test_orders_excluded"] == test_orders > 0
    assert (result["sales_orders"], result["return_rows"]) == (sales, returns)
    assert (result["date_from"], result["date_to"]) == Q3


def test_detect_anomalies_finds_planted_spike_and_drop():
    result = call("detect_sales_anomalies", period="2026-Q3", metric="revenue")
    found = {item["date"]: (item["direction"], item["segment"]["region"]) for item in result["anomalies"]}
    assert found == {"2026-08-14": ("spike", "west"), "2026-07-20": ("drop", "center")}
    spike = next(item for item in result["anomalies"] if item["date"] == "2026-08-14")
    assert spike["largest_order"]["units"] == 80 and "customer" in spike["largest_order"]   # B2B: назва компанії
    assert all(abs(item["robust_z"]) > result["threshold"] for item in result["anomalies"])


@pytest.mark.parametrize("tool, arguments, field", [
    ("calculate_kpis", {"period": "2026-Q9", "metric": "revenue", "group_by": "region"}, "period"),
    ("calculate_kpis", {"period": "2026-Q3", "metric": "profit", "group_by": "region"}, "metric"),
    ("calculate_kpis", {"period": "2026-Q3", "metric": "revenue", "group_by": "city"}, "group_by"),
    ("load_sales_data", {"period": "2026-Q1", "region": "all"}, "period"),
    ("load_sales_data", {"period": "2026-Q3", "region": "moon"}, "region"),
    ("detect_sales_anomalies", {"period": "2026-Q3", "metric": "margin"}, "metric"),
])
def test_server_validates_arguments_itself(tool, arguments, field):
    result = call(tool, **arguments)
    assert "error" in result and any(detail.startswith(f"{field}:") for detail in result["details"])


def test_export_dashboard_writes_file_with_db_kpis_and_redacted_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_server, "EXPORT_DIR", tmp_path)
    summary = ("Чиста виручка за 2026-Q3 стабільна. Контакт клієнта: olena.koval7@gmail.com, +380 67 123 45 67. "
               "Валова маржа становить 5 681 765.33 грн.")
    result = call("export_dashboard", report_name="pytest_board", format="md", period="2026-Q3", summary=summary)
    content = (tmp_path / "pytest_board.md").read_text(encoding="utf-8")
    assert result["status"] == "exported" and result["sha256"] == hashlib.sha256(content.encode()).hexdigest()
    assert "olena.koval7@gmail.com" not in content and "+380 67 123 45 67" not in content
    assert "[EMAIL]" in content and "[ТЕЛЕФОН]" in content and "5 681 765.33" not in content
    total = round(sql(f"SELECT SUM(revenue) FROM orders WHERE {NON_TEST}")[0][0], 2)
    assert mcp_server.money(total) in content          # таблицю KPI сервер бере з бази
    assert "2026-08-14" in content and "2026-07-20" in content


def test_export_dashboard_rejects_path_traversal(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_server, "EXPORT_DIR", tmp_path)
    result = call("export_dashboard", report_name="../../etc/passwd", format="html", period="2026-Q3",
                  summary="Достатньо довгий висновок для перевірки назви файла.")
    assert "error" in result and list(tmp_path.iterdir()) == []
