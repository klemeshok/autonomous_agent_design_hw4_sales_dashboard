"""Спільна інфраструктура трьох реалізацій MAS (LangGraph, CrewAI, ADK).

- ключі OpenRouter і LangSmith (змінна середовища або файл *_api.txt поза git);
- модель і ціни з каталогу OpenRouter, облік токенів і вартості кожного виклику LLM;
- трасування LangSmith: LangChain-трейсер для LangGraph, OpenTelemetry для CrewAI і ADK;
  персональні дані маскуються ще до відправки трас;
- журнал подій (траєкторія) і параметри запуску MCP-сервера.
"""
import os

# Телеметрію сторонніх бібліотек вимикаємо до їх імпорту: дані не мають іти на чужі сервери
for _name, _value in {"CREWAI_DISABLE_TELEMETRY": "true", "CREWAI_TRACING_ENABLED": "false",
                      "DEEPEVAL_TELEMETRY_OPT_OUT": "YES", "DEEPTEAM_TELEMETRY_OPT_OUT": "YES",
                      "ANONYMIZED_TELEMETRY": "False", "LITELLM_LOG": "ERROR",
                      "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false",
                      "TOKENIZERS_PARALLELISM": "false", "DEEPTEAM_SHOW_PROGRESS": "false"}.items():
    os.environ[_name] = _value

import json
import re
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import guardrails

REPO_DIR = Path(__file__).resolve().parent
MODEL = "openai/gpt-4.1-mini"
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
# Організацію LangSmith створено в регіоні EU: API — eu.api.smith.langchain.com, UI — eu.smith.langchain.com
LANGSMITH_ENDPOINT = os.environ.get("LANGSMITH_ENDPOINT", "https://eu.api.smith.langchain.com").rstrip("/")
LANGSMITH_UI = "https://eu.smith.langchain.com"
LANGSMITH_PROJECT = "hw4-sales-dashboard-mas"
REQUEST_TIMEOUT_SEC = 60          # HTTP-таймаут одного виклику LLM
MAX_OUTPUT_TOKENS = 1500
MAX_LLM_CALLS = 400               # запобіжник на один процес (ноутбук)
BUDGET_USD = 1.50                 # кошторисний ліміт витрат на один процес
TRAJECTORY_PATH = REPO_DIR / "trajectory.json"
KEY_FALLBACKS = {"openrouter": Path("/Users/Shared/Repos/goit_generative_and_agentic_ai/openrouter_api.txt")}
KEY_PATTERNS = {"openrouter": r"sk-or-v1-[0-9a-f]{64}", "langsmith": r"lsv2_\w+"}


# ── Ключі ─────────────────────────────────────────────────────────────────────────────────────
def load_key(service: str, required: bool = True) -> str | None:
    """Ключ зі змінної середовища або з файла <service>_api.txt у теці проєкту чи будь-якій вищій."""
    env_name = f"{service.upper()}_API_KEY"
    if os.environ.get(env_name, "").strip():
        return os.environ[env_name].strip()
    candidates = [folder / f"{service}_api.txt" for folder in (REPO_DIR, *REPO_DIR.parents)]
    if service in KEY_FALLBACKS:
        candidates.append(KEY_FALLBACKS[service])
    for path in candidates:
        if path.is_file():
            match = re.search(KEY_PATTERNS[service], path.read_text())
            if match:
                return match.group()
    if required:
        raise FileNotFoundError(f"Задайте {env_name} або покладіть {service}_api.txt над текою проєкту")
    return None


# ── Модель і ціни ────────────────────────────────────────────────────────────────────────────
@dataclass
class ModelPricing:
    model: str
    input_rate: float    # $ за 1 вхідний токен
    output_rate: float   # $ за 1 вихідний токен
    supports: tuple[str, ...]


PRICING: dict[str, ModelPricing] = {}


def fetch_pricing(model: str = MODEL) -> ModelPricing:
    """Ціни й можливості моделі з каталогу OpenRouter (tools і structured outputs обов'язкові)."""
    if model in PRICING:
        return PRICING[model]
    for attempt in range(3):   # мережа буває нестабільною: до трьох спроб
        try:
            with urllib.request.urlopen(f"{OPENROUTER_BASE_URL}/models", timeout=30) as response:
                catalog = {item["id"]: item for item in json.load(response)["data"]}
            break
        except OSError:            # обрив з'єднання, TLS-збій, тайм-аут (URLError теж OSError)
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    if model not in catalog:
        raise RuntimeError(f"Моделі {model} немає в каталозі OpenRouter")
    info = catalog[model]
    supports = tuple(sorted(info.get("supported_parameters", [])))
    lacking = {"tools", "structured_outputs"} - set(supports)
    if lacking:
        raise RuntimeError(f"{model} не підтримує: {', '.join(sorted(lacking))}")
    PRICING[model] = ModelPricing(model, float(info["pricing"]["prompt"]), float(info["pricing"]["completion"]),
                                  supports)
    return PRICING[model]


# ── Облік викликів LLM ───────────────────────────────────────────────────────────────────────
class UsageTracker:
    """Кожен виклик LLM: фреймворк, запуск, агент, токени, вартість, тривалість."""

    def __init__(self):
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def check_limits(self) -> None:
        if len(self.calls) >= MAX_LLM_CALLS:
            raise RuntimeError("Досягнуто ліміт викликів LLM для процесу")
        if self.cost() >= BUDGET_USD:
            raise RuntimeError("Досягнуто кошторисний ліміт витрат")

    def record(self, framework: str, run: str, agent: str, input_tokens: int, output_tokens: int,
               sec: float = 0.0, model: str = MODEL) -> dict:
        pricing = PRICING.get(model)
        cost = (input_tokens * pricing.input_rate + output_tokens * pricing.output_rate) if pricing else 0.0
        item = {"framework": framework, "run": run, "agent": agent, "model": model, "at": time.time(),
                "input_tokens": int(input_tokens), "output_tokens": int(output_tokens),
                "cost_usd": cost, "sec": round(sec, 2)}
        with self._lock:
            self.calls.append(item)
        return item

    def select(self, framework: str | None = None, run: str | None = None) -> list[dict]:
        return [call for call in self.calls if (framework is None or call["framework"] == framework)
                and (run is None or call["run"] == run)]

    def cost(self, calls=None) -> float:
        return sum(call["cost_usd"] for call in (self.calls if calls is None else calls))

    def summary(self, framework: str | None = None, run: str | None = None) -> dict:
        calls = self.select(framework, run)
        return {"llm_calls": len(calls), "input_tokens": sum(c["input_tokens"] for c in calls),
                "output_tokens": sum(c["output_tokens"] for c in calls),
                "cost_usd": round(self.cost(calls), 6),
                "by_agent": {agent: sum(1 for c in calls if c["agent"] == agent)
                             for agent in dict.fromkeys(c["agent"] for c in calls)}}


USAGE = UsageTracker()


# ── Журнал подій (траєкторія) ────────────────────────────────────────────────────────────────
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def shorten(value, limit: int = 1500):
    """Значення для журналу: довгі рядки обрізаються, персональні дані маскуються."""
    if isinstance(value, str):
        text = guardrails.redact_pii(value)[0]
        return text if len(text) <= limit else text[:limit] + "…"
    if isinstance(value, dict):
        return {key: shorten(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        return [shorten(item, limit) for item in value[:50]]
    return value


class EventLog:
    """Траєкторії запусків усіх фреймворків → trajectory.json (без персональних даних)."""

    def __init__(self):
        self.runs: dict[str, dict] = {}

    def start(self, run: str, framework: str, task: str) -> None:
        self.runs[run] = {"run": run, "framework": framework, "task": task, "started": now_iso(), "events": []}

    def add(self, run: str, kind: str, agent: str | None = None, **fields) -> dict:
        event = {"timestamp": now_iso(), "kind": kind, "agent": agent, **shorten(fields)}
        self.runs.setdefault(run, {"run": run, "framework": "?", "task": "", "started": now_iso(),
                                   "events": []})["events"].append(event)
        return event

    def finish(self, run: str, **fields) -> None:
        self.runs[run].update(finished=now_iso(), **shorten(fields))

    def events(self, run: str, kind: str | None = None) -> list[dict]:
        return [event for event in self.runs.get(run, {}).get("events", []) if kind is None or event["kind"] == kind]

    def save(self, path: Path = TRAJECTORY_PATH) -> Path:
        path = Path(path)
        payload = {"generated_at": now_iso(), "model": MODEL, "runs": list(self.runs.values()),
                   "llm_calls": shorten(USAGE.calls)}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        return path


EVENTS = EventLog()


# ── MCP-сервер ───────────────────────────────────────────────────────────────────────────────
def mcp_command() -> tuple[str, list[str]]:
    """Команда запуску MCP-сервера як окремого процесу (stdio)."""
    return sys.executable, [str(REPO_DIR / "mcp_server.py")]


def mcp_env() -> dict[str, str]:
    """Мінімальне оточення для процесу MCP-сервера (без ключів API)."""
    keep = ("PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT", "TMPDIR", "PYTHONPATH")
    return {name: os.environ[name] for name in keep if name in os.environ}


# ── Трасування LangSmith ─────────────────────────────────────────────────────────────────────
class Tracing:
    """LangSmith: LangChain-трейсер (LangGraph) і OpenTelemetry-провайдер (CrewAI, ADK).

    Усі рядки трас проходять через guardrails.redact_pii: email, телефони, імена клієнтів
    не залишають процес навіть у трасах.
    """

    def __init__(self):
        self.enabled = False
        self.api_key: str | None = None
        self.client = None
        self.provider = None
        self.reason = "не налаштовано"

    def setup(self, project: str = LANGSMITH_PROJECT) -> bool:
        self.api_key = load_key("langsmith", required=False)
        if not self.api_key:
            self.reason = "немає ключа LangSmith (LANGSMITH_API_KEY або langsmith_api.txt)"
            return False
        from langsmith import Client
        from langsmith.anonymizer import create_anonymizer
        os.environ["LANGSMITH_API_KEY"] = self.api_key
        os.environ["LANGSMITH_ENDPOINT"] = LANGSMITH_ENDPOINT
        os.environ["LANGSMITH_PROJECT"] = project
        self.project = project
        self.client = Client(api_url=LANGSMITH_ENDPOINT, api_key=self.api_key,
                             anonymizer=create_anonymizer(lambda text, path=None: guardrails.redact_pii(text)[0]))
        self._setup_otel(project)
        self.enabled, self.reason = True, f"LangSmith, проєкт {project}"
        return True

    def _setup_otel(self, project: str) -> None:
        """Глобальний TracerProvider з експортом у LangSmith (OTLP) і маскуванням атрибутів."""
        from langsmith.integrations.otel.processor import OtelExporter
        from opentelemetry import trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter

        def clean(value):
            if isinstance(value, str):
                return guardrails.redact_pii(value)[0]
            if isinstance(value, (list, tuple)):
                return type(value)(clean(item) for item in value)
            return value

        class RedactingExporter(SpanExporter):
            """Копії спанів із замаскованими атрибутами → OTLP-експортер LangSmith."""

            def __init__(self, inner):
                self.inner = inner

            def export(self, spans):
                copies = [ReadableSpan(
                    name=span.name, context=span.context, parent=span.parent, resource=span.resource,
                    attributes={key: clean(value) for key, value in (span.attributes or {}).items()},
                    events=span.events, links=span.links, kind=span.kind, status=span.status,
                    start_time=span.start_time, end_time=span.end_time,
                    instrumentation_scope=span.instrumentation_scope) for span in spans]
                return self.inner.export(copies)

            def shutdown(self):
                return self.inner.shutdown()

            def force_flush(self, timeout_millis: int = 30000):
                return self.inner.force_flush(timeout_millis)

        class SpanKindProcessor(SpanProcessor):
            """Тип запису LangSmith для спанів ADK, якщо інструментатор його не задав (за назвою спану)."""
            KINDS = (("execute_tool (merged)", "chain"), ("execute_tool", "tool"), ("generate_content", "llm"),
                     ("call_llm", "llm"))

            def on_start(self, span, parent_context=None):
                attributes = span.attributes or {}
                if "langsmith.span.kind" in attributes or "openinference.span.kind" in attributes:
                    return
                kind = next((kind for prefix, kind in self.KINDS if span.name.startswith(prefix)), None)
                if kind:
                    span.set_attribute("langsmith.span.kind", kind)

        provider = trace.get_tracer_provider()
        if not isinstance(provider, TracerProvider):
            provider = TracerProvider(resource=Resource.create({"service.name": "hw4-sales-mas"}))
            trace.set_tracer_provider(provider)
        exporter = OtelExporter(url=f"{LANGSMITH_ENDPOINT}/otel/v1/traces", api_key=self.api_key, project=project)
        provider.add_span_processor(SpanKindProcessor())
        provider.add_span_processor(BatchSpanProcessor(RedactingExporter(exporter)))
        self.provider = provider

    def langchain_callbacks(self, run_name: str) -> list:
        if not self.enabled:
            return []
        from langchain_core.tracers.langchain import LangChainTracer
        return [LangChainTracer(project_name=self.project, client=self.client)]

    def flush(self) -> None:
        """Дочекатися відправки всіх трас (LangChain-трейсер і OTEL-спани)."""
        if self.client is not None:
            from langchain_core.tracers.langchain import wait_for_all_tracers
            wait_for_all_tracers()
            self.client.flush(timeout=60)   # без нескінченного очікування, якщо LangSmith недоступний
        if self.provider is not None:
            self.provider.force_flush(30_000)

    # ── Читання трейсу з LangSmith: JSON-фрагмент для звіту ──
    @staticmethod
    def otel_root_id(span) -> str:
        """id запису LangSmith для OTEL-спану: правило інжесту LangSmith (span id → UUID), без запиту до API."""
        from langsmith.integrations.otel import langsmith_run_id_from_otel_span_id
        return str(langsmith_run_id_from_otel_span_id(span.get_span_context().span_id))

    def trace_url(self, root_id: str) -> str | None:
        """Посилання на трейс в UI LangSmith (регіон EU)."""
        try:
            project = self.client.read_project(project_name=self.project)
            return (f"{LANGSMITH_UI}/o/{project.tenant_id}/projects/p/{project.id}/r/{root_id}"
                    f"?trace_id={root_id}")
        except Exception:   # проєкт ще не з'явився — посилання не критичне
            return None

    def _query_v1(self, root_id: str) -> list[dict]:
        import warnings
        with warnings.catch_warnings():   # list_runs позначено застарілим, але API v1 працює
            warnings.simplefilter("ignore")
            return [run_record(run) for run in self.client.list_runs(project_name=self.project, trace_id=root_id)]

    def _query_v2(self, root_id: str) -> list[dict]:
        from datetime import timedelta
        project = self.client.read_project(project_name=self.project)
        page = self.client.runs.query_v2(
            project_ids=[str(project.id)], trace_id=root_id, page_size=100,
            min_start_time=datetime.now(timezone.utc) - timedelta(days=2),
            selects=["ID", "NAME", "RUN_TYPE", "STATUS", "START_TIME", "END_TIME", "ERROR", "EXTRA", "INPUTS",
                     "OUTPUTS", "PARENT_RUN_IDS", "TRACE_ID", "DOTTED_ORDER", "PROMPT_TOKENS",
                     "COMPLETION_TOKENS", "TOTAL_TOKENS", "TOTAL_COST", "TAGS"])
        return [run_record(run) for run in page]

    def fetch_trace(self, root_id: str, wait_sec: float = 120.0, poll_sec: float = 4.0) -> tuple[list[dict], str]:
        """Усі записи (spans) трейсу з LangSmith. Інжест асинхронний, тож чекаємо, доки корінь
        завершиться, а кількість записів перестане рости. Повертає (записи, використаний API)."""
        self.flush()
        deadline = time.monotonic() + wait_sec
        previous, runs, api, errors = -1, [], "", []
        while True:
            for name, query in (("POST /runs/query", self._query_v1), ("POST /v2/runs/query", self._query_v2)):
                try:
                    runs, api = query(root_id), name
                    break
                except Exception as exc:   # API v1 може бути недоступне — тоді v2
                    errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:200]}")
            root = next((run for run in runs if run["id"] == root_id), None)
            if root is not None and root.get("end_time") and len(runs) == previous:
                return runs, api
            previous = len(runs)
            if time.monotonic() > deadline:
                if root is not None:
                    return runs, f"{api} (інжест міг ще тривати)"
                raise RuntimeError(f"трейс {root_id} не знайдено за {wait_sec:.0f} с; {errors[-2:]}")
            time.sleep(poll_sec)


TRACING = Tracing()


def run_record(run) -> dict:
    """Запис LangSmith (API v1 або v2) як словник з однаковими полями."""
    def get(name):
        value = getattr(run, name, None)
        return value.isoformat() if hasattr(value, "isoformat") else value

    parents = get("parent_run_ids") or []
    extra = get("extra") or {}
    start, end = getattr(run, "start_time", None), getattr(run, "end_time", None)
    return {"id": str(get("id")), "parent_run_id": str(get("parent_run_id") or (parents[-1] if parents else "")) or None,
            "trace_id": str(get("trace_id")), "dotted_order": get("dotted_order") or "", "name": get("name"),
            "run_type": get("run_type"), "status": get("status"), "start_time": get("start_time"),
            "end_time": get("end_time"),
            "latency_sec": round((end - start).total_seconds(), 2) if start and end else None,
            "prompt_tokens": get("prompt_tokens"), "completion_tokens": get("completion_tokens"),
            "total_tokens": get("total_tokens"),
            "total_cost": float(get("total_cost")) if get("total_cost") is not None else None,
            "error": get("error"), "tags": get("tags") or [],
            "metadata": (extra.get("metadata") or {}) if isinstance(extra, dict) else {},
            "inputs": get("inputs") or {}, "outputs": get("outputs") or {}}


def trace_fragment(runs: list[dict], root_id: str, framework: str, api: str, url: str | None,
                   limit: int = 80) -> dict:
    """Стислий JSON-фрагмент трейсу: дерево спанів, типи, токени, приклад виклику LLM."""
    def depth(run):
        return run["dotted_order"].count(".") if run["dotted_order"] else 0

    def compact(run, with_io: bool = False, io_limit: int = 600):
        item = {key: run[key] for key in ("id", "parent_run_id", "name", "run_type", "status", "start_time",
                                          "latency_sec", "prompt_tokens", "completion_tokens", "total_tokens",
                                          "error") if run.get(key) not in (None, "", [])}
        if with_io:
            item["inputs"] = shorten(json.dumps(run["inputs"], ensure_ascii=False, default=str), io_limit)
            item["outputs"] = shorten(json.dumps(run["outputs"], ensure_ascii=False, default=str), io_limit)
        return item

    ordered = sorted(runs, key=lambda run: run["dotted_order"] or run["start_time"] or "")
    root = next((run for run in runs if run["id"] == root_id), ordered[0] if ordered else {})
    llm_runs = [run for run in ordered if run["run_type"] == "llm"]
    types: dict[str, int] = {}
    for run in runs:
        types[run["run_type"]] = types.get(run["run_type"], 0) + 1
    return {"framework": framework, "project": TRACING.project if TRACING.enabled else None, "trace_id": root_id,
            "url": url, "api": api, "fetched_at": now_iso(), "run_count": len(runs), "run_types": types,
            "llm_tokens": {key: sum(run.get(key) or 0 for run in llm_runs)
                           for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "root": compact(root, with_io=True) if root else None,
            "spans": [{"depth": depth(run), **compact(run)} for run in ordered[:limit]],
            "spans_truncated": max(0, len(ordered) - limit),
            "llm_example": compact(llm_runs[0], with_io=True, io_limit=1200) if llm_runs else None}


PLUMBING_RE = re.compile(r"^(Runnable|PydanticOutputParser|JsonOutputParser)")   # службові вузли LangChain


def print_trace(fragment: dict, limit: int = 40) -> None:
    """Дерево спанів трейсу (як у UI LangSmith): відступ — вкладеність, тип, тривалість, токени.

    Службові вузли LangChain (RunnableSequence, парсери) у дереві приховано; у JSON-файлі вони є.
    """
    print(f"Трейс {fragment['trace_id']} · {fragment['run_count']} записів · типи {fragment['run_types']} · "
          f"токени LLM {fragment['llm_tokens']['prompt_tokens']} / {fragment['llm_tokens']['completion_tokens']} · "
          f"API {fragment['api']}")
    if fragment.get("url"):
        print(f"UI: {fragment['url']}")
    base = min((span["depth"] for span in fragment["spans"]), default=0)
    shown = [span for span in fragment["spans"] if not PLUMBING_RE.match(span["name"] or "")]
    for span in shown[:limit]:
        tokens = (f" · {span.get('prompt_tokens', 0)}/{span.get('completion_tokens', 0)} ток."
                  if span.get("prompt_tokens") or span.get("completion_tokens") else "")
        latency = f" · {span['latency_sec']} с" if span.get("latency_sec") is not None else ""
        error = " · ПОМИЛКА" if span.get("error") or span.get("status") == "error" else ""
        print(f"{'  ' * (span['depth'] - base)}{span['name']} [{span['run_type']}]{latency}{tokens}{error}")
    hidden = len(fragment["spans"]) - min(limit, len(shown)) + fragment.get("spans_truncated", 0)
    if hidden > 0:
        print(f"… ще {hidden} записів (зокрема службові вузли LangChain) — у JSON-файлі")


# ── Форматування ─────────────────────────────────────────────────────────────────────────────
def money(value: float) -> str:
    """Формат проєкту: 1 234 567.89."""
    return f"{value:,.2f}".replace(",", " ")


def group(number: int) -> str:
    return f"{number:,}".replace(",", " ")
