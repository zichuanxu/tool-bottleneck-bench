#!/usr/bin/env python3
"""Plan and run the output-cap campaign.

Specified by ``protocols/output-cap-campaign-2026-12-23.md``.  ``src/`` is used
unmodified: this file adds only what the October runner could not do, namely
per-response lengths, a thinking switch, a task subset, a full-menu arm and one
process that interleaves the caps of each condition.

  python experiments/output_cap_campaign.py smoke            # paid, about USD 1
  python experiments/output_cap_campaign.py freeze           # free
  python experiments/output_cap_campaign.py run [--slugs ..] # paid, resumable
  python experiments/output_cap_campaign.py status           # free

Credentials come from the environment or the untracked ``.env``; no value is
printed or written.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import sys
from http.client import HTTPException
import threading
import time
from typing import Any, Callable, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bottleneckbench.core.agnes import AgnesError, ModelRequest, ModelResponse  # noqa: E402
from bottleneckbench.core.schema import JSON, stable_hash  # noqa: E402
from bottleneckbench.design import CapacityCondition, Split, canonical_task_manifest, tasks_for_split  # noqa: E402
from bottleneckbench.experiments import _conditions, _source_hash  # noqa: E402
from bottleneckbench.providers import ChatCompletionsClient  # noqa: E402
from bottleneckbench.runtime import run_episode  # noqa: E402
from bottleneckbench.study_design import StudyRole  # noqa: E402

CAMPAIGN = "output-cap-1"
PROTOCOL = ROOT / "protocols/output-cap-campaign-2026-12-23.md"
PLAN_PATH = ROOT / "results/prospective-plans" / CAMPAIGN / "plan.json"
OUT_DIR = ROOT / "results/prospective-execution" / CAMPAIGN
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
API_KEY_ENV = "OPENROUTER_API_KEY"
HARNESS = "react-routed@openrouter"  # October's harness id, so the condition ids match

CEILING_USD = 80.0
SERVICE_ATTEMPTS = 3
PAUSES = (5.0, 30.0)  # seconds before the second and third attempt at an episode
FAILURES_IN_A_ROW = 20
REPEAT_SEED_STEP = 1_000_003
WORKERS = 16
TIMEOUT_SECONDS = 900.0
TRANSPORT_RETRIES = 5


@dataclass(frozen=True)
class Arm:
    name: str
    cap: int
    thinking: bool = True
    narrow: bool = True
    max_total_tokens: int = 128_000
    menus: tuple[int, ...] = (8, 128)


ARMS: dict[str, Arm] = {a.name: a for a in (
    Arm("cap1024", 1024),
    Arm("cap4096", 4096),
    Arm("cap16384", 16384),
    Arm("off1024", 1024, thinking=False),
    Arm("full16384", 16384, narrow=False, max_total_tokens=400_000, menus=(128,)),
)}
CAP_ARMS = ("cap1024", "cap4096", "cap16384")


@dataclass(frozen=True)
class Model:
    slug: str
    model: str
    route: str
    accepted: tuple[str, ...]
    price_in: float
    price_out: float
    group: str
    repeats: int = 2
    extra_arms: tuple[str, ...] = ()
    omit_temperature: bool = False
    omit_seed: bool = False

    @property
    def arms(self) -> tuple[str, ...]:
        return CAP_ARMS + self.extra_arms

    def to_json(self) -> JSON:
        return {**self.__dict__, "accepted": list(self.accepted), "extra_arms": list(self.extra_arms)}


def _m(slug: str, model: str, canonical: str, route: str, price_in: float, price_out: float, group: str,
       **kwargs: Any) -> Model:
    return Model(slug, model, route, (model, canonical), price_in, price_out, group, **kwargs)


MODELS: dict[str, Model] = {m.slug: m for m in (
    _m("deepseek-v41-flash-1214", "deepseek/deepseek-v4.1-flash-1214", "deepseek/deepseek-v4.1-flash-20261214",
       "deepinfra/fp8", 0.098, 0.294, "new", extra_arms=("off1024", "full16384")),
    _m("mistral-5-flash", "mistralai/mistral-5-flash", "mistralai/mistral-5-flash-20261217",
       "mistral/zdr", 0.105, 0.300, "new", extra_arms=("full16384",), omit_temperature=True),
    _m("qwen4-35b", "qwen/qwen4-35b-a3b", "qwen/qwen4-35b-a3b-20261203",
       "io-net/fp8", 0.045, 0.268, "new", extra_arms=("off1024", "full16384")),
    _m("hy4-flash", "tencent/hy4-flash", "tencent/hy4-flash-20261116",
       "deepinfra/fp8", 0.070, 0.281, "new", extra_arms=("off1024", "full16384")),
    _m("muse-ember-11", "meta/muse-ember-1.1", "meta/muse-ember-1.1-20261208",
       "meta", 0.070, 0.350, "new", omit_seed=True),
    _m("minimax-m31-flash", "minimax/minimax-m3.1-flash", "minimax/minimax-m3.1-flash-20261019",
       "parasail/fp8", 0.150, 0.600, "new"),
    _m("nemotron-35-super", "nvidia/nemotron-3.5-super-vl", "nvidia/nemotron-3.5-super-vl-20261015",
       "crusoe/bf16", 0.100, 0.400, "new", extra_arms=("off1024",)),
    _m("gpt-61-terra", "openai/gpt-6.1-terra", "openai/gpt-6.1-terra-20261026",
       "openai/flex", 0.500, 2.500, "stronger", repeats=1, omit_temperature=True),
    _m("gemini-helium", "google/gemini-helium", "google/gemini-helium-20261218",
       "google-ai-studio/flex", 0.750, 3.750, "stronger", repeats=1),
    # The two October models keep October's route and parameter omissions.
    _m("gemini-38-flash", "google/gemini-3.8-flash", "google/gemini-3.8-flash-20260902",
       "google-ai-studio", 0.750, 3.750, "october", omit_seed=True),
    _m("gpt-6-luna", "openai/gpt-6-luna", "openai/gpt-6-luna-20260922",
       "openai", 0.100, 0.500, "october", omit_temperature=True, omit_seed=True),
)}


# --------------------------------------------------------------------------- jobs

@dataclass(frozen=True)
class Job:
    slug: str
    arm: str
    repeat: int
    condition: CapacityCondition

    @property
    def job_id(self) -> str:
        return stable_hash({"condition_id": self.condition.condition_id, "arm": self.arm, "repeat": self.repeat})


def conditions_for(model: Model) -> tuple[CapacityCondition, ...]:
    chosen = tuple(c for c in _conditions(Split.MAIN, model.model, HARNESS, StudyRole.PRIMARY)
                   if c.visible_tools in (8, 128) and c.workflow.value in ("low", "high")
                   and c.representation.value == "raw")
    if len(chosen) != 144:
        raise AssertionError(f"{model.slug}: expected 144 conditions, found {len(chosen)}")
    return chosen


def jobs_for(model: Model) -> list[Job]:
    """Repeat by repeat; within a repeat, all arms of a condition are adjacent in a hashed order."""
    jobs: list[Job] = []
    conditions = conditions_for(model)
    for repeat in range(1, model.repeats + 1):
        for condition in conditions:
            arms = [a for a in model.arms if condition.visible_tools in ARMS[a].menus]
            arms.sort(key=lambda a: stable_hash({"order": CAMPAIGN, "arm": a, "repeat": repeat,
                                                 "condition_id": condition.condition_id}))
            jobs.extend(Job(model.slug, arm, repeat, condition) for arm in arms)
    if len({j.job_id for j in jobs}) != len(jobs):
        raise AssertionError(f"{model.slug}: duplicate jobs")
    return jobs


def smoke_jobs(model: Model) -> list[Job]:
    """One short 8-tool task and two long 128-tool tasks per arm, taken from the plan order."""
    conditions = conditions_for(model)
    small = [c for c in conditions if c.visible_tools == 8 and c.workflow.value == "low"][:1]
    large = [c for c in conditions if c.visible_tools == 128 and c.workflow.value == "high"][:2]
    return [Job(model.slug, arm, 1, c) for arm in model.arms if arm != "cap4096"
            for c in small + large if c.visible_tools in ARMS[arm].menus]


# --------------------------------------------------------------------------- client

@dataclass(frozen=True)
class _Request(ModelRequest):
    """A model request that can also switch thinking off."""

    thinking: bool = True

    def to_json(self) -> JSON:
        payload = ModelRequest.to_json(self)
        if not self.thinking:
            payload["reasoning"] = {"enabled": False}
        return payload


def _integer(value: object) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def read_body(body: str, price_in: float, price_out: float) -> dict[str, Any]:
    """Everything this campaign records about one HTTP response."""
    try:
        payload = json.loads(body) if body else {}
    except json.JSONDecodeError:
        payload = None
    if not isinstance(payload, dict):
        payload = {"error": "unreadable body"}
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
    prompt_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    choices = payload.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    thinking = message.get("reasoning") or message.get("reasoning_content") or ""
    if not thinking and isinstance(message.get("reasoning_details"), list):
        thinking = "\n".join(str(d.get("text") or d.get("summary") or "") for d in message["reasoning_details"]
                             if isinstance(d, dict)).strip()
    calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
    prompt, output = _integer(usage.get("prompt_tokens")) or 0, _integer(usage.get("completion_tokens")) or 0
    listed = (prompt * price_in + output * price_out) / 1e6
    reported = usage.get("cost")
    reported = float(reported) if isinstance(reported, (int, float)) and not isinstance(reported, bool) else None
    return {
        "record": {
            "prompt_tokens": prompt,
            "output_tokens": output,
            "thinking_tokens": _integer(details.get("reasoning_tokens")),
            "cached_prompt_tokens": _integer(prompt_details.get("cached_tokens")),
            "finish_reason": choice.get("finish_reason"),
            "native_finish_reason": choice.get("native_finish_reason"),
            "usd": reported if reported is not None else listed,
            "usd_reported": reported is not None,
            "usd_listed": listed,
            "served_model": payload.get("model"),
            "provider": payload.get("provider"),
            "tool_calls": len(calls),
            "thinking_characters": len(str(thinking)),
        },
        "thinking": str(thinking),
        "content": str(message.get("content") or ""),
        "tool_calls": calls,
        "error": payload.get("error") or choice.get("error"),
    }


class Halt(RuntimeError):
    """Stop work without giving the episode an outcome."""


class _Body:
    """A response whose whole body must arrive before a deadline; a dropped connection reads as an OSError."""

    def __init__(self, response: Any, deadline: float) -> None:
        self._response, self._deadline = response, deadline
        self.headers, self.status = response.headers, response.status

    def __enter__(self) -> "_Body":
        return self

    def __exit__(self, *_: object) -> None:
        self._response.close()

    def read(self) -> bytes:
        parts = []
        try:
            while part := self._response.read1(65536):
                parts.append(part)
                if time.monotonic() > self._deadline:
                    raise TimeoutError("response body")
            if self._response.length:  # read1 reports a short body as an ordinary end
                raise ConnectionResetError("response body")
        except HTTPException as exc:
            raise ConnectionResetError("response body") from exc
        return b"".join(parts)


class _Http(ChatCompletionsClient):
    def _open(self, request: Any) -> _Body:
        deadline = time.monotonic() + self.timeout_seconds
        try:
            return _Body(super()._open(request), deadline)
        except HTTPException as exc:  # an unreadable status line: the request was sent, so retry and charge it
            raise ConnectionResetError("status line") from exc


def reported_cut(response: Mapping[str, Any]) -> bool:
    """Whether the router or the provider behind it says this reply stopped at the output cap."""
    native = str(response.get("native_finish_reason") or "").lower()
    return response.get("finish_reason") == "length" or native in {"length", "max_tokens", "max_output_tokens"}


class RecordingClient:
    """The released transport plus a per-response record; one episode per thread at a time."""

    def __init__(self, model: Model, api_key: str, budget: "Budget", **overrides: Any) -> None:
        self.model = model
        self._local = threading.local()
        self.budget = budget
        settings: dict[str, Any] = {
            "endpoint": ENDPOINT, "api_key": api_key, "timeout_seconds": TIMEOUT_SECONDS,
            "max_retries": TRANSPORT_RETRIES, "minimum_request_interval_seconds": 0.05,
            "provider_only": (model.route,), "provider_allow_fallbacks": False,
            "provider_data_collection": "deny", "provider_require_parameters": True,
            "accepted_response_models": model.accepted, "omit_temperature": model.omit_temperature,
            "omit_seed": model.omit_seed, "omit_parallel_tool_calls": True, "require_usage": True,
            "response_observer": self._observe, "before_attempt": self._before_attempt,
        }
        self.http = _Http(**{**settings, **overrides})

    def begin(self, arm: Arm) -> None:
        self._local.arm = arm
        self._local.responses = []
        self._local.texts = []
        self._local.discarded = []
        self._local.pending = []
        self._local.hold = 0.0

    def collected(self) -> tuple[list[dict], list[dict], list[dict]]:
        return self._local.responses, self._local.texts, self._local.discarded

    def _before_attempt(self) -> None:
        """Every HTTP attempt holds its worst-case cost, so the ceiling binds inside an episode too."""
        self._drop_hold()
        self.budget.hold(self._local.worst)
        self._local.hold = self._local.worst
        self._local.sent_at = time.perf_counter()

    def _drop_hold(self) -> None:
        self.budget.drop(self._local.hold)
        self._local.hold = 0.0

    def _observe(self, event: Mapping[str, object]) -> None:
        read = read_body(str(event.get("response_body") or ""), self.model.price_in, self.model.price_out)
        record = read["record"]
        record["http_status"] = event.get("http_status")
        record["seconds"] = round(time.perf_counter() - self._local.sent_at, 3)
        if event.get("transport_error"):
            record["transport_error"] = event["transport_error"]
            if event["transport_error"] != "URLError":  # sent but unanswered, so perhaps billed: charge the worst case
                record["usd"], record["usd_reported"] = self._local.worst, False
        self._local.pending.append(read)
        if record["usd"]:
            self.budget.spend(self.model.slug, float(record["usd"]))
        self._drop_hold()

    def complete(self, request: ModelRequest) -> ModelResponse:
        local = self._local
        local.pending = []
        size = len(json.dumps([request.messages, request.tools], ensure_ascii=False).encode("utf-8", "replace"))
        # Two bytes per token is a safe upper bound for this English JSON.
        local.worst = (size / 2 * self.model.price_in + request.max_tokens * self.model.price_out) / 1e6
        accepted = False
        try:
            response = self.http.complete(_Request(
                model=request.model, messages=request.messages, tools=request.tools,
                temperature=request.temperature, max_tokens=request.max_tokens, seed=request.seed,
                tool_choice=request.tool_choice, thinking=local.arm.thinking))
            accepted = True
            return response
        except (AgnesError, Halt):
            raise
        except Exception as exc:  # the message may quote a header, so only the type is kept
            raise AgnesError(f"client failure: {type(exc).__name__}") from None
        finally:
            self._drop_hold()
            kept = local.pending.pop() if accepted else None
            for read in local.pending:
                local.discarded.append({**read["record"], "error": str(read["error"])[:300] if read["error"] else None})
            if kept is not None:
                index = len(local.responses)
                local.responses.append({**kept["record"], "index": index, "menu": len(request.tools)})
                local.texts.append({"index": index, "thinking": kept["thinking"], "content": kept["content"],
                                    "tool_calls": kept["tool_calls"]})


# --------------------------------------------------------------------------- money and storage

class Budget:
    """Meters every HTTP attempt.  Money spent plus money held by running requests never passes the ceiling."""

    def __init__(self, ceiling: float, log: Path) -> None:
        self.ceiling, self.log = ceiling, log
        self._lock = threading.RLock()
        self.by_slug: dict[str, float] = defaultdict(float)
        self._episodes = 0.0  # typical cost still expected from running episodes
        self._requests = 0.0  # worst case of requests in flight
        self.closed = ""
        log.parent.mkdir(parents=True, exist_ok=True)
        close_last_line(log)
        for entry in read_jsonl(log):
            self.by_slug[entry["slug"]] += float(entry["usd"])

    @property
    def spent(self) -> float:
        with self._lock:
            return sum(self.by_slug.values())

    def close(self, reason: str) -> None:
        self.closed = self.closed or reason

    def spend(self, slug: str, usd: float) -> None:
        with self._lock:
            self.by_slug[slug] += usd
            try:
                with self.log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"slug": slug, "usd": usd, "at": round(time.time(), 1)}) + "\n")
            except OSError as exc:  # never keep paying without a record
                self.close(f"the spend log cannot be written ({type(exc).__name__})")
                raise Halt(self.closed) from None

    def hold(self, usd: float) -> None:
        with self._lock:
            if self.closed:
                raise Halt(self.closed)
            if self.spent + self._requests + usd > self.ceiling:
                self.close("spending ceiling")
                raise Halt(self.closed)
            self._requests += usd

    def drop(self, usd: float) -> None:
        with self._lock:
            self._requests -= usd

    def start_episode(self, usd: float) -> bool | None:
        """True to start, None to wait for running episodes, False when the money is really gone."""
        with self._lock:
            if self.closed or self.spent + usd > self.ceiling:
                return False
            if self.spent + self._episodes + usd > self.ceiling:
                return None
            self._episodes += usd
            return True

    def end_episode(self, usd: float) -> None:
        with self._lock:
            self._episodes -= usd


def reservation(model: Model, arm: Arm) -> float:
    """A generous typical episode, used only to decide whether to start one; requests hold their own worst case."""
    prompt = 150_000 if not arm.narrow else 45_000
    return (2 * arm.cap * model.price_out + prompt * model.price_in) / 1e6


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def close_last_line(path: Path) -> None:
    """End a line that a crash cut short, so the next one starts clean."""
    if path.exists() and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n")


class Sink:
    """Append-only files for one model; a single process writes them."""

    def __init__(self, folder: Path, slug: str) -> None:
        self.rows_path = folder / "episodes" / f"{slug}.jsonl"
        self.failures_path = folder / "service-failures" / f"{slug}.jsonl"
        self.texts_path = folder / "trajectories" / f"{slug}.jsonl"  # git-ignored by the repository
        self._lock = threading.Lock()
        for path in (self.rows_path, self.failures_path, self.texts_path):
            path.parent.mkdir(parents=True, exist_ok=True)
            close_last_line(path)

    def append(self, path: Path, row: Mapping[str, object]) -> None:
        line = json.dumps(row, sort_keys=True) + "\n"
        with self._lock, path.open("a", encoding="utf-8") as handle:
            handle.write(line)


# --------------------------------------------------------------------------- execution

NOT_THE_EPISODE = (401, 402, 403, 404)  # account or route errors say nothing about the episode


def error_code(error: str) -> int | None:
    """The status in ``provider HTTP 402: ..`` or ``provider response error 402: ..``."""
    for marker in ("provider HTTP ", "provider response error "):
        if marker in error:
            digits = error.split(marker, 1)[1][:3]
            return int(digits) if digits.isdigit() else None
    return None


class Runner:
    def __init__(self, folder: Path, plan_hash: str, budget: Budget, api_key: str,
                 client_factory: Callable[[Model], Any] | None = None, pauses: tuple[float, ...] = PAUSES) -> None:
        self.folder, self.plan_hash, self.budget, self.pauses = folder, plan_hash, budget, pauses
        self.tasks = {t.task_id: t for t in tasks_for_split(Split.MAIN)}
        self.stop = threading.Event()
        self.reasons: dict[str, str] = {}
        self.progress: dict[str, Counter] = defaultdict(Counter)
        self._factory = client_factory or (lambda model: RecordingClient(model, api_key, budget))

    def run_model(self, model: Model, jobs: Iterable[Job], workers: int = WORKERS) -> None:
        jobs = list(jobs)
        sink = Sink(self.folder, model.slug)
        known = {j.job_id for j in jobs}
        done: set[str] = set()
        for row in read_jsonl(sink.rows_path):
            if row["plan_hash"] != self.plan_hash:
                raise Halt(f"{model.slug}: existing rows belong to another plan")
            done.add(row["job_id"])
        attempts = Counter(r["job_id"] for r in read_jsonl(sink.failures_path)
                           if r["plan_hash"] == self.plan_hash and r["counted"])
        client = self._factory(model)
        count = self.progress[model.slug]
        count["planned"], count["done"] = len(jobs), len(done & known)
        in_a_row = 0
        halted = threading.Event()
        lock = threading.Lock()

        def work(job: Job) -> None:
            nonlocal in_a_row
            typical = reservation(model, ARMS[job.arm])
            while attempts[job.job_id] < SERVICE_ATTEMPTS:
                if self.stop.is_set() or halted.is_set():
                    return
                started = self.budget.start_episode(typical)
                if started is None:
                    self.stop.wait(1.0)
                    continue
                if not started:
                    self.reasons[model.slug] = self.budget.closed or "spending ceiling"
                    halted.set()
                    return
                try:
                    episode, extra, texts = self._episode(client, job)
                finally:
                    self.budget.end_episode(typical)
                base = {"job_id": job.job_id, "slug": model.slug, "arm": job.arm, "repeat": job.repeat,
                        "plan_hash": self.plan_hash, **extra}
                if episode is not None and episode["status"] != "provider_failure":
                    sink.append(sink.texts_path, {"job_id": job.job_id, "slug": model.slug, "arm": job.arm,
                                                  "repeat": job.repeat, "responses": texts})
                    sink.append(sink.rows_path, {**episode, **base})
                    with lock:
                        in_a_row = 0
                        count["done"] += 1
                    return
                error = (f"halted: {self.budget.closed}" if episode is None else
                         next((str(e) for e in episode["errors"] if str(e).startswith("provider_failure:")), ""))
                code = error_code(error)
                counted = episode is not None and code not in NOT_THE_EPISODE
                with lock:
                    attempts[job.job_id] += int(counted)
                    in_a_row += 1
                    count["service_failures"] += 1
                    attempt, streak = attempts[job.job_id], in_a_row
                sink.append(sink.failures_path, {**base, "attempt": attempt, "counted": counted, "error": error,
                                                 "condition_id": job.condition.condition_id})
                if code == 402:
                    self.budget.close("the account has run out of credits")
                    self.stop.set()
                if not counted or streak >= FAILURES_IN_A_ROW:
                    self.reasons[model.slug] = f"stopped after: {error[:200]}"
                    halted.set()
                    return
                if attempt < SERVICE_ATTEMPTS and self.pauses:
                    self.stop.wait(self.pauses[min(attempt, len(self.pauses)) - 1])

        pending = [j for j in jobs if j.job_id not in done]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(work, job) for job in pending]
            for future in futures:
                try:
                    future.result()
                except Exception as exc:  # a programming or disk error stops this model and is reported
                    halted.set()
                    self.reasons[model.slug] = f"unexpected {type(exc).__name__}; no result was written for that episode"

    def _episode(self, client: Any, job: Job) -> tuple[dict | None, dict, list[dict]]:
        """One fresh episode; None in place of the episode when the budget stopped it half way."""
        arm = ARMS[job.arm]
        client.begin(arm)
        started = time.time()
        try:
            episode = run_episode(
                job.condition, self.tasks[job.condition.task_id], client,
                inference_seed=job.condition.seed + (job.repeat - 1) * REPEAT_SEED_STEP,
                max_turns=None, max_tool_calls=None, tool_call_slack=2, turn_slack=2,
                max_total_tokens=arm.max_total_tokens, max_completion_tokens=arm.cap,
                dynamic_shortlist=arm.narrow, early_stop_infeasible=True).to_json()
            episode.pop("menu", None)  # 128 names per row, reproducible from the condition
        except Halt:
            episode = None
        responses, texts, discarded = client.collected()
        return episode, {"cap": arm.cap, "responses": responses, "discarded_responses": discarded,
                         "started_at": round(started, 1), "ended_at": round(time.time(), 1)}, texts


# --------------------------------------------------------------------------- plan

def plan_payload(models: Mapping[str, Model] = MODELS) -> JSON:
    return {
        "schema": "bottleneckbench-output-cap-plan-v1",
        "campaign": CAMPAIGN,
        "protocol": str(PROTOCOL.relative_to(ROOT)),
        "protocol_hash": stable_hash(PROTOCOL.read_text(encoding="utf-8")),
        "source_hash": _source_hash(),
        "package_hash": stable_hash({str(p.relative_to(ROOT)): p.read_text(encoding="utf-8")
                                     for p in sorted((ROOT / "src/bottleneckbench").rglob("*.py"))}),
        "runner_hash": stable_hash(Path(__file__).read_text(encoding="utf-8")),
        "task_manifest_hash": stable_hash(json.loads(canonical_task_manifest(Split.MAIN))),
        "ceiling_usd": CEILING_USD,
        "arms": {name: {**arm.__dict__, "menus": list(arm.menus)} for name, arm in ARMS.items()},
        "models": [m.to_json() for m in models.values()],
        "episodes": {m.slug: dict(Counter(j.arm for j in jobs_for(m))) for m in models.values()},
        "job_order_hash": stable_hash([j.job_id for m in models.values() for j in jobs_for(m)]),
    }


def load_checked_plan() -> str:
    if not PLAN_PATH.exists():
        raise SystemExit("no frozen plan; run the freeze command first")
    stored = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    plan_hash = stored.pop("plan_hash")
    if stable_hash(stored) != plan_hash:
        raise SystemExit("the frozen plan was edited")
    live = plan_payload()
    changed = [k for k in live if live[k] != stored.get(k)]
    if changed:
        raise SystemExit(f"code or protocol differs from the frozen plan: {', '.join(changed)}")
    return plan_hash


def freeze() -> int:
    if PLAN_PATH.exists():
        raise SystemExit(f"{PLAN_PATH.relative_to(ROOT)} is already frozen; a change needs a new campaign")
    payload = plan_payload()
    PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    PLAN_PATH.write_text(json.dumps({**payload, "plan_hash": stable_hash(payload)}, indent=1, sort_keys=True) + "\n")
    total = sum(sum(v.values()) for v in payload["episodes"].values())
    print(f"frozen {PLAN_PATH.relative_to(ROOT)}: {len(payload['models'])} models, {total} episodes")
    return 0


# --------------------------------------------------------------------------- commands

def api_key() -> str:
    value = os.environ.get(API_KEY_ENV)
    dotenv = ROOT / ".env"
    if not value and dotenv.exists():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            name, _, rest = line.strip().removeprefix("export ").partition("=")
            if name.strip() == API_KEY_ENV:
                value = rest.strip().strip('"').strip("'")
    value = (value or "").strip()
    if not value or not value.isprintable():
        raise SystemExit(f"{API_KEY_ENV} is missing or malformed in the environment or .env")
    return value


def take_lock(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / ".campaign.lock"
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        pid = lock.read_text().strip()
        try:
            os.kill(int(pid), 0)
        except (ValueError, ProcessLookupError):
            lock.unlink()
            return take_lock(folder)
        except PermissionError:
            pass
        raise SystemExit(f"another runner (pid {pid}) holds {lock}")
    with os.fdopen(handle, "w") as stream:
        stream.write(str(os.getpid()))
    return lock


def say(text: str) -> None:
    try:
        print(text, flush=True)
    except OSError:  # a closed terminal must not end the run
        pass


def smoke_place(slug: str) -> tuple[Path, str]:
    """A smoke test belongs to one route, one set of arms and one version of this file."""
    digest = stable_hash({"smoke": CAMPAIGN, "model": MODELS[slug].to_json(),
                          "runner": Path(__file__).read_text(encoding="utf-8")})
    return OUT_DIR / "smoke" / f"{slug}-{digest[:8]}", digest


def execute(jobs: Mapping[str, list[Job]], places: Mapping[str, tuple[Path, str]], workers: int) -> int:
    key = api_key()
    lock = take_lock(OUT_DIR)
    budget = Budget(CEILING_USD, OUT_DIR / "spend.jsonl")  # smoke and main share one meter
    runners = {slug: Runner(*places[slug], budget, key) for slug in jobs}
    stop = threading.Event()
    for slug, runner in runners.items():
        runner.stop = stop
        runner.progress[slug]["planned"] = len(jobs[slug])  # the status line reads this while workers write
    threads = [threading.Thread(target=_guard, args=(runners[slug], MODELS[slug], js, workers), name=slug)
               for slug, js in jobs.items()]
    try:
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        say(f"{time.strftime('%H:%M:%S')} start: {sum(map(len, jobs.values()))} episodes, "
            f"already spent ${budget.spent:.2f} of ${CEILING_USD:.0f}")
        for thread in threads:
            thread.start()
        last = 0.0
        while any(t.is_alive() for t in threads):
            time.sleep(1)
            if time.time() - last > 60:
                last = time.time()
                say(_line(runners, budget))
    finally:  # whatever ended the loop, no worker may outlive the lock
        stop.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join()
        lock.unlink(missing_ok=True)
    say(_line(runners, budget))
    for slug, runner in runners.items():
        for reason in runner.reasons.values():
            say(f"  STOPPED {slug}: {reason}")
    complete = all(runners[s].progress[s]["done"] == runners[s].progress[s]["planned"] for s in jobs)
    say("finished: every planned episode has a result" if complete else "finished with episodes missing")
    return 0 if complete else 3


def _guard(runner: Runner, model: Model, jobs: list[Job], workers: int) -> None:
    try:
        runner.run_model(model, jobs, workers)
    except Halt as exc:
        runner.reasons[model.slug] = str(exc)
    except BaseException as exc:
        runner.reasons[model.slug] = f"unexpected {type(exc).__name__}"


def _line(runners: Mapping[str, Runner], budget: Budget) -> str:
    counts = {slug: runner.progress[slug] for slug, runner in runners.items()}
    parts = [f"{slug} {c['done']}/{c['planned']}" + (f" (fail {c['service_failures']})" if c["service_failures"] else "")
             for slug, c in sorted(counts.items())]
    return f"{time.strftime('%H:%M:%S')} ${budget.spent:.2f} | " + ", ".join(parts)


LAST = "gemini-helium"  # protocol section 0: started after the others, dropped first


def unfinished(slugs: Iterable[str], plan_hash: str) -> list[str]:
    """Models with episodes that have neither a result nor three failed attempts."""
    left = []
    for slug in slugs:
        done = {r["job_id"] for r in read_jsonl(OUT_DIR / "episodes" / f"{slug}.jsonl") if r["plan_hash"] == plan_hash}
        tries = Counter(r["job_id"] for r in read_jsonl(OUT_DIR / "service-failures" / f"{slug}.jsonl")
                        if r["plan_hash"] == plan_hash and r["counted"])
        if any(j.job_id not in done and tries[j.job_id] < SERVICE_ATTEMPTS for j in jobs_for(MODELS[slug])):
            left.append(slug)
    return left


def smoke_report(slugs: Iterable[str]) -> int:
    """Transport checks only; success is not reported here on purpose."""
    bad = 0
    for slug in slugs:
        folder, _ = smoke_place(slug)
        rows = read_jsonl(folder / "episodes" / f"{slug}.jsonl")
        failures = read_jsonl(folder / "service-failures" / f"{slug}.jsonl")
        responses = [(row, r) for row in rows for r in row["responses"]]
        over = [r["output_tokens"] for row, r in responses if r["output_tokens"] > 1.05 * row["cap"]]
        unreported = [r for row, r in responses if r["output_tokens"] >= row["cap"] and not reported_cut(r)]
        off = [r for row, r in responses if row["arm"] == "off1024"]
        thinking_on = [r for r in off if (r["thinking_tokens"] or 0) > 0 or r["thinking_characters"] > 0]
        default = [r for row, r in responses if row["arm"] != "off1024"]
        problems = []
        expected = len(smoke_jobs(MODELS[slug]))
        if len(rows) < expected:
            problems.append(f"{expected - len(rows)} episodes missing: "
                            f"{(failures[-1]['error'] if failures else 'no failure recorded')[:160]}")
        if over:
            problems.append(f"cap exceeded: {over}")
        if unreported:
            problems.append(f"{len(unreported)} cut-offs that neither finish reason reports")
        if thinking_on:
            problems.append(f"thinking still on in {len(thinking_on)} of {len(off)} responses")
        if off and all(r["thinking_tokens"] is None for r in off):
            problems.append("thinking off cannot be confirmed: the route reports no thinking tokens")
        if failures:
            problems.append(f"{len(failures)} service failures, last: {failures[-1]['error'][:160]}")
        if not any(r["tool_calls"] for _, r in responses):
            problems.append("no tool call")
        if not all(r["usd_reported"] for _, r in responses):
            problems.append("cost not reported by the provider")
        usd = sum(r["usd"] for _, r in responses)
        listed = sum(r["usd_listed"] for _, r in responses)
        print(f"{'OK  ' if not problems else 'FAIL'} {slug:24s} episodes {len(rows)}/{expected} "
              f"cut off {sum(r['finish_reason'] == 'length' for _, r in responses)} "
              f"longest {max((r['output_tokens'] for _, r in responses), default=0)} "
              f"${usd:.4f} (list ${listed:.4f}) "
              f"readable thinking {sum(r['thinking_characters'] > 0 for r in default)}/{len(default)} "
              f"thinking tokens reported {sum(r['thinking_tokens'] is not None for r in default)}/{len(default)} "
              f"served {sorted({str(r['served_model']) for _, r in responses})} by {sorted({str(r['provider']) for _, r in responses})}")
        for problem in problems:
            print(f"       {problem}")
        bad += bool(problems)
    return 1 if bad else 0


def status() -> int:
    budget = Budget(CEILING_USD, OUT_DIR / "spend.jsonl")
    for slug, model in MODELS.items():
        planned = Counter(j.arm for j in jobs_for(model))
        rows = Counter(r["arm"] for r in read_jsonl(OUT_DIR / "episodes" / f"{slug}.jsonl"))
        failures = len(read_jsonl(OUT_DIR / "service-failures" / f"{slug}.jsonl"))
        print(f"{slug:24s} " + "  ".join(f"{a} {rows[a]}/{planned[a]}" for a in model.arms)
              + f"  failures {failures}  ${budget.by_slug[slug]:.2f}")
    print(f"spent ${budget.spent:.2f} of ${CEILING_USD:.0f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("smoke", "freeze", "run", "status"))
    parser.add_argument("--slugs", nargs="*", choices=list(MODELS), default=None)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--given-up", nargs="*", choices=list(MODELS), default=[],
                        help="models reported as not run or incomplete; they no longer hold back the last model")
    args = parser.parse_args()
    slugs = args.slugs or list(MODELS)
    if args.command == "freeze":
        return freeze()
    if args.command == "status":
        return status()
    if args.command == "smoke":
        execute({s: smoke_jobs(MODELS[s]) for s in slugs}, {s: smoke_place(s) for s in slugs}, args.workers)
        return smoke_report(slugs)
    plan_hash = load_checked_plan()
    if args.slugs is None:
        slugs.remove(LAST)
    if LAST in slugs:
        waiting = unfinished([s for s in MODELS if s != LAST and s not in args.given_up], plan_hash)
        if waiting:
            raise SystemExit(f"{LAST} starts last; still unfinished: {', '.join(waiting)}")
    return execute({s: jobs_for(MODELS[s]) for s in slugs}, {s: (OUT_DIR, plan_hash) for s in slugs}, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
