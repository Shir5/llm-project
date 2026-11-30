"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import code_type, find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

_NUMBER = r"(?<![\w-])(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?![\w-])"
_WITH_UNIT = re.compile(rf"({_NUMBER})\s*(руб|₽|шт)")

_SYSTEM = """Ты сервисный ассистент.
Сначала ищи в базе знаний: search_knowledge для точных вопросов, summarize_topic для обзорных.
Для цен и заказов используй ERP, номер детали возьми из поиска.
Склад — только Москва, Санкт-Петербург, Казань или Новосибирск.
Количество для заказа — только если пользователь назвал его в словах.
«Нет в ERP» и «остаток 0» — разные ситуации.
Если данных нет, напиши «в базе знаний не найдено» и не называй цену."""

_FIX = (
    "В ответе есть коды или числа, которых нет в вопросе и результатах инструментов. "
    "Исправь ответ, используй только проверенные данные."
)


def _digits(raw: str) -> str:
    return re.sub(r"\D", "", raw)


def _numbers_in_text(text: str) -> set[str]:
    return {_digits(m) for m in re.findall(_NUMBER, text)}


def _known_from_steps(steps: list[ToolStep]) -> tuple[set[str], set[str], str]:
    codes: set[str] = set()
    numbers: set[str] = set()
    chunks: list[str] = []
    for step in steps:
        if step.error is None and step.result:
            blob = json.dumps(step.result, ensure_ascii=False)
            chunks.append(blob)
            codes.update(find_codes(blob))
            numbers.update(_numbers_in_text(blob))
    return codes, numbers, "".join(chunks)


def _qty_in_question(question: str) -> int | None:
    for raw in re.findall(_NUMBER, question):
        d = _digits(raw)
        if d and int(d) > 0:
            return int(d)
    return None


def _answer_ok(text: str, question: str, steps: list[ToolStep]) -> bool:
    known_codes, known_numbers, tool_text = _known_from_steps(steps)
    allowed_codes = known_codes | set(find_codes(question))
    allowed_numbers = known_numbers | _numbers_in_text(question)
    tool_numbers = set(re.findall(r"\d+", tool_text))
    for code in find_codes(text):
        if code not in allowed_codes:
            return False
    for raw, _unit in _WITH_UNIT.findall(text):
        d = _digits(raw)
        if d not in allowed_numbers and d not in tool_numbers:
            return False
    return True


def _finalize_answer(
    answer: str, question: str, steps: list[ToolStep], llm: LLMClient, messages: list[dict]
) -> tuple[str, bool]:
    if _answer_ok(answer, question, steps):
        return answer, False
    fix = llm.chat(messages + [{"role": "user", "content": _FIX}])
    if _answer_ok(fix.content, question, steps):
        return fix.content, False
    return "В базе знаний не найдено.", True


def _part_allowed(part_id: str, question: str, steps: list[ToolStep]) -> bool:
    code = normalize_code(part_id)
    if code is None or code_type(code) != "Part":
        return False
    known_codes, _, _ = _known_from_steps(steps)
    return code in find_codes(question) or code in known_codes


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение»."""
    messages: list[dict] = [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": question},
    ]
    steps: list[ToolStep] = []
    call_cache: dict[str, dict] = {}
    sources: list[str] = []
    needs_confirmation = False
    pending_action: dict | None = None
    final_answer = ""
    refused = False

    while True:
        if len(steps) >= max_steps:
            final_answer = "Работа прервана: достигнут лимит шагов."
            break

        response = llm.chat(messages, tools=TOOL_SCHEMAS)
        messages.append(response.as_message())

        if not response.tool_calls:
            final_answer, refused = _finalize_answer(response.content, question, steps, llm, messages)
            break

        for call in response.tool_calls:
            if len(steps) >= max_steps:
                break

            if call.name not in tools:
                err = "неизвестный инструмент"
                steps.append(ToolStep(call.name, call.arguments, None, err))
                messages.append(tool_message(call, {"error": err}))
                continue

            if "_raw" in call.arguments:
                err = "некорректные аргументы"
                steps.append(ToolStep(call.name, call.arguments, None, err))
                messages.append(tool_message(call, {"error": err}))
                continue

            args = dict(call.arguments)

            if call.name == "create_service_order" and not confirm:
                pending_action = {
                    "tool": "create_service_order",
                    "args": {
                        "part_id": args.get("part_id", ""),
                        "warehouse": args.get("warehouse", ""),
                        "qty": int(args.get("qty", 0)),
                        "model": args.get("model", ""),
                    },
                }
                needs_confirmation = True
                err = "ожидание подтверждения"
                steps.append(ToolStep(call.name, args, None, err))
                messages.append(tool_message(call, {"error": err}))
                continue

            if call.name == "create_service_order" and confirm and _qty_in_question(question) is None:
                err = "количество не указано пользователем"
                steps.append(ToolStep(call.name, args, None, err))
                messages.append(tool_message(call, {"error": err}))
                continue

            if call.name in ("get_price", "check_stock", "create_service_order"):
                if not _part_allowed(args.get("part_id", ""), question, steps):
                    err = "сначала вызовите search_knowledge, чтобы узнать номер детали"
                    steps.append(ToolStep(call.name, args, None, err))
                    messages.append(tool_message(call, {"error": err}))
                    continue

            cache_key = json.dumps({"tool": call.name, "args": args}, sort_keys=True, ensure_ascii=False)
            if cache_key in call_cache:
                payload = call_cache[cache_key]
                err = payload.get("error")
                steps.append(ToolStep(call.name, args, payload, err))
                messages.append(tool_message(call, payload if not err else {"error": err}))
                if not err:
                    for src in payload.get("sources") or []:
                        if src not in sources:
                            sources.append(src)
                continue

            payload: dict = {}
            err: str | None = None
            attempts = 3 if call.name in ("check_stock", "get_price", "create_service_order") else 1
            for attempt in range(attempts):
                try:
                    payload = tools[call.name](**args)
                    err = payload.get("error")
                    break
                except ErpUnavailable as exc:
                    err = str(exc)
                    payload = {"error": err}
                    if attempt < attempts - 1:
                        continue
                    break

            call_cache[cache_key] = payload
            steps.append(ToolStep(call.name, args, payload, err))
            messages.append(tool_message(call, payload if not err else {"error": err}))
            if not err:
                for src in payload.get("sources") or []:
                    if src not in sources:
                        sources.append(src)

    if "не найдено" in final_answer.lower():
        refused = True

    return AgentResult(
        answer=final_answer,
        steps=steps,
        sources=sources,
        refused=refused,
        needs_confirmation=needs_confirmation,
        pending_action=pending_action,
    )
