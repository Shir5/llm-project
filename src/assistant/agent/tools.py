"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import code_type, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Поиск по базе знаний для точных вопросов о кодах, деталях и ошибках.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "Вопрос пользователя"}},
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_topic",
            "description": "Обзорный ответ по базе знаний для вопросов о тенденциях и статистике.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string", "description": "Вопрос пользователя"}},
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Остаток детали на складе.",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {"type": "string"},
                    "warehouse": {"type": "string", "enum": WAREHOUSES},
                },
                "required": ["part_id", "warehouse"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_price",
            "description": "Цена детали в рублях.",
            "parameters": {
                "type": "object",
                "properties": {"part_id": {"type": "string"}},
                "required": ["part_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_service_order",
            "description": "Создать заказ на деталь.",
            "parameters": {
                "type": "object",
                "properties": {
                    "model": {"type": "string"},
                    "part_id": {"type": "string"},
                    "qty": {"type": "integer"},
                    "warehouse": {"type": "string", "enum": WAREHOUSES},
                },
                "required": ["model", "part_id", "qty", "warehouse"],
            },
        },
    },
]


def _validate_part(part_id: str) -> str | None:
    code = normalize_code(part_id)
    if code is None or code_type(code) != "Part":
        return "неверный номер детали"
    return None


def _validate_warehouse(warehouse: str) -> str | None:
    if warehouse not in WAREHOUSES:
        return "неизвестный склад"
    return None


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь."""

    def search_knowledge(question: str) -> dict:
        answer = local_search(question, kb, llm)
        return {
            "answer": answer.text,
            "facts": answer.facts,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    def summarize_topic(question: str) -> dict:
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def check_stock(part_id: str, warehouse: str) -> dict:
        err = _validate_part(part_id) or _validate_warehouse(warehouse)
        if err:
            return {"error": err}
        code = normalize_code(part_id)
        try:
            return erp.get_stock(code, warehouse)  # type: ignore[arg-type]
        except ErpNotFound as exc:
            return {"error": str(exc)}

    def get_price(part_id: str) -> dict:
        err = _validate_part(part_id)
        if err:
            return {"error": err}
        code = normalize_code(part_id)
        try:
            return erp.get_price(code)  # type: ignore[arg-type]
        except ErpNotFound as exc:
            return {"error": str(exc)}

    def create_service_order(model: str, part_id: str, qty: int, warehouse: str) -> dict:
        err = _validate_part(part_id) or _validate_warehouse(warehouse)
        if err:
            return {"error": err}
        if qty <= 0:
            return {"error": "количество должно быть больше нуля"}
        code = normalize_code(part_id)
        try:
            return erp.create_order(code, warehouse, qty, model)  # type: ignore[arg-type]
        except ErpNotFound as exc:
            return {"error": str(exc)}
        except ErpRejected as exc:
            return {"error": str(exc)}

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }