"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import EXTRACTION_SCHEMA, Chunk, Entity, ExtractionResult, Relation

_EXTRACTION_PROMPT = """Извлеки из текста только явно указанные сущности и связи между ними.
Верни JSON по схеме: entities[{type, name}], relations[{subject_type, subject, type, object_type, object}].

Типы сущностей: ProductLine, Model, Component, Part, ErrorCode, Procedure, Supplier.

Направления связей (субъект → объект):
- BELONGS_TO: Model → ProductLine
- HAS_PART: Model → Part
- IS_A: Part → Component
- SUPPLIED_BY: Part → Supplier
- INDICATES: ErrorCode → Component
- FIXED_BY: ErrorCode → Procedure
- REPLACED_BY: Part → Part (старая деталь заменяется новой)
- FAILED: Model → Component

Пример: если в тексте «деталь P-1042 снята, вместо неё P-1042B», верни
entities: Part:P-1042, Part:P-1042B и связь P-1042 REPLACED_BY P-1042B.

Не выдумывай сущности и связи, которых нет в тексте."""


def _parse_response(content: str) -> dict | None:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    entities = data.get("entities")
    relations = data.get("relations")
    if not isinstance(entities, list) or not isinstance(relations, list):
        return None
    for item in entities:
        if not isinstance(item, dict) or "type" not in item or "name" not in item:
            return None
    for item in relations:
        if not isinstance(item, dict):
            return None
        for key in ("subject_type", "subject", "type", "object_type", "object"):
            if key not in item:
                return None
    return data


def _ask_llm(chunk: Chunk, llm: LLMClient) -> dict | None:
    messages = [
        {"role": "system", "content": _EXTRACTION_PROMPT},
        {"role": "user", "content": chunk.text},
    ]
    response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA)
    return _parse_response(response.content)


def _filter_extraction(data: dict, chunk: Chunk, vocab: dict[str, list[str]]) -> ExtractionResult:
    codes_in_chunk = set(find_codes(chunk.text))
    dropped = 0
    entity_map: dict[str, Entity] = {}

    for raw in data["entities"]:
        etype = raw["type"]
        canon = canonical_name(etype, raw["name"], vocab)
        if canon is None:
            dropped += 1
            continue
        if etype in CODE_TYPES:
            if canon not in codes_in_chunk:
                dropped += 1
                continue
        elif canon.lower() not in chunk.text.lower():
            dropped += 1
            continue
        entity = Entity(etype, canon)
        entity_map[entity.node_id] = entity

    relations: list[Relation] = []
    model_relations: list[Relation] = []
    for raw in data["relations"]:
        st = raw["subject_type"]
        ot = raw["object_type"]
        subj_canon = canonical_name(st, raw["subject"], vocab)
        obj_canon = canonical_name(ot, raw["object"], vocab)

        def endpoint_ok(etype: str, canon: str | None) -> bool:
            if canon is None:
                return False
            if etype in CODE_TYPES:
                return canon in codes_in_chunk
            return canon.lower() in chunk.text.lower()

        if not endpoint_ok(st, subj_canon) or not endpoint_ok(ot, obj_canon):
            dropped += 1
            continue

        subject = Entity(st, subj_canon)  # type: ignore[arg-type]
        obj = Entity(ot, obj_canon)  # type: ignore[arg-type]
        rel = Relation(subject, raw["type"], obj)
        if not rel.matches_schema():
            dropped += 1
            continue
        model_relations.append(rel)

    for rel in model_relations:
        for end in (rel.subject, rel.object):
            if end.node_id not in entity_map:
                entity_map[end.node_id] = end
        relations.append(rel)

    return ExtractionResult(
        chunk.chunk_id,
        chunk.doc_id,
        list(entity_map.values()),
        relations,
        dropped,
    )


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    vocab = vocabulary()
    data = _ask_llm(chunk, llm)
    if data is None:
        data = _ask_llm(chunk, llm)
    if data is None:
        return ExtractionResult(chunk.chunk_id, chunk.doc_id, [], [], 0)
    return _filter_extraction(data, chunk, vocab)