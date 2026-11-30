"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import json

import networkx as nx

from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

_REFUSAL = "в базе знаний не найдено"


def _code_node(graph: nx.DiGraph, code: str) -> str | None:
    nid = f"{code_type(code)}:{code}"
    return nid if nid in graph else None


def _format_fact(graph: nx.DiGraph, src: str, tgt: str, rtype: str) -> str:
    sname = graph.nodes[src]["name"]
    tname = graph.nodes[tgt]["name"]
    return f"{sname} -{rtype}-> {tname}"


def _add_directed_edge(graph: nx.DiGraph, u: str, v: str, collected: dict[tuple[str, str], dict]) -> None:
    if graph.has_edge(u, v):
        collected[(u, v)] = graph.edges[u, v]
    elif graph.has_edge(v, u):
        collected[(v, u)] = graph.edges[v, u]


def _replaced_by_chain(graph: nx.DiGraph, part: str) -> list[tuple[str, str, dict]]:
    chain: list[tuple[str, str, dict]] = []
    current = part
    seen: set[str] = {part}
    while True:
        next_parts = [
            tgt for tgt in graph.successors(current) if graph.edges[current, tgt]["type"] == "REPLACED_BY"
        ]
        if not next_parts:
            break
        nxt = next_parts[0]
        if nxt in seen:
            break
        chain.append((current, nxt, graph.edges[current, nxt]))
        seen.add(nxt)
        current = nxt
    return chain


def _last_part_edges(graph: nx.DiGraph, part: str) -> list[tuple[str, str, dict]]:
    result: list[tuple[str, str, dict]] = []
    supplied = [
        (part, tgt, graph.edges[part, tgt])
        for tgt in graph.successors(part)
        if graph.edges[part, tgt]["type"] == "SUPPLIED_BY"
    ]
    result.extend(supplied)
    for tgt in graph.successors(part):
        if graph.edges[part, tgt]["type"] != "SUPPLIED_BY":
            result.append((part, tgt, graph.edges[part, tgt]))
    return result


def _facts_multi(graph: nx.DiGraph, anchors: list[str]) -> tuple[list[str], list[dict]]:
    undirected = graph.to_undirected()
    collected: dict[tuple[str, str], dict] = {}
    nodes_on_paths: set[str] = set(anchors)

    for i, a in enumerate(anchors):
        for b in anchors[i + 1 :]:
            if a not in undirected or b not in undirected:
                continue
            for path in nx.all_simple_paths(undirected, a, b, cutoff=3):
                nodes_on_paths.update(path)
                for u, v in zip(path[:-1], path[1:], strict=True):
                    if graph.has_edge(u, v):
                        collected[(u, v)] = graph.edges[u, v]
                    elif graph.has_edge(v, u):
                        collected[(v, u)] = graph.edges[v, u]

    parts = [n for n in nodes_on_paths if n in graph and graph.nodes[n]["type"] == "Part"]
    for part in parts:
        for src, tgt, data in _replaced_by_chain(graph, part):
            collected[(src, tgt)] = data
        if part in graph:
            current = part
            while any(graph.edges[current, t]["type"] == "REPLACED_BY" for t in graph.successors(current)):
                current = next(t for t in graph.successors(current) if graph.edges[current, t]["type"] == "REPLACED_BY")
            for src, tgt, data in _last_part_edges(graph, current):
                collected[(src, tgt)] = data

    facts = [_format_fact(graph, s, t, d["type"]) for (s, t), d in collected.items()]
    return facts, list(collected.values())


def _facts_single(graph: nx.DiGraph, anchor: str) -> tuple[list[str], list[dict]]:
    undirected = graph.to_undirected()
    if anchor not in undirected:
        return [], []
    lengths = nx.single_source_shortest_path_length(undirected, anchor, cutoff=2)
    edge_order: list[tuple[str, str, dict]] = []
    seen_edges: set[tuple[str, str]] = set()
    for node, dist in sorted(lengths.items(), key=lambda x: (x[1], x[0])):
        if dist == 0:
            continue
        for neighbor in undirected.neighbors(node):
            if neighbor not in lengths:
                continue
            pair = (node, neighbor) if node < neighbor else (neighbor, node)
            if pair in seen_edges:
                continue
            if lengths[neighbor] > 2 or lengths.get(node, 0) > 2:
                continue
            if graph.has_edge(node, neighbor):
                key = (node, neighbor)
            elif graph.has_edge(neighbor, node):
                key = (neighbor, node)
            else:
                continue
            if key in seen_edges:
                continue
            seen_edges.add(key)
            seen_edges.add((key[1], key[0]))
            edge_order.append((key[0], key[1], graph.edges[key[0], key[1]]))

    facts = [_format_fact(graph, s, t, d["type"]) for s, t, d in edge_order]
    return facts, [d for _, _, d in edge_order]


def _doc_sources(edge_data_list: list[dict]) -> list[str]:
    docs: list[str] = []
    seen: set[str] = set()
    for data in edge_data_list:
        for chunk in data.get("sources", []):
            doc = chunk.split("#")[0]
            if doc not in seen:
                seen.add(doc)
                docs.append(doc)
    return docs


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа."""
    graph = kb.graph
    anchors: list[str] = []

    for code in find_codes(question):
        nid = _code_node(graph, code)
        if nid is None:
            return Answer(_REFUSAL, refused=True)
        if nid not in anchors:
            anchors.append(nid)

    for etype, name in find_names(question, kb.vocabulary):
        nid = f"{etype}:{name}"
        if nid in graph and nid not in anchors:
            anchors.append(nid)

    if not anchors:
        return Answer(_REFUSAL, refused=True)

    if len(anchors) >= 2:
        facts, edge_data = _facts_multi(graph, anchors)
    else:
        facts, edge_data = _facts_single(graph, anchors[0])

    if not facts:
        return Answer(_REFUSAL, refused=True)

    numbered = "\n".join(f"{i + 1}. {fact}" for i, fact in enumerate(facts))
    if len(numbered) > 8000:
        numbered = numbered[:8000]

    messages = [
        {
            "role": "system",
            "content": "Ответь на вопрос только по приведённым фактам. "
            "Если в фактах есть цепочка замен REPLACED_BY, называй последнюю деталь цепочки. "
            "Не добавляй источники в текст ответа.",
        },
        {"role": "user", "content": f"Вопрос: {question}\n\nФакты:\n{numbered}"},
    ]
    response = llm.chat(messages)
    sources = _doc_sources(edge_data)
    return Answer(response.content, sources=sources, facts=facts, refused=False)


def _parse_map(content: str) -> dict | None:
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or "answer" not in data or "score" not in data:
        return None
    return data


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага."""
    graph = kb.graph
    for code in find_codes(question):
        if _code_node(graph, code) is None:
            return Answer(_REFUSAL, refused=True)

    partials: list[dict] = []
    for community in kb.communities:
        messages = [
            {
                "role": "system",
                "content": "Оцени, насколько сводка сообщества полезна для ответа на вопрос. "
                "Верни JSON: answer (частичный ответ) и score (0–10).",
            },
            {"role": "user", "content": f"Вопрос: {question}\n\nСводка:\n{community.summary}"},
        ]
        response = llm.chat(messages, json_schema=MAP_SCHEMA)
        parsed = _parse_map(response.content)
        if parsed is not None:
            partials.append(parsed)

    useful = [p for p in partials if p.get("score", 0) > 0]
    if not useful:
        return Answer(_REFUSAL, refused=True)

    merge_text = "\n".join(f"- {p['answer']}" for p in useful)
    messages = [
        {
            "role": "system",
            "content": "Объедини полезные частичные ответы в один связный ответ на вопрос. "
            "Не включай ответы с оценкой 0.",
        },
        {"role": "user", "content": f"Вопрос: {question}\n\nЧастичные ответы:\n{merge_text}"},
    ]
    response = llm.chat(messages)
    return Answer(response.content, refused=False)