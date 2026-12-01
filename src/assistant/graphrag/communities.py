"""Сообщества графа и их сводки. Требование FR-3."""

import networkx as nx
from networkx.algorithms.community import louvain_communities

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    undirected = graph.to_undirected()
    partition = louvain_communities(undirected, weight="weight", seed=42)
    sorted_sets = sorted(partition, key=lambda s: min(s))
    return [Community(i, sorted(nodes)) for i, nodes in enumerate(sorted_sets)]


def _community_stats(community: Community, graph: nx.DiGraph) -> str:
    nodes = set(community.nodes)
    lines: list[str] = []
    lines.append(f"Узлы сообщества: {', '.join(community.nodes)}")

    for node in community.nodes:
        failed_sum = 0
        for _, tgt, data in graph.out_edges(node, data=True):
            if data["type"] == "FAILED":
                failed_sum += data["weight"]
                tgt_name = graph.nodes[tgt]["name"]
                lines.append(f"Связь {node} -FAILED-> {tgt_name}, вес {data['weight']}")
        if failed_sum and graph.nodes[node]["type"] == "Model":
            lines.append(f"Сумма FAILED для узла {graph.nodes[node]['name']}: {failed_sum}")

    product_lines: dict[str, list[str]] = {}
    for node in community.nodes:
        if graph.nodes[node]["type"] != "Model":
            continue
        for _, tgt, data in graph.out_edges(node, data=True):
            if data["type"] == "BELONGS_TO":
                pline = graph.nodes[tgt]["name"]
                product_lines.setdefault(pline, []).append(node)
    for pline, model_nodes in product_lines.items():
        total = sum(
            data["weight"]
            for m in model_nodes
            for _, tgt, data in graph.out_edges(m, data=True)
            if data["type"] == "FAILED"
        )
        if total:
            lines.append(f"Сумма FAILED по моделям линейки «{pline}»: {total}")

    replacements: list[str] = []
    for src, tgt, data in graph.edges(data=True):
        if data["type"] == "REPLACED_BY" and src in nodes:
            replacements.append(f"{graph.nodes[src]['name']} REPLACED_BY {graph.nodes[tgt]['name']}")
    if replacements:
        lines.append("Замены: " + "; ".join(replacements))

    return "\n".join(lines)


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    stats = _community_stats(community, graph)
    messages = [
        {
            "role": "system",
            "content": "Напиши краткую сводку сообщества графа знаний (не более 150 слов). "
            "Используй готовые подсчёты, не меняй числа.",
        },
        {"role": "user", "content": stats},
    ]
    response = llm.chat(messages)
    words = response.content.split()
    return " ".join(words[:150])