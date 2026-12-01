"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    graph = nx.DiGraph()
    graph.graph["conflicts"] = 0
    edge_chunks: dict[tuple[str, str, str], set[str]] = {}

    for result in results:
        for entity in result.entities:
            nid = entity.node_id
            if nid not in graph:
                graph.add_node(nid, type=entity.type, name=entity.name, sources=[])
            sources = set(graph.nodes[nid]["sources"])
            sources.add(result.chunk_id)
            graph.nodes[nid]["sources"] = sorted(sources)

        for rel in result.relations:
            if not rel.matches_schema():
                continue
            src, tgt = rel.subject.node_id, rel.object.node_id
            for end in (rel.subject, rel.object):
                nid = end.node_id
                if nid not in graph:
                    graph.add_node(nid, type=end.type, name=end.name, sources=[])
                sources = set(graph.nodes[nid]["sources"])
                sources.add(result.chunk_id)
                graph.nodes[nid]["sources"] = sorted(sources)

            key = (src, tgt, rel.type)
            if key not in edge_chunks:
                edge_chunks[key] = set()
            edge_chunks[key].add(result.chunk_id)

    for (src, tgt, rtype), chunks in edge_chunks.items():
        graph.add_edge(src, tgt, type=rtype, weight=len(chunks), sources=sorted(chunks))

    to_remove: set[tuple[str, str]] = set()
    checked: set[frozenset[str]] = set()
    for src, tgt, data in list(graph.edges(data=True)):
        if data["type"] != "REPLACED_BY":
            continue
        pair = frozenset({src, tgt})
        if pair in checked:
            continue
        checked.add(pair)
        if graph.has_edge(tgt, src) and graph.edges[tgt, src]["type"] == "REPLACED_BY":
            w_fwd = graph.edges[src, tgt]["weight"]
            w_bwd = graph.edges[tgt, src]["weight"]
            graph.graph["conflicts"] += 1
            if w_fwd > w_bwd:
                to_remove.add((tgt, src))
            elif w_bwd > w_fwd:
                to_remove.add((src, tgt))
            else:
                to_remove.add((src, tgt))
                to_remove.add((tgt, src))

    graph.remove_edges_from(to_remove)
    return graph