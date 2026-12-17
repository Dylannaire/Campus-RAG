"""Evaluate the actual retrieval paths without sending any data to an API."""
import argparse
import json
import re


import runtime
from search import OUT_OF_SCOPE, excerpt
from cases import CASES, EXTRA
from knowledge import corpus_hash, open_store, retrieve, INDEX_FILE


def rank_of(hits, anchors, source=None):
    for rank, (doc, _) in enumerate(hits, 1):
        if source and doc.metadata['source'] != source:
            continue
        text = re.sub(r"\s+", "", doc.page_content)
        if anchors and all(anchor in text for anchor in anchors):
            return rank
    return None


def measure(mode, store=None):
    rows = []
    for cid, question, anchors in CASES + EXTRA:
        hits = retrieve(question, mode=mode, store=store)
        source = "official/deferred2026.txt" if cid.startswith("E") else None
        picked = excerpt(question, hits) if anchors else ""
        rows.append(dict(excerpt=picked,
                         blocked=bool(OUT_OF_SCOPE.search(question)), id=cid, question=question, anchors=anchors,
                         source_required=source, rank=rank_of(hits, anchors, source),
                         hits=[dict(source=d.metadata["source"], chunk=d.metadata["chunk"],
                                    score=round(score, 6)) for d, score in hits]))
    positive = [r for r in rows if r["anchors"]]
    ranks = [r["rank"] for r in positive if r["rank"]]
    metrics = {f"Hit@{k}": sum(rank <= k for rank in ranks) / len(positive) for k in (1, 3, 6)}
    metrics["MRR@6"] = sum(1/rank for rank in ranks) / len(positive)
    metrics["excerpt_hits"] = sum(all(a in re.sub(r"\s+", "", r["excerpt"]) for a in r["anchors"])
                                  for r in positive)
    metrics["blocked_unknown"] = sum(r["blocked"] for r in rows if not r["anchors"])
    metrics["blocked_known"] = sum(r["blocked"] for r in positive)
    return dict(metrics=metrics, rows=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    full = parser.parse_args().full
    results = {"corpus": corpus_hash(), "local": measure("local")}
    if full:
        store = open_store()
        info = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        if (info["chunk_size"], info["chunk_overlap"]) != (300, 50):
            parser.error("请先用默认参数建库以保证对照条件一致")
        for mode in ("dense", "hybrid"):
            results[mode] = measure(mode, store)
    path = runtime.ROOT / "reports" / ("full.json" if full else "local.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for mode, result in list(results.items())[1:]:
        print(mode, result["metrics"])
        for row in result["rows"]:
            print(row["id"], row["rank"], row["hits"][0] if row["hits"] else "-")

if __name__ == "__main__":
    main()
