"""No API calls: measure retrieval hit@3 and unknown-question gate behavior."""
import runtime
import argparse
import json
from datetime import datetime
from config import min_score
from knowledge import retrieve, open_store

CASES = [
    {"question": "图书馆借书可以借多久？", "keywords": ["30天", "30 天"], "answerable": True},
    {"question": "学生宿舍可以使用电热毯吗？", "keywords": ["电热毯"], "answerable": True},
    {"question": "本科生课程考核不合格后怎么办？", "keywords": ["重修", "补考"], "answerable": True},
    {"question": "本科生休学期间可以在校上课吗？", "keywords": ["不得在校上课", "休学"], "answerable": True},
    {"question": "明天中午食堂有什么菜？", "keywords": [], "answerable": False},
    {"question": "请预测下周股票价格", "keywords": [], "answerable": False},
    {"question": "我的快递今天几点送到宿舍？", "keywords": [], "answerable": False},
]

def evaluate(store=None, threshold=None):
    rows = []
    for case in CASES:
        hits = retrieve(case["question"], store=store, k=3, threshold=0)
        gate = [h for h in hits if h[1] >= (min_score() if threshold is None else threshold)]
        matched = any(any(word in doc.page_content for word in case["keywords"]) for doc, _ in gate)
        rows.append({**case, "hit": matched, "gate_accepted": bool(gate),
                     "hits": [{"score": round(score, 4), "source": doc.metadata["source"], "text": doc.page_content} for doc, score in hits]})
    positive = [r for r in rows if r["answerable"]]
    negative = [r for r in rows if not r["answerable"]]
    return {"threshold": min_score() if threshold is None else threshold,
            "retrieval_hit_at_3": sum(r["hit"] for r in positive) / len(positive),
            "unknown_gate_rejection_rate": sum(not r["gate_accepted"] for r in negative) / len(negative),
            "note": "小型人工关键词检查，命中不等于事实正确；需扩大独立测试集。未测试大模型生成。", "cases": rows}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation", action="store_true", help="额外测量100/300/500字切片；CPU运行较慢")
    args = parser.parse_args()
    results = {"created_at": datetime.now().isoformat(), "active_index": evaluate(store=open_store())}
    if args.ablation:
        import numpy as np
        from knowledge import embeddings, load_chunks
        model = embeddings()
        query_vectors = np.asarray(model.embed_documents(["为这个句子生成表示以用于检索相关文章：" + c["question"] for c in CASES]))
        ablations = []
        for size in [100, 300, 500]:
            docs = load_chunks(size, 50)
            vectors = np.asarray(model.embed_documents([d.page_content for d in docs]))
            scores = query_vectors @ vectors.T
            hits = 0
            for case, row in zip(CASES, scores):
                top = np.argsort(row)[-3:][::-1]
                hits += bool(case["answerable"] and any(any(w in docs[int(i)].page_content for w in case["keywords"]) for i in top))
            ablations.append({"chunk_size": size, "chunk_overlap": 50, "chunks": len(docs), "ungated_hit_at_3": hits / sum(c["answerable"] for c in CASES)})
        results["ablation"] = ablations
    directory = runtime.ROOT / "reports"
    directory.mkdir(exist_ok=True)
    output = directory / "retrieval_evaluation.json"
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in results["active_index"].items() if k != "cases"}, ensure_ascii=False, indent=2))
    print(output)

if __name__ == "__main__":
    main()

