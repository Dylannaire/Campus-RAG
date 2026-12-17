"""Reproducible classroom experiments. Real API calls only with --with-api."""
import runtime
import argparse
import json
import time
from datetime import datetime
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from config import QUERY_PREFIX, api_config, REFUSAL
from knowledge import load_chunks, embeddings, open_store, retrieve

from cases import CASES
OUT = runtime.ROOT / "reports/defense"

def covered(documents, anchors):
    return bool(anchors) and any(all(a in doc.page_content for a in anchors) for doc in documents)

def run(with_api=False):
    OUT.mkdir(parents=True, exist_ok=True)
    docs = load_chunks()
    model = embeddings()
    vectors = np.asarray(model.embed_documents([QUERY_PREFIX + q for _, q, _ in CASES]))
    store = open_store()
    tfidf = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), sublinear_tf=True)
    matrix = tfidf.fit_transform([d.page_content for d in docs])
    lex_scores = (tfidf.transform([q for _, q, _ in CASES]) @ matrix.T).toarray()
    rows = []
    for idx, (cid, question, anchors) in enumerate(CASES):
        hits = store.similarity_search_by_vector(vectors[idx].tolist(), k=3)
        gated = retrieve(question, store=store, k=3, threshold=.5)
        top = np.argsort(-lex_scores[idx], kind="stable")[:3]
        lexical = [docs[int(i)] for i in top]
        rows.append({"id":cid,"question":question,"gold_anchors":anchors,"answerable":bool(anchors),
                     "bge_hit":covered(hits,anchors),"tfidf_hit":covered(lexical,anchors),
                     "gate_accepted":bool(gated),"gated_bge_hit":covered([d for d,_ in gated],anchors),
                     "bge_sources":[d.metadata["source"] for d in hits],
                     "tfidf_sources":[d.metadata["source"] for d in lexical]})
    ablation = []
    for size in (100,300,500):
        parts = load_chunks(size, 50)
        start = time.perf_counter()
        part_vectors = np.asarray(model.embed_documents([d.page_content for d in parts]))
        score = vectors @ part_vectors.T
        count = sum(covered([parts[int(i)] for i in np.argsort(-row,kind="stable")[:3]],anchors)
                    for row,(_,_,anchors) in zip(score,CASES) if anchors)
        ablation.append({"chunk_size":size,"overlap":50,"chunks":len(parts),"evidence_hit_at_3":count,"positive_n":12,
                         "embedding_seconds":round(time.perf_counter()-start,2)})
        print(f"chunk={size}: {count}/12",flush=True)
    pos=[r for r in rows if r["answerable"]]
    neg=[r for r in rows if not r["answerable"]]
    result={"created_at":datetime.now().isoformat(),"protocol":"预设12个可回答问题与4个库外问题；同一300字/50字切片、Top-3；命中=至少一个片段包含该问题全部预设证据锚点；不是生成正确率。TF-IDF采用中文字符1至2gram。",
            "positive_n":len(pos),"negative_n":len(neg),"tfidf_hit_at_3":sum(r["tfidf_hit"] for r in pos),
            "bge_hit_at_3":sum(r["bge_hit"] for r in pos),"gated_bge_hit_at_3":sum(r["gated_bge_hit"] for r in pos),
            "unknown_rejected_with_gate":sum(not r["gate_accepted"] for r in neg),"unknown_passed_without_gate":len(neg),
            "rows":rows,"ablation":ablation,"api_samples":[]}
    path=OUT/"experiment_results.json"
    def save(): path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    save()
    if with_api:
        from openai import OpenAI, APIError
        from rag import generate_answer
        c=api_config()
        client=OpenAI(api_key=c["api_key"],base_url=c["base_url"],timeout=60,max_retries=1)
        # Four identical questions for no-RAG comparison. Six RAG samples total.
        for cid in ("D01","T02","E01","E03","U01","L01"):
            _,question,anchors=next(x for x in CASES if x[0]==cid)
            hits=retrieve(question,k=6,store=store)
            record={"id":cid,"question":question,"sources":[{"text":d.page_content,"metadata":d.metadata,"score":round(s,4)} for d,s in hits]}
            try:
                record["rag_answer"]=generate_answer(question,hits,client)
                if cid in ("D01","T02","E01","U01"):
                    response=client.chat.completions.create(model=c["model"],temperature=.1,max_tokens=800,
                        messages=[{"role":"system","content":"你是上海交通大学校园问答助手。请直接用中文简洁回答，准确说明适用范围。不确定时明确说明，不要编造。"},
                                  {"role":"user","content":question}])
                    record["no_rag_answer"]=response.choices[0].message.content
                result["api_samples"].append(record)
                save()
                print(f"API sample {cid} saved",flush=True)
            except APIError as exc:
                record["api_error"]={"type":type(exc).__name__,"status":getattr(exc,"status_code",None)}
                result["api_samples"].append(record); save()
                print(f"API sample {cid}: {type(exc).__name__}",flush=True)
        result["api_model"]=c["model"]; save()
    print(json.dumps({k:v for k,v in result.items() if k not in ("rows","api_samples")},ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--with-api",action="store_true")
    run(parser.parse_args().with_api)
