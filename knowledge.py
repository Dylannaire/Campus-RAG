import runtime
import hashlib
import json
import re
from functools import lru_cache
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import DATA_DIR, DB_DIR, INDEX_FILE, MODEL_NAME, MODEL_REVISION, QUERY_PREFIX

@lru_cache(maxsize=1)
def embeddings():
    import os
    import torch
    from langchain_huggingface import HuggingFaceEmbeddings

    class BGEEmbeddings(HuggingFaceEmbeddings):
        def embed_query(self, text):
            return super().embed_query(QUERY_PREFIX + text)

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    return BGEEmbeddings(
        model_name=MODEL_NAME,
        cache_folder=str(runtime.CACHE / "sentence_transformers"),
        model_kwargs={"device": "cpu", "revision": MODEL_REVISION},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )

def corpus_hash():
    digest = hashlib.sha256()
    files = sorted(DATA_DIR.rglob("*.txt"))
    if not files:
        raise ValueError("data/ 下没有 TXT 资料，请先运行 prepare_data.py。")
    for file in files:
        digest.update(file.relative_to(DATA_DIR).as_posix().encode())
        digest.update(file.read_bytes())
        sidecar = file.with_suffix(".json")
        if sidecar.exists():
            digest.update(sidecar.read_bytes())
    return digest.hexdigest()

def load_chunks(chunk_size=300, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "！", "？", "",],
    )
    docs = []
    for file in sorted(DATA_DIR.rglob("*.txt")):
        text = file.read_text(encoding="utf-8-sig").strip()
        if not text:
            continue
        meta_file = file.with_suffix(".json")
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        # The 2026-09-01 rule replaces the 2024 deferred-exam rule in the handbook.
        if meta.get("section") == "本科生缓考管理办法" and (DATA_DIR / "official/deferred2026.txt").exists():
            continue
        meta["source"] = file.relative_to(DATA_DIR).as_posix()
        meta.setdefault("title", file.stem)
        meta.setdefault("url", "")
        for number, chunk in enumerate(splitter.split_text(text), 1):
            if meta.get("section"):
                chunk = f"【{meta['section']}】\n" + chunk
            docs.append(Document(page_content=chunk, metadata={**meta, "chunk": number}))
    if not docs:
        raise ValueError("资料都是空文件，不能构建知识库。")
    return docs

def open_store():
    if not INDEX_FILE.exists():
        raise RuntimeError("知识库尚未构建，请先运行 python build_db.py。")
    info = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    if info["corpus_sha256"] != corpus_hash():
        raise RuntimeError("资料已变更，请重新运行 python build_db.py。")
    if info["model"] != MODEL_NAME or info.get("model_revision") != MODEL_REVISION or info["query_prefix"] != QUERY_PREFIX:
        raise RuntimeError("嵌入配置已变更，请重新构建知识库。")
    from langchain_chroma import Chroma
    return Chroma(collection_name="campus", persist_directory=str(DB_DIR / info["generation"]), embedding_function=embeddings())

@lru_cache(maxsize=1)
def lexical_index(fingerprint, size=300, overlap=50):
    from sklearn.feature_extraction.text import TfidfVectorizer
    documents = load_chunks(size, overlap)
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), sublinear_tf=True)
    return documents, vectorizer, vectorizer.fit_transform([d.page_content for d in documents])

def lexical_search(question, k=20, size=300, overlap=50):
    import numpy as np
    docs, vectorizer, matrix = lexical_index(corpus_hash(), size, overlap)
    scores = (vectorizer.transform([question]) @ matrix.T).toarray()[0]
    return [(docs[i], float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k] if scores[i] > 0]


def retrieve(question, k=6, store=None, threshold=None, mode="hybrid"):
    # Keep other handbook references available for audit, but surface the newer rule first.
    hits = rank_candidates(question, k, store, threshold, mode)
    if "缓考" in question and not re.search(r"20(?:2[0-5]|1\d)|旧版|历年", question):
        hits.sort(key=lambda hit: hit[0].metadata["source"] != "official/deferred2026.txt")
    return hits


def rank_candidates(question, k, store, threshold, mode):
    question = question.strip().rstrip("？?！!。.")
    if mode == "local":
        return lexical_search(question, k)
    if mode not in ("dense", "hybrid"):
        raise ValueError("未知检索方式")
    store = store if store is not None else open_store()
    # Explicit threshold preserves the original dense baseline for reproducibility.
    if threshold is not None or mode == 'dense':
        hits = store.similarity_search_with_score(question, k=k)
        return [(doc, 1 - distance) for doc, distance in hits if threshold is None or 1 - distance >= threshold]
    for colloquial, formal in (("挂科", "考核不合格"), ("宿舍", "学生公寓"), ("寝室", "学生公寓"),
                               ("必修课", "必修课程"), ("选修课", "选修课程")):
        question = question.replace(colloquial, formal) if formal not in question else question
    info = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    dense = store.similarity_search(question, k=20)
    lexical = lexical_search(question, 20, info["chunk_size"], info["chunk_overlap"])
    return fuse(dense, [d for d, _ in lexical], k)


def fuse(dense, lexical, k):
    # Reciprocal rank fusion combines incomparable dense and lexical scores.
    candidates = {}
    for ranking in (dense, lexical):
        for rank, doc in enumerate(ranking, 1):
            key = (doc.metadata["source"], doc.metadata["chunk"])
            previous = candidates.get(key, (doc, 0.0))
            candidates[key] = (doc, previous[1] + 1 / (10 + rank))
    return sorted(candidates.values(), key=lambda item: -item[1])[:k]

def reference_block(hits, used_ids=None):
    blocks = ["\n\n---\n**候选资料（排序分值不代表正确率；是否支持结论请核对原文）**"]
    for i, (doc, score) in enumerate(hits, 1):
        if used_ids is not None and i not in used_ids:
            continue
        meta = doc.metadata
        title = meta["title"]
        location = f" · PDF 第 {meta['pdf_page']} 页" if "pdf_page" in meta else ""
        source = f"[{title}]({meta['url']})" if meta.get("url", "").startswith("https://") else title
        excerpt = re.sub(r"([\\`*_{}\[\]<>])", r"\\\1", doc.page_content)
        blocks.append(f"\n[{i}] {source}{location} · 排序分值 {score:.4f}\n\n> " + excerpt.replace("\n", "\n> "))
    return "\n".join(blocks)

