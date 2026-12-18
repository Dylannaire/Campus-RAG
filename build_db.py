import runtime  # HF_HOME / TEMP must be set before importing ML packages.
import argparse
import json
import uuid
from datetime import datetime
from langchain_chroma import Chroma
from chromadb.config import Settings
from config import DB_DIR, INDEX_FILE, MODEL_NAME, MODEL_REVISION, QUERY_PREFIX
from knowledge import corpus_hash, load_chunks, embeddings

def build_vector_store(chunk_size=300, chunk_overlap=50):
    fingerprint = corpus_hash()
    expected = {"corpus_sha256": fingerprint, "model": MODEL_NAME, "model_revision": MODEL_REVISION, "query_prefix": QUERY_PREFIX,
                "chunk_size": chunk_size, "chunk_overlap": chunk_overlap}
    if INDEX_FILE.exists():
        old = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        if all(old.get(key) == value for key, value in expected.items()):
            print(f"资料和配置未变，复用现有索引：{old['chunks']} 个片段。")
            return old
    docs = load_chunks(chunk_size, chunk_overlap)
    print(f"正在使用 CPU 对 {len(docs)} 个片段生成向量……", flush=True)
    generation = "index_" + uuid.uuid4().hex[:12]
    store = Chroma(collection_name="campus", persist_directory=str(DB_DIR / generation),
                   embedding_function=embeddings(), collection_metadata={"hnsw:space": "cosine"},
                   client_settings=Settings(anonymized_telemetry=False))
    for start in range(0, len(docs), 64):
        batch = docs[start:start + 64]
        store.add_documents(batch, ids=[str(i) for i in range(start, start + len(batch))])
    info = {**expected, "generation": generation, "chunks": len(docs), "built_at": datetime.now().isoformat()}
    # Switch only after success; failed rebuilds leave the previous database intact.
    pending = DB_DIR / "active.pending.json"
    pending.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(INDEX_FILE)
    print(f"构建完成，数据库位于 {DB_DIR / generation}")
    return info

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    args = parser.parse_args()
    if not 0 <= args.chunk_overlap < args.chunk_size:
        parser.error("需满足 0 <= chunk-overlap < chunk-size")
    build_vector_store(args.chunk_size, args.chunk_overlap)

