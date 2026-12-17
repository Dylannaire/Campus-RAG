"""Download official source snapshots to E:, never overwrite curated TXT files."""
import runtime  # Must precede third-party imports.
import json
from datetime import date
from urllib.request import Request, urlopen
from pathlib import Path

SOURCES = [
    {"id": "handbook2025", "title": "上海交通大学2025年学生手册", "url": "https://sais.sjtu.edu.cn/upload/file/20250905/20250905110034.pdf", "suffix": "pdf"},
    {"id": "library", "title": "上海交通大学图书馆新生指南", "url": "https://www.lib.sjtu.edu.cn/fresh/xinsheng.html", "suffix": "html"},
    {"id": "deferred2026", "title": "本科生缓考管理办法（2026-09-01起执行）", "url": "https://jwc.sjtu.edu.cn/info/3801/127801.htm", "suffix": "html", "selector": "#vsb_content"},
]

def download():
    raw = runtime.ROOT / "sources" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        target = raw / f"{source['id']}.{source['suffix']}"
        if not target.exists():
            request = Request(source["url"], headers={"User-Agent": "Campus-RAG educational project"})
            with urlopen(request, timeout=120) as response:
                content = response.read(40 * 1024 * 1024)
            if source["suffix"] == "pdf" and not content.startswith(b"%PDF"):
                raise ValueError("官网没有返回 PDF，请检查链接。")
            target.write_bytes(content)
        source["downloaded_on"] = date.fromtimestamp(target.stat().st_mtime).isoformat()
        source["snapshot"] = str(target.relative_to(runtime.ROOT)).replace("\\", "/")
        print(f"{source['id']}: {target.stat().st_size:,} bytes")
    (runtime.ROOT / "sources" / "catalog.json").write_text(json.dumps(SOURCES, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    download()

