"""Local evidence reading and optional generation share the same ranked passages."""
import re
import time

from config import DATA_DIR, api_config, REFUSAL
from knowledge import retrieve, reference_block
from rag import generate_answer

# Static snapshots cannot answer live, private, or predictive queries.
OUT_OF_SCOPE = re.compile(
    r"快递.*(到|送|在哪)|(?:食堂|餐厅).*(菜单|什么菜|吃什么)|"
    r"我.*(?:考了|得了|成绩是多少|多少分)|彩票.*(?:预测|号码)|预测.*(?:股票|彩票)"
)


def with_heading(line, doc):
    # A list item alone can invert the meaning of a prohibition.
    if not re.match(r"（[一二三四五六七八九十]+）", line):
        return line
    path = (DATA_DIR / doc.metadata["source"]).resolve()
    if not path.is_relative_to(DATA_DIR) or not path.is_file():
        return line
    before, found, _ = path.read_text(encoding="utf-8-sig").partition(line)
    titles = re.findall(r"^第[一二三四五六七八九十百]+条[^\n]{1,60}$", before, re.M)
    return titles[-1] + "\n" + line if found and titles else line


def excerpt(question, hits):
    """Pick an intact passage from the retrieved hits using character overlap."""
    def grams(text):
        return {text[i:i+n] for n in (2, 3, 4) for i in range(len(text)-n+1)
                if text[i:i+n].isalnum()}

    # Dates and document titles identify sources, not the requested clause.
    topic = re.sub(r"20[0-9]{2}年?|(?:本科生)?缓考(?:管理)?办法", "", question)
    focus = re.sub(r"本科生|研究生|可以|还能|学生公寓|图书馆|学校|宿舍|寝室", " ", topic)
    query = grams(focus) or grams(topic) or grams(question)
    # Downweight topic words repeated throughout the candidate set.
    weights = {g: 1 / sum(1 for d, _ in hits if g in d.page_content)
               for g in sorted(query) if any(g in d.page_content for d, _ in hits)}
    best = (0, 0, "")
    for number, (doc, _) in enumerate(hits, 1):
        if number > 1 and hits[0][0].metadata["source"] == "official/deferred2026.txt":
            if doc.metadata["source"] != hits[0][0].metadata["source"]:
                continue
        lines = doc.page_content.splitlines()
        for i, line in enumerate(lines):
            if len(line) < 6 or line.startswith("【"):
                continue
            overlap = sum(w for g, w in weights.items() if g in line)
            if overlap > best[0]:
                if "|" in line and i and "|" in lines[i-1]:
                    line = lines[i-1] + "\n" + line
                best = (overlap, number, with_heading(line, doc))
    if not best[0]:
        return "未找到足够接近的原句，请核对候选资料或补充关键词。"
    return f"**相关原文 [{best[1]}]**\n\n> " + best[2].replace("\n", "\n> ")


def search(question, mode="local", use_api=False):
    question = question.strip()
    if not 1 <= len(question) <= 2000:
        return "请输入 1 至 2000 字的问题。", "", ""
    if OUT_OF_SCOPE.search(question):
        return REFUSAL + " 静态资料无法核实实时、个人或预测信息。", "", "未调用模型"
    start = time.perf_counter()
    try:
        hits = retrieve(question, mode=mode)
    except Exception as error:
        print("Retrieval:", type(error).__name__, flush=True)
        return "检索失败。请检查资料及依赖，向量模式需先运行 build.ps1。", "", ""
    elapsed = time.perf_counter() - start
    status = f"{len(hits)} 个候选片段 · 检索耗时 {elapsed:.2f} 秒"
    if not hits:
        return REFUSAL, "", status
    answer = excerpt(question, hits)
    if use_api:
        try:
            if api_config()["api_key"]:
                answer = generate_answer(question, hits)
            else:
                answer = "未配置 API Key，显示本地摘录。\n\n" + answer
        except Exception as error:
            print("Generation:", type(error).__name__, flush=True)
            answer = "模型服务不可用，显示本地摘录。\n\n" + answer
    return answer, reference_block(hits), status
