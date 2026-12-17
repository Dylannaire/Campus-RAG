"""Extract auditable source text; each page keeps a source URL and PDF page number."""
import runtime
import json
import re
from pypdf import PdfReader
from bs4 import BeautifulSoup

# Printed page starts transcribed from the official PDF's table of contents.
# Physical PDF page = printed page + 5 in this specific 2025 edition.
SECTIONS = [(1,"本科生管理规定"),(23,"学分制课程修读管理规定"),
    (31,"推荐优秀应届本科毕业生免试攻读研究生工作指导意见"),
    (33,"双学士学位复合型人才培养项目实施管理办法"),(39,"辅修专业修读管理办法"),
    (44,"学生证、校徽管理办法"),(46,"公共教学楼管理办法"),(52,"学生考试纪律规定"),
    (58,"学生学业诚信守则"),(64,"公派本科生出国（境）学习交流办法"),
    (68,"本科生自费出国（境）学习学籍管理规定"),(70,"港澳台学生管理规定"),
    (75,"本科生学分转换管理办法实施细则"),(79,"本科生缓考管理办法"),
    (82,"医学院本科生管理特别规定"),(85,"医学院综合考试规定"),(89,"医学院教学实验室学生守则"),
    (91,"医学院临床医学专业八年制分流制度规定"),(93,"关于学生参与学校管理的指导意见"),
    (96,"三好学生、优秀学生干部评选办法"),(98,"学生违纪处分规定"),(119,"学生申诉管理规定"),
    (125,"奖学金评选管理办法"),(132,"助学金管理办法"),(135,"家庭经济困难学生认定管理办法"),
    (140,"勤工助学管理办法"),(145,"医学院学生综合素质测评实施办法"),(150,"医学院实习医生职责规定"),
    (154,"医学院本科生优秀奖学金评定实施办法"),(157,"学生公寓管理办法"),(165,"校园卡管理办法"),
    (170,"图书馆读者入馆规则"),(185,"校园治安秩序管理规定"),(190,"学生健康管理及医疗保障细则"),
    (207,"关于组织学生参加大学生系列保险的若干规定"),(208,"关于落实国家学生体质健康标准的实施细则"),
    (211,"学生游泳技能达标测试实施细则"),(213,"全面加强劳动教育工作实施方案")]

def clean_pdf_text(text):
    # Join hard line wraps, preserving sentence and article/list boundaries.
    paragraphs = []
    current = ""
    for index, line in enumerate(text.splitlines()):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line or (index < 2 and (line.isdigit() or line == "2025")):
            continue
        starts = re.match(r"^(第[一二三四五六七八九十百零〇0-9]+[条章节]|[（(][一二三四五六七八九十0-9]+[）)]|[0-9]+[.．、])", line)
        if current and (starts or current.endswith(("。", "；", "：", "！", "？"))):
            paragraphs.append(current)
            current = ""
        current += line
    if current:
        paragraphs.append(current)
    return "\n\n".join(paragraphs)

def prepare(html_only=False):
    catalog = json.loads((runtime.ROOT / "sources/catalog.json").read_text(encoding="utf-8"))
    target = runtime.ROOT / "data" / "official"
    target.mkdir(parents=True, exist_ok=True)
    count = 0
    for source in catalog:
        path = runtime.ROOT / source["snapshot"]
        base = {key: source[key] for key in ("title", "url", "downloaded_on")}
        if source["suffix"] == "pdf":
            if html_only:
                continue
            reader = PdfReader(path)
            for number, page in enumerate(reader.pages, 1):
                text = page.extract_text() or ""
                text = clean_pdf_text(text)
                # Skip cover, TOC and pages without useful extractable text.
                if number < 6 or len(text) < 80:
                    continue
                name = f"handbook2025_p{number:03d}"
                section = next(title for start, title in reversed(SECTIONS) if number - 5 >= start)
                header = f"【2025年本科学生手册 · {section} · PDF第{number}页】\n"
                (target / f"{name}.txt").write_text(header + text, encoding="utf-8")
                (target / f"{name}.json").write_text(json.dumps({**base, "pdf_page": number, "section": section,
                    "scope": "2025年手册声明适用于全日制本科生；具体条款另有规定的按原文核对"}, ensure_ascii=False, indent=2), encoding="utf-8")
                count += 1
        else:
            soup = BeautifulSoup(path.read_bytes(), "html.parser")
            if source.get("selector"):
                content = soup.select_one(source["selector"])
                if content is None:
                    raise ValueError(f"未找到官网正文：{source['url']}，请检查页面结构。")
                soup = content
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            for table in soup.find_all("table"):
                rows = [" | ".join(cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])) for row in table.find_all("tr")]
                table.replace_with("\n" + "\n".join(rows) + "\n")
            text = soup.get_text("\n", strip=True)
            if source.get("selector"):
                # Inline spans in JWC pages split dates if separated with newlines.
                text = "\n\n".join(p.get_text("", strip=True) for p in soup.find_all("p") if p.get_text(strip=True))
            # Keep full official snapshot, including exception notices.
            (target / f"{source['id']}.txt").write_text(f"【{source['title']}】\n{text}", encoding="utf-8")
            (target / f"{source['id']}.json").write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
            count += 1
    print(f"已提取 {count} 份带来源的 TXT，位于 {target}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--html-only", action="store_true")
    prepare(parser.parse_args().html_only)

