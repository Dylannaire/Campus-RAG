# Campus-RAG · 上海交大校园问答

面向本科生的资料查询与检索增强问答。支持关键词、BGE 语义向量、混合排序三种方式。默认在本机摘录原文，提供候选片段、来源链接、PDF 物理页码和检索耗时。需要生成式回答时，单独勾选使用大模型。

[结项报告与演示流程](REPORT.md) · [逐题评测结果](reports/full.json) · [测试题](cases.py)

## 在本机演示

双击项目目录中的 `start.cmd`，浏览器打开 http://127.0.0.1:7860/ 。当前工作目录已有虚拟环境、模型缓存和向量库，启动时使用离线模型。输入完整问题，选择检索方式，点击“查询资料”。首次语义查询需加载 CPU 模型。关闭终端可停止服务。

## 从源码安装

使用 Windows、E 盘目录和 64 位 Python 3.13，在仓库根目录执行。脚本把依赖、模型和临时文件保存在本项目下。完整安装预留数 GB 空间，首次安装和建库需联网。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
.\start.cmd
```

若只需关键词检索，在新目录运行 `powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -Lite` 后直接启动，无需建库。升级为完整版时重新执行上方三步。完整模式采用本次实测的 requirements.lock.txt 和 PyTorch CPU 源。若模型下载受阻，检查网络及 .env 的 HF_ENDPOINT，恢复后重跑 build.ps1。

## 可选生成服务

将 .env.example 复制为 .env，填写 LLM_API_KEY、LLM_BASE_URL 和 LLM_MODEL。使用支持 JSON 输出的 OpenAI 兼容接口。勾选后每次发送当前问题及至多六段参考资料，服务可能计费。不要提交密钥、个人信息或非公开资料。缺少密钥或服务异常时显示本地摘录。校规回答校验正文编号与引用列表，一般生活建议单独标注。端口被占用时修改 SERVER_PORT 后重启。

## 验收命令

```powershell
. .\env.ps1
$env:HF_HUB_OFFLINE = "1"
.\venv\Scripts\python.exe -m unittest discover -s tests -v
.\venv\Scripts\python.exe smoke.py
.\venv\Scripts\python.exe benchmark.py --full
```

轻量模式省略 --full。smoke.py 临时启动回环服务，请先关闭正在运行的演示。benchmark.py 输出到 reports/，不请求大模型。evaluate.py 和 defense_benchmark.py 保留早期实验，包括切片对照和向量门限，RETRIEVAL_MIN_SCORE 仅用于旧版评测。defense_benchmark.py 的 --with-api 会产生实际请求。

## 资料范围与更新

初始来源是 [2025 年学生手册（交大官方学院站点）](https://sais.sjtu.edu.cn/upload/file/20250905/20250905110034.pdf)、[2026 年新版缓考办法](https://jwc.sjtu.edu.cn/info/3801/127801.htm) 和 [图书馆新生指南](https://www.lib.sjtu.edu.cn/fresh/xinsheng.html)。新版缓考办法自 2026-09-01 执行，索引自动排除旧手册的独立缓考办法章节。
[2026 年手册](https://jwc.sjtu.edu.cn/info/3791/128441.htm) 已发布，但附件需要验证码，尚未自动导入；当前库不代表完整最新制度。以后可人工取得新版后替换旧资料，并核对页码和章节映射。
下载日期、来源链接、快照位置记录在 `sources/catalog.json`；TXT 配套 JSON 记录来源和 PDF 物理页码，物理页码可能与手册印刷页码不同。
手册包含不同学生类型与规定，不能把研究生规则直接用于本科生，也不能把历史手册当作当前最新政策。
PDF 使用文本层抽取，复杂排版可能产生误差，正式办事请核对链接中的原文及主管部门最新通知。
本项目没有编造闵行宿舍的统一关门时间、补考安排或请假审批流程。

新增资料时将 UTF-8 `.txt` 放入 `data/`，建议段首标明标题、校区、对象、版本和条款。
可增加同名 `.json` 文件，字段示例：`{"title":"资料标题","url":"https://官方地址","downloaded_on":"2026-10-31"}`。
然后运行 `build.ps1`。构建检测内容与配置变化；不重复追加片段，成功后才切换索引。
重建会保留旧索引供恢复。如需节省 E 盘空间，停止应用后，仅保留 `chroma_db/active.json` 所指向的索引目录即可。
不要将个人隐私或 API Key 放入 `data/`。


## 维护入口

- runtime.py、env.ps1 管理进程缓存。config.py 读取配置。
- download_sources.py、prepare_data.py 负责重新获取和解析快照，运行前先备份人工整理资料。
- build_db.py 构建 Chroma，knowledge.py 负责检索与排序。
- app.py 负责界面，search.py 处理问题、摘录与服务降级，rag.py 校验模型回复。
