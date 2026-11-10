# Campus-RAG 校园问答

下载 [Campus-RAG-source.zip](./Campus-RAG-source.zip)。压缩包包含项目源码、整理后的校园资料、依赖清单和安装脚本。

在 Windows 上准备 Python 3.13（64 位），将压缩包解压到 E 盘。在解压后的 `Campus-RAG` 目录打开 PowerShell，依次运行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1
.\start.cmd
```

首次安装和建库需要联网。启动后打开 <http://127.0.0.1:7860/>，可以直接使用资料检索预览。要启用大模型回答，请将 `.env.example` 复制为 `.env`，填入自己的 API Key，再重启程序。更多说明见压缩包中的 `README.md`。
