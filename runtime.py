"""Import BEFORE third-party packages: keep all large caches on E:."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if ROOT.drive.upper() != "E:":
    raise RuntimeError("请将整个项目放在 E 盘运行，避免占用 C 盘。")
CACHE = ROOT / ".cache"
for key, folder in {
    "HF_HOME": "huggingface", "HF_HUB_CACHE": "huggingface/hub",
    "HF_DATASETS_CACHE": "huggingface/datasets",
    "SENTENCE_TRANSFORMERS_HOME": "sentence_transformers",
    "TORCH_HOME": "torch", "XDG_CACHE_HOME": "xdg",
    "PIP_CACHE_DIR": "pip", "UV_CACHE_DIR": "uv",
    "TEMP": "tmp", "TMP": "tmp", "TMPDIR": "tmp",
    "GRADIO_TEMP_DIR": "gradio", "MPLCONFIGDIR": "matplotlib",
    "PYTHONPYCACHEPREFIX": "pycache",
}.items():
    target = CACHE / folder
    target.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(target)
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# tempfile may have been imported by Python tooling before this module.
import tempfile
tempfile.tempdir = os.environ["TEMP"]
# Load optional endpoint configuration before Hugging Face/Gradio initialize
# their module-level constants. Forced E-drive cache values cannot be overridden.
try:
    from dotenv import dotenv_values
    settings = dotenv_values(ROOT / ".env")
    for name in ("SERVER_PORT", "HF_ENDPOINT", "RETRIEVAL_MIN_SCORE"):
        if settings.get(name):
            os.environ.setdefault(name, settings[name])
except ModuleNotFoundError:
    pass  # The stdlib-only downloader also works before dependencies are installed.

