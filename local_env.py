"""加载本地实验密钥，避免输出或再次保存密钥。"""

import os
from pathlib import Path

ALLOWED_NAMES = {
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
    "NANOCC_MODEL_CACHE_DIR",
    "PAPERAGENT_MODEL",
}


def load_local_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.removeprefix("export ").split("=", 1)
        name = name.strip()
        if name in ALLOWED_NAMES:
            os.environ.setdefault(name, value.strip().strip("\"'"))
