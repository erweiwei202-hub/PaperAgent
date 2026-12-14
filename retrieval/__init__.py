"""提供论文分块、向量和关键词检索、排名融合以及交叉编码器重排序。"""

import os
import sys

# 在导入 FAISS 或 PyTorch 前设置环境。它们捆绑的 OpenMP 运行时
# 可能在 macOS 多线程同步时崩溃，已有的显式配置优先。
if sys.platform == "darwin":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
