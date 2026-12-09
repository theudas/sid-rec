"""pytest 全局配置：本地/CI 环境统一走 hf-mirror（huggingface.org 直连被 DNS 污染会挂起）。"""

import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# 离线优先：模型已在缓存时不发起网络请求（加速 + 防 CDN 抖动挂起）
os.environ.setdefault("HF_HUB_OFFLINE", "0")
