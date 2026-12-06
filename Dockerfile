# 使用官方 Python 3.11 基礎映像檔 (具備最新套件相容性)
FROM python:3.11-slim

# 設定工作目錄
WORKDIR /app

# 設定環境變數 (不緩存位元組碼、無緩衝輸出)
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8999
ENV HOST=0.0.0.0

# 安裝基本系統編譯工具與 LightGBM OpenMP 執行依賴 (libgomp1)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 複製依賴檔並安裝 Python 套件
COPY requirements.txt /app/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 建立非 root 系統使用者
RUN groupadd -r quant && useradd -r -g quant -m quant

# 複製整個專案代碼並授權給非 root 使用者
COPY --chown=quant:quant . /app/

USER quant

# 開放 Web UI 端口
EXPOSE 8999

# 容器健康檢查
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8999/api/health || exit 1

# 啟動命令 (以 web_ui/app.py 啟動服務)
CMD ["python", "web_ui/app.py"]
