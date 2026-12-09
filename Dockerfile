FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir --default-timeout=300 --retries=10 -r requirements.txt # chatgpt suggestion for timeout slow net connections
COPY . .
# Train everything once at build time (downloads the public dataset mirror).
# Comment this out and mount models/ + reports/ to skip the ~25 min run.
# RUN python scripts/run_all.py
EXPOSE 8000 8501
CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port 8000 & streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0"]
