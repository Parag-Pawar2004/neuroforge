FROM python:3.12-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 NEUROFORGE_HOME=/data
COPY pyproject.toml README.md ./
COPY src ./src
COPY web ./web
COPY examples ./examples
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch \
 && pip install ".[server,hpo,explain,llm,science]"
EXPOSE 8000
VOLUME /data
# PORT is set by hosts such as Render, Railway, Fly.io and Hugging Face Spaces; defaults to 8000
CMD ["sh", "-c", "neuroforge serve --host 0.0.0.0 --port ${PORT:-8000}"]
