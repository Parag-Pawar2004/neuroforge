FROM python:3.12-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 NEUROFORGE_HOME=/data
COPY pyproject.toml README.md ./
COPY src ./src
COPY web ./web
COPY examples ./examples
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch \
 && pip install ".[server,hpo,explain,llm]"
EXPOSE 8000
VOLUME /data
CMD ["neuroforge", "serve", "--host", "0.0.0.0", "--port", "8000"]
