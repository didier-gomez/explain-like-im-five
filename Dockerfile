FROM python:3.11-slim as base

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

WORKDIR /app

COPY requirements.txt .

RUN python -m venv $VIRTUAL_ENV \
    && pip install --no-cache-dir -r requirements.txt

RUN groupadd -r appuser && useradd -l -r -g appuser appuser
RUN mkdir /tmp/chroma_index && chown -R appuser:appuser /tmp/chroma_index /app

ENV HOME="/tmp"
USER appuser

COPY . .

ENTRYPOINT [ "streamlit", "run", "app.py", "--server.port=8080", "--server.address=0.0.0.0" ]