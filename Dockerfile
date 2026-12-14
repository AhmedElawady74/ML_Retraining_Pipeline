FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d AS ml-runtime

ENV VIRTUAL_ENV=/opt/ml \
    PATH=/opt/ml/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python -m venv /opt/ml

COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    PIP_DEFAULT_TIMEOUT=60 python -m pip install -r /tmp/requirements.txt \
    && python -m pip check

WORKDIR /workspace
RUN mkdir -p /mlflow && chown -R 50000:0 /mlflow /workspace
USER 50000:0

FROM apache/airflow:2.10.5-python3.11@sha256:b16e19f925ae0dcabaa2271b37212891ed68bf74e26c2db61f46dddd7d502937 AS airflow-base
RUN python -m pip check

FROM airflow-base AS airflow-ml
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ml-runtime /opt/ml /opt/ml
USER airflow
RUN /opt/ml/bin/python -m pip check
