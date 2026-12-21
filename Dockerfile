FROM ubuntu:26.04 AS upstream

RUN --mount=type=cache,target=/var/lib/apt/lists \
    --mount=type=cache,target=/var/cache,sharing=locked \
    apt-get update \
    && apt-get upgrade --yes \
    && ln -fs /usr/share/zoneinfo/Etc/UTC /etc/localtime \
    && DEBIAN_FRONTEND=noninteractive TZ=Etc/UTC apt-get install --assume-yes --no-install-recommends tzdata

FROM upstream AS base-all
SHELL ["/bin/bash", "-o", "pipefail", "-cux"]

RUN --mount=type=cache,target=/var/lib/apt/lists \
    --mount=type=cache,target=/var/cache,sharing=locked \
    apt-get update \
    && apt-get install --assume-yes --no-install-recommends fonts-dejavu-core gnupg python-is-python3 python3-pip python3-venv \
    && python3 -m venv /venv

ENV PATH=/venv/bin:$PATH

FROM base-all AS poetry

ENV POETRY_DYNAMIC_VERSIONING_BYPASS=0.0.0.dev
WORKDIR /tmp
COPY requirements.txt ./
RUN --mount=type=cache,target=/root/.cache \
    python3 -m pip install --disable-pip-version-check --requirement=requirements.txt \
    && rm requirements.txt

COPY poetry.lock pyproject.toml ./
RUN poetry export --extras=process --output=requirements.txt \
    && poetry export --with=dev --output=requirements-dev.txt

RUN --mount=type=cache,target=/var/lib/apt/lists \
    --mount=type=cache,target=/var/cache,sharing=locked \
    apt-get update \
    && apt-get install --assume-yes --no-install-recommends curl

FROM base-all AS base-dist

RUN --mount=type=cache,target=/var/lib/apt/lists \
    --mount=type=cache,target=/var/cache,sharing=locked \
    apt-get update \
    && apt-get install --assume-yes --no-install-recommends \
        graphicsmagick pdftk-java \
        tesseract-ocr tesseract-ocr-fra tesseract-ocr-deu tesseract-ocr-eng \
        libimage-exiftool-perl software-properties-common ghostscript optipng pngquant libzbar0

RUN --mount=type=cache,target=/root/.cache \
    --mount=type=bind,from=poetry,source=/tmp,target=/requirements \
    apt-get update \
    && apt-get install --assume-yes --no-install-recommends build-essential python3-dev libsane-dev \
    && python3 -m pip install '--only-binary=:all:' --no-binary=python-sane --disable-pip-version-check --no-deps --requirement=/requirements/requirements.txt \
    && python3 -m pip freeze > /requirements.txt \
    && mkdir -p /source /destination /scan-codes \
    && chown ubuntu:ubuntu /source /destination /scan-codes \
    && apt-get remove --assume-yes build-essential python3-dev libsane-dev \
    && apt-get autoremove --assume-yes

VOLUME /source \
    /destination \
    /scan-codes

WORKDIR /opt

ARG VERSION
ENV VERSION=$VERSION

FROM base-dist AS tests-dist

RUN --mount=type=cache,target=/var/lib/apt/lists \
    --mount=type=cache,target=/var/cache,sharing=locked \
    apt-get update \
    && apt-get install --assume-yes --no-install-recommends poppler-utils ghostscript graphviz

RUN --mount=type=cache,target=/root/.cache \
    --mount=type=bind,from=poetry,source=/tmp,target=/tmp \
    python3 -m pip install --disable-pip-version-check --no-deps --requirement=/tmp/requirements-dev.txt

FROM base-dist AS base

COPY scan_to_paperless scan_to_paperless/
COPY pyproject.toml README.md ./
RUN --mount=type=cache,target=/root/.cache \
    python3 -m pip install --disable-pip-version-check --no-deps --editable . \
    && pip freeze --all > /requirements.txt

ENV SCHEMA_BRANCH=master

# Writable paths that do not depend on the runtime user: with `--user=<uid>` and an
# uid absent from /etc/passwd, Docker may leave HOME unset or point to /.
ENV HOME=/home/ubuntu \
    XDG_CONFIG_HOME=/home/ubuntu/.config \
    HF_HOME=/home/ubuntu/.cache/huggingface \
    MPLCONFIGDIR=/home/ubuntu/.matplotlib

RUN chmod -R 0777 /home/ubuntu

CMD ["scan-process"]

USER ubuntu

FROM upstream AS tests-node-modules

SHELL ["/bin/bash", "-o", "pipefail", "-cux"]

WORKDIR /src

RUN --mount=type=cache,target=/var/lib/apt/lists \
    --mount=type=cache,target=/var/cache,sharing=locked \
    apt-get update \
    && apt-get install --assume-yes --no-install-recommends npm curl ca-certificates

FROM tests-dist AS tests

SHELL ["/bin/bash", "-o", "pipefail", "-cux"]

COPY pyproject.toml poetry.lock README.md ./
COPY scan_to_paperless/__init__.py scan_to_paperless/
RUN --mount=type=cache,target=/root/.cache \
    python3 -m pip install --disable-pip-version-check --no-deps --editable .

RUN --mount=type=cache,target=/var/lib/apt/lists \
    --mount=type=cache,target=/var/cache,sharing=locked \
    apt-get update \
    && apt-get install --assume-yes --no-install-recommends npm \
        libatk1.0-0t64 libatk-bridge2.0-0t64 libcups2t64 libdrm2 libxkbcommon0 \
        libxcomposite1 libxdamage1 libxrandr2 libgbm1 libasound2t64 \
        libpango-1.0-0 libcairo2 libxfixes3 libxshmfence1 libxxf86vm1 \
        libxcb-shm0 libxcb-dri3-0 libxcb-glx0 libegl1 libgl1 \
        libgtk-3-0t64 libgdk-pixbuf-2.0-0 libnss3 libnspr4 \
        unzip

COPY . ./

FROM base AS all

USER root

RUN --mount=type=cache,target=/var/lib/apt/lists \
    --mount=type=cache,target=/var/cache,sharing=locked \
    apt-get update \
    && apt-get install --assume-yes --no-install-recommends tesseract-ocr-all

USER ubuntu
