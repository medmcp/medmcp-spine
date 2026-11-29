# syntax=docker/dockerfile:1
#
# medmcp-spine — whole-spine segmentation (SPINEPS) as a fixed-environment MCP
# stdio server. GPU (torch, cu128). Launched by the core via
# `docker run -i --device nvidia.com/gpu=<idx>`, with the workspace bind-mounted
# at the same absolute path as on the host (path parity), so the paths the agent
# sees are valid verbatim in here.
#
# Runtime is OFFLINE: every model is baked at build time. The bake plan comes
# from src/medmcp_spine/tools/models.py, which is also what the tools offer, so
# the image cannot ship a different set than it advertises.
ARG BASE_IMAGE=medmcp-base:dev
FROM ${BASE_IMAGE} AS runtime

# Stack metadata for one-click install/discovery (read via `docker inspect`,
# never by executing the image). tool_timeout_sec is kept in step with
# server_config() and tools/segmentation.SUBPROCESS_TIMEOUT_SEC; a test checks
# that all three agree.
LABEL org.medmcp.stack='{"name": "medmcp-spine", "gpu": true, "tool_timeout_sec": 1800, "skills_path": "/app/src/medmcp_spine/skills"}'

# What this image is: the stack version (pyproject's, passed in by the image workflow)
# and the commit it was built from, as the standard OCI labels. A local build without
# the build args says so instead of claiming a version.
ARG STACK_VERSION=0.0.0+local
ARG VCS_REF=unknown
LABEL org.opencontainers.image.version="${STACK_VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.source="https://github.com/medmcp/medmcp-spine"

# libgomp1 is needed by the OpenMP paths in torch, antspyx and SimpleITK.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# antspyx (pinned to 0.6.3 by SPINEPS) publishes x86_64 wheels only, so on arm64
# it is compiled from its sdist, which builds ITK+ANTs via CMake and needs a full
# C++ toolchain (without it: "CMAKE_CXX_COMPILER not set, after EnableLanguage").
# The published image is amd64-only today (see .github/workflows/images.yml), so
# this block is inert there; it stays so that enabling the arm64 leg is a
# workflow change rather than a Dockerfile change.
RUN if [ "$(dpkg --print-architecture)" = "arm64" ]; then \
        apt-get update && \
        apt-get install -y --no-install-recommends \
            build-essential cmake git python3-dev \
            zlib1g-dev libpng-dev libjpeg-dev libtiff-dev && \
        rm -rf /var/lib/apt/lists/*; \
    fi

# Trust extra CA certs at build time behind a TLS-intercepting (MITM) proxy so
# uv and the weight downloads get through it. Drop the proxy root CA as a *.crt
# into ./certs/ (gitignored; empty = no-op). UV_NATIVE_TLS makes uv use the
# system trust store. Runtime is offline, so none of this applies in production.
COPY certs/ /usr/local/share/ca-certificates/medmcp-extra/
RUN update-ca-certificates
ENV UV_NATIVE_TLS=1

# SPINEPS downloads its weights with urllib (system trust store) and TPTBox's
# VibeSeg downloader uses requests, which trusts certifi's bundle instead, so
# both need pointing at the updated bundle. Harmless without a proxy CA.
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt \
    CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt

WORKDIR /app

# On arm64 the dependency layer compiles antspyx (ITK+ANTs), which by default
# runs one compile job per core. ITK's template-heavy translation units are
# memory-hungry, so on a small runner the peak exceeds RAM and the job is killed
# with no diagnostic at all. Left unset for local builds; CI caps it.
ARG CMAKE_BUILD_PARALLEL_LEVEL=""

# Dependencies first, from the committed lock, so a code change does not
# reinstall the multi-gigabyte torch/CUDA stack. The uv cache must be a cache
# mount: under UV_LINK_MODE=copy (set in the base) a baked cache would duplicate
# the whole dependency tree in the image.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project \
 && find /app/.venv -name '__pycache__' -type d -prune -exec rm -rf {} + \
 && find /app/.venv -name '*.a' -delete

# Where the weights live, set before the bake so the bake writes exactly where
# inference reads. get_mri_segmentor_models_dir() raises FileNotFoundError if the
# directory named here does not exist, hence the mkdir before any getter call.
# VIBESEG_WEIGHTS_PATH keeps the crop weights out of site-packages (their default
# home) so the final `uv sync` cannot disturb them. nnU-Net insists its own env
# vars exist even for pure inference, and wants them writable.
# SPINEPS_NO_CITATION_REMINDER keeps the rich citation banner, and its atexit
# repeat, out of the captured subprocess output.
ENV SPINEPS_SEGMENTOR_MODELS=/opt/spineps-models \
    VIBESEG_WEIGHTS_PATH=/opt/vibeseg-models \
    SPINEPS_NO_CITATION_REMINDER=1 \
    nnUNet_raw=/tmp/nnunet/raw \
    nnUNet_preprocessed=/tmp/nnunet/preprocessed \
    nnUNet_results=/tmp/nnunet/results

# GitHub release downloads intermittently answer 5xx. Retry with linear backoff,
# once per model, so a failure re-fetches one archive rather than restarting a
# five-gigabyte layer.
RUN printf '%s\n' '#!/bin/sh' \
      'n=0' \
      'until "$@"; do' \
      '  n=$((n+1))' \
      '  [ "$n" -ge 5 ] && { echo "retry: failed after $n attempts: $*" >&2; exit 1; }' \
      '  echo "retry: attempt $n failed; sleeping $((n*15))s" >&2' \
      '  sleep $((n*15))' \
      'done' \
    > /usr/local/bin/retry && chmod +x /usr/local/bin/retry

# Bake the weights. Only the registry module and the two build scripts are copied
# in, ahead of the rest of the source, so this layer's cache key is those three
# files: editing a tool does not re-download five gigabytes.
COPY src/medmcp_spine/tools/models.py /tmp/models_probe.py
COPY scripts/bake_one.py scripts/verify_bake.py /tmp/
RUN mkdir -p "${SPINEPS_SEGMENTOR_MODELS}" "${VIBESEG_WEIGHTS_PATH}" \
 && /app/.venv/bin/python -c "import importlib.util as u, sys; s = u.spec_from_file_location('p', '/tmp/models_probe.py'); m = u.module_from_spec(s); s.loader.exec_module(m); sys.stdout.write(''.join('%s\t%s\t%s\n' % (x['phase'], x['model_id'], x['dataset_id'] or 0) for x in m.weight_specs()))" > /tmp/bake.tsv \
 && cat /tmp/bake.tsv \
 && while IFS="$(printf '\t')" read -r phase model_id dataset_id; do \
        echo "--- baking ${phase}/${model_id}"; \
        retry /app/.venv/bin/python /tmp/bake_one.py "${phase}" "${model_id}" "${dataset_id}" \
            || exit 1; \
    done < /tmp/bake.tsv \
 && /app/.venv/bin/python /tmp/verify_bake.py \
 && rm -f /tmp/bake.tsv /tmp/models_probe.py /tmp/bake_one.py /tmp/verify_bake.py \
 && du -sh "${SPINEPS_SEGMENTOR_MODELS}" "${VIBESEG_WEIGHTS_PATH}"

# The project itself, last, so the layers above stay cached across code changes.
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev \
 && find /app/.venv -name '__pycache__' -type d -prune -exec rm -rf {} + \
 && find /app/.venv -name '*.a' -delete

ENV PATH=/app/.venv/bin:$PATH \
    UV_NO_SYNC=1

# TPTBox resolves the VibeSeg crop weights in two places, and only one of them
# honours ${VIBESEG_WEIGHTS_PATH}: auto_download.get_weights_dir() reads the env
# var, which is where the bake above landed, while
# inference_nnunet.run_inference_on_file() globs a hardcoded
# <TPTBox>/segmentation/nnUNet/nnUNet_results and re-raises the StopIteration from
# its own glob when that directory is missing -- surfacing as "coroutine raised
# StopIteration" on the first CT, whose semantic model makes the crop mandatory.
# Point the loader's path at the baked weights -- here rather than in the bake
# layer, because this is after the last `uv sync` that can touch site-packages --
# and assert the loader's own globs resolve, so a TPTBox release that moves the
# path fails the build instead of the first CT.
RUN TPTBOX_NNUNET="$(/app/.venv/bin/python -c "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('TPTBox').origin).parent / 'segmentation' / 'nnUNet')")" \
 && mkdir -p "${TPTBOX_NNUNET}" \
 && ln -sfn "${VIBESEG_WEIGHTS_PATH}" "${TPTBOX_NNUNET}/nnUNet_results" \
 && /app/.venv/bin/python -c "from medmcp_spine.tools.models import baked_models; from TPTBox.segmentation.VibeSeg.inference_nnunet import _model_path_ as loader_dir; ids = [m['dataset_id'] for m in baked_models() if m['phase'] == 'crop']; found = {i: sorted(f.name for d in loader_dir.glob('*%03d*' % i) for f in list(d.glob('*__nnUNet*ResEnc*')) + list(d.glob('*__nnUNetPlans*'))) for i in ids}; assert all(found.values()), 'the crop loader reads %s and finds no model folder there for dataset(s) %s; every CT call would fail' % (loader_dir, [i for i, f in found.items() if not f]); print('crop weights visible to the loader:', loader_dir, found)"

# Smoke test inside the image rather than in CI: at 16.7 GB this image cannot be
# `load:`ed onto a runner alongside its own build cache, so a broken import, a
# missing skills directory or an unbaked model has to fail the build instead.
RUN /app/.venv/bin/python -c "import asyncio, pathlib; from medmcp_spine.server import mcp, server_config; names = {t.name for t in asyncio.run(mcp.list_tools())}; assert {'segment_spine', 'list_spine_models', 'list_spine_labels'} <= names, names; cfg = server_config(); assert cfg['tool_timeout_sec'] == 1800.0, cfg; assert pathlib.Path(str(cfg['skills_path'])).is_dir(), cfg; print('tools:', sorted(names))" \
 && /app/.venv/bin/python -c "from medmcp_spine.tools.catalog import list_spine_models; r = list_spine_models(); assert r['weights_present'], r; assert not r['warnings'], r['warnings']; print('baked:', [m['model_id'] for m in r['available']])"

# tini reaps the worker pools nnU-Net leaves behind and forwards signals; stdio
# passes through.
ENTRYPOINT ["tini", "--", "medmcp-spine"]
