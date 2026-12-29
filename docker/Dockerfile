# syntax=docker/dockerfile:1
# Groove Match: the pose server (MediaPipe + GPU pose engines), the dance game's web pages and the Streamlit UI.
#
#   docker build -t groove-match -f docker/Dockerfile .
#
# Python packages: exactly the versions in docker/requirements.lock (tested on an RTX PRO 6000 Blackwell, CUDA 12.8
# wheels). Without internet access to download.pytorch.org, put the Linux cp312 wheels for torch 2.11.0+cu128 and
# torchvision 0.26.0+cu128 (and any others) in docker/wheels/ first: they are used before the indexes.
# Model weights are NOT in the image: MediaPipe's pose models are downloaded here (Apache-2.0); the GPU pose models
# and the avatars are downloaded by docker/entrypoint.sh on first start (tools/fetch_assets.py, see THIRD_PARTY.md).

FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY docker/ /tmp/docker/
# --no-deps: the lock file is complete (torch 2.11 pins an NCCL that is not published; 2.32.7 works)
RUN if ls /tmp/docker/wheels/torch-2.11.0+cu128-*.whl >/dev/null 2>&1; then SRC="--find-links /tmp/docker/wheels"; \
    else SRC="--extra-index-url https://download.pytorch.org/whl/cu128"; fi \
 && pip install --no-deps $SRC -r /tmp/docker/requirements.lock \
 && python -c "import torch, torchvision, onnxruntime; print('torch', torch.__version__)"

FROM python:3.12-slim
LABEL org.opencontainers.image.title="groove-match" \
      org.opencontainers.image.description="Groove Match dance game: live 3D pose on one camera (GPU), avatars, songs, RTX stage client" \
      org.opencontainers.image.source="https://github.com/SanaJayaKrishna/groove-match" \
      org.opencontainers.image.licenses="MIT"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    POSE_MODEL_DIR=/models HOME=/tmp USER=groove LOGNAME=groove PATH=/opt/venv/bin:$PATH
# libGL / glib for OpenCV; EGL / GLES for MediaPipe's optional GPU delegate
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 curl procps \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
RUN python -c "import torch, torchvision, onnxruntime, ultralytics, transformers, mediapipe, cv2, streamlit; print('torch', torch.__version__, 'opencv', cv2.__version__)"
# MediaPipe Pose Landmarker models (float16: lite, full, heavy), Apache-2.0
RUN mkdir -p /models/engines \
 && for m in lite full heavy; do \
      curl -fsSL -o /models/pose_landmarker_$m.task \
        https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_$m/float16/latest/pose_landmarker_$m.task; \
    done
# the project (not the build inputs in docker/wheels)
COPY LICENSE README.md THIRD_PARTY.md /app/
COPY .streamlit /app/.streamlit
COPY app /app/app
COPY client /app/client
COPY common /app/common
COPY isaac /app/isaac
COPY scripts /app/scripts
COPY server /app/server
COPY tests /app/tests
COPY tools /app/tools
COPY web /app/web
COPY docker/Dockerfile docker/entrypoint.sh docker/requirements.lock /app/docker/
WORKDIR /app
RUN chmod +x docker/entrypoint.sh scripts/*.sh
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s CMD curl -fs http://127.0.0.1:${GROOVE_API_PORT:-8521}/status >/dev/null || exit 1
ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["game"]
