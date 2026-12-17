# Twin Desk: API + web UI + both models in one CPU-only image.
# python:3.13-slim, pinned by digest (same digest as the other course images).
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

COPY --from=ghcr.io/astral-sh/uv:0.13.7@sha256:96f40d3904aad8d0bd010539001d36c8e2188b981e1334471a90c4a1d93bb490 /uv /usr/local/bin/

WORKDIR /app
ENV PYTHONUNBUFFERED=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" HF_HOME=/opt/hf OMP_NUM_THREADS=2

# Dependencies first (cached layer). uv.lock pins the CPU-only torch wheel for Linux, so no CUDA libraries come along.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Bake the two pinned models into the image: copied from the local Hugging Face cache (hf-cache/, git-ignored; filled by
# a normal run of the app, the revisions are the pinned ones in src/config.py). Copying beats downloading inside the build,
# which proved flaky on this Docker VM. The container then runs offline on a read-only filesystem.
COPY hf-cache/hub /opt/hf/hub
RUN HF_HUB_OFFLINE=1 python - <<'PY'
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys; sys.path.insert(0, "/app")
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41", device="cpu")
AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct", revision="12fd25f77366fa6b3b4b768ec3050bf629380bac")
AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct", revision="12fd25f77366fa6b3b4b768ec3050bf629380bac")
print("models load offline from the baked cache")
PY

# The trained adapter (1.8 MB, git-ignored, built by `python -m src train`) is copied in from the build context.
# Its provenance record is checked at start-up of the first live answer against data/ and the pinned base model.
COPY artifacts/support-lora-adapter ./artifacts/support-lora-adapter
COPY src ./src
COPY web ./web
COPY data ./data
COPY reports ./reports
RUN uv sync --frozen --no-dev

# A normal user; nothing is written at run time except /tmp (tmpfs).
RUN useradd --create-home --uid 10001 twin && chmod -R a+rX /opt/hf /app
USER twin

ENV HOST=0.0.0.0 PORT=8828 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TWIN_IDLE_SECONDS=600
EXPOSE 8828
# Plain bash probe (no Python start-up): stays green on a busy Docker VM. /healthz never loads a model.
HEALTHCHECK --interval=30s --timeout=30s --start-period=60s --retries=5 \
  CMD ["bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/8828 && printf 'GET /healthz HTTP/1.0\\r\\nHost: 127.0.0.1\\r\\n\\r\\n' >&3 && head -c 12 <&3 | grep -q ' 200'"]
CMD ["python", "-m", "src", "serve"]
