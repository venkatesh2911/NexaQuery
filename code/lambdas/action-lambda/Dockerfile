# Base image pinned by multi-arch index digest for reproducible, tamper-evident builds.
# Dependabot (docker ecosystem) keeps this digest current -- see .github/dependabot.yml.
FROM public.ecr.aws/lambda/python:3.15@sha256:ff118eaa5fb0e4a322ae28c5b8a7337f5396eaca5f34d613b904b444f8a32dc0

COPY requirements.txt ${LAMBDA_TASK_ROOT}/

# Single layer: upgrade build tooling, then install pinned runtime dependencies.
# Embeddings and LLM inference are served by the Bedrock API (llama-index-embeddings-bedrock
# / llama-index-llms-bedrock), so no local model runtime (torch) is required.
RUN pip install --upgrade pip setuptools wheel --no-cache-dir \
    && pip install -r requirements.txt --no-cache-dir

COPY . ${LAMBDA_TASK_ROOT}

HEALTHCHECK --interval=600s --timeout=2s --retries=12 \
    CMD ["cat", "requirements.txt"]
USER 1001
CMD ["index.get_response"]
