FROM mambaorg/micromamba:2.0

LABEL org.opencontainers.image.title="Energyinator" \
      org.opencontainers.image.description="Hybrid 3-tier framework for conformational sampling (RDKit), semiempirical screening (GFN-xTB), and quantum chemistry (Psi4)" \
      org.opencontainers.image.source="https://github.com/sirfilips/energy-inator" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.authors="Filippo Zanardi"

# Install conda-forge dependencies in a cached layer before copying app source
COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml \
    && micromamba clean --all --yes

ARG MAMBA_DOCKERFILE_ACTIVATE=1

WORKDIR /app
COPY --chown=$MAMBA_USER:$MAMBA_USER . /app

RUN pip install --no-deps --no-cache-dir -e . \
    && mkdir -p /app/output /tmp/psi4_scratch /var/tmp/psi4_scratch

ENV PSI_SCRATCH=/tmp/psi4_scratch \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD /opt/conda/bin/python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=3)" || exit 1

ENTRYPOINT ["/usr/local/bin/_entrypoint.sh"]
CMD ["energyinator-gui", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
