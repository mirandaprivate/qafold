# Reproducible Linux environment for the SwitchFold research artifact with QAFold and SPINFold.
#
# Build:
#   docker build -t qafold-artifact .
#
# Reproduce recorded paper tables and Figure 2:
#   docker run --rm -v "$PWD/docker-out:/out" qafold-artifact \
#     python3 -B artifact/pcs_comparison/paper.py --out /out/ccs-replay
#
# Run functional QAFold smoke test (current BLAKE3 source):
#   docker run --rm -v "$PWD/docker-out:/out" qafold-artifact \
#     python3 artifact/qafold_run.py smoke --output /out/smoke
#
# Check the binary implementation on an AVX2 and PCLMULQDQ host:
#   docker run --rm qafold-artifact cargo bench --locked --manifest-path spinfold/Cargo.toml
#
# Run native short-field QAFold unit tests:
#   docker run --rm qafold-artifact \
#     env RAYON_NUM_THREADS=2 cargo test --locked -p brakefold --lib qafold -- --test-threads=1

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    LC_ALL=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ca-certificates \
    curl \
    git \
    numactl \
    pkg-config \
    python3 \
    python3-pip \
    python3-venv \
    time \
    util-linux \
    && rm -rf /var/lib/apt/lists/*

# Pin the exact Rust nightly declared in rust-toolchain.toml.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain nightly-2026-03-21 \
    && rustc --version && cargo --version

WORKDIR /workspace

COPY artifact/requirements.txt /workspace/artifact/requirements.txt
RUN python3 -m venv "$VIRTUAL_ENV" \
    && pip install --no-cache-dir -r /workspace/artifact/requirements.txt

COPY . /workspace

CMD ["python3", "-B", "artifact/pcs_comparison/paper.py", "--out", "/tmp/ccs-replay"]
