FROM ubuntu:24.04
ARG UID=1000
ARG GID=1000
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    git \
    python3 \
    && rm -rf /var/lib/apt/lists/*

# Safely handle the ubuntu user
RUN if getent passwd ubuntu; then userdel -f ubuntu; fi && \
    if getent group ubuntu; then groupdel ubuntu; fi && \
    groupadd -g "$GID" ubuntu && \
    useradd -m -u "$UID" -g "$GID" ubuntu

USER ubuntu

# Install current stable Rust via rustup (Ubuntu 24.04 apt rustc is too old for PyO3/Cargo.lock v4)
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
# Install uv for the ubuntu user
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

ENV PATH="/home/ubuntu/.cargo/bin:/home/ubuntu/.local/bin:${PATH}"

WORKDIR /app
