# syntax=docker/dockerfile:1.7

# Stage 1: Build single static-SQLite Rust binary (pure rustls, zero openssl-sys)
FROM rust:1.89-slim-bookworm AS builder

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends pkg-config build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY src ./src
COPY docs/schemas ./docs/schemas

RUN cargo build --release --locked --bin just-martin \
    && strip /build/target/release/just-martin

# Stage 2: Minimal hardened non-root runtime (<100MB)
FROM debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates tzdata \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 martin \
    && useradd --uid 10001 --gid 10001 --home-dir /app --shell /usr/sbin/nologin martin

WORKDIR /app

COPY --from=builder /build/target/release/just-martin /usr/local/bin/just-martin
COPY --chown=martin:martin config/model-quirks.example.json /app/config/model-quirks.example.json
COPY --chown=martin:martin data/persona /app/data/persona

RUN mkdir -p /app/data/memory /app/data/knowledge /app/data/stickers /app/config \
    && chown -R martin:martin /app

USER martin:martin

ENV RUST_LOG=info \
    JUST_MARTIN_WEBUI_ENABLED=1 \
    JUST_MARTIN_WEBUI_BIND=0.0.0.0:8787 \
    JUST_MARTIN_WEBUI_ALLOW_REMOTE=1

EXPOSE 8787
VOLUME ["/app/data", "/app/config"]

# Default to interactive WebUI + WebChat + 1-Key Setup Wizard.
# Override CMD with `just-martin serve telegram --webui` (or `onebot` / `discord`) when connecting IM adapters.
ENTRYPOINT ["just-martin"]
CMD ["dashboard", "--bind", "0.0.0.0:8787"]
