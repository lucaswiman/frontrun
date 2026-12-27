.PHONY: test clean docs docs-clean docs-html docs-clean-build lint type-check check test-integration test-e2e screenshot build-io
.PRECIOUS: .venv-% .venv-%/bin/activate

# Python versions to test
PYTHON_VERSIONS := 3.14t 3.15t 3.11 3.12 3.13 3.14 3.15

PYTEST_ARGS?=--tb=short -v

# Virtual environment setup
VENV_BIN := .venv-3.14/bin/

# Rust source files in dpor crate (PyO3 extension)
DPOR_RUST_SOURCES := $(wildcard crates/dpor/src/*.rs) crates/dpor/Cargo.toml Cargo.toml Cargo.lock

# Rust source files in io crate (LD_PRELOAD library)
IO_RUST_SOURCES := $(wildcard crates/io/src/*.rs) crates/io/Cargo.toml crates/io/Cargo.lock Cargo.toml

# Use local caches for sandboxed environments
export CARGO_HOME := $(CURDIR)/.cargo-cache
export UV_CACHE_DIR := $(CURDIR)/.uv-cache

# Pattern rule for creating version-specific virtualenvs
# uv permits free-threaded interpreters for normal 3.14+ requests. Install the
# regular build first: +gil selects installed interpreters but cannot resolve
# a managed download directly.
.venv-%:
	$(if $(filter 3.14 3.15,$*),uv python install --no-bin $*)
	uv venv .venv-$* --python=$(if $(filter 3.14 3.15,$*),$*+gil,$*)

# Pattern rule for installing dependencies in version-specific virtualenvs
.venv-%/bin/activate: .venv-% pyproject.toml
	uv pip install -e .[dev] --python=$(CURDIR)/.venv-$*/bin/python
	touch $(CURDIR)/.venv-$*/bin/activate

# Build the DPOR Rust extension for a specific Python version.
# Uses maturin to compile the PyO3 extension module and install it into
# the version-specific virtualenv. Rebuilds when Rust source files change.
build-dpor-%: .venv-%/bin/activate $(DPOR_RUST_SOURCES)
	uv pip install "maturin>=1.15,<2.0" --python=$(CURDIR)/.venv-$*/bin/python
	VIRTUAL_ENV=$(CURDIR)/.venv-$* $(CURDIR)/.venv-$*/bin/maturin develop --release

# Build the LD_PRELOAD I/O interception library (pure Rust cdylib, no Python).
# Copies the built .so into the frontrun package so the CLI can find it.
# crates/io is a standalone workspace (see crates/io/Cargo.toml and issue #246),
# so it is built by manifest path and its artifacts land under crates/io/target
# unless CARGO_TARGET_DIR or CARGO_BUILD_TARGET overrides it.
build-io: $(IO_RUST_SOURCES)
	cargo build --release --manifest-path crates/io/Cargo.toml $(if $(CARGO_BUILD_TARGET),--target $(CARGO_BUILD_TARGET))
	@target_dir="$(or $(CARGO_TARGET_DIR),crates/io/target)"; \
	triple="$(CARGO_BUILD_TARGET)"; \
	if [ -n "$$triple" ]; then \
		release_dir="$$target_dir/$$triple/release"; \
	else \
		release_dir="$$target_dir/release"; \
	fi; \
	if [ -f "$$release_dir/libfrontrun_io.so" ]; then \
		cp "$$release_dir/libfrontrun_io.so" frontrun/libfrontrun_io.so; \
	elif [ -f "$$release_dir/libfrontrun_io.dylib" ]; then \
		cp "$$release_dir/libfrontrun_io.dylib" frontrun/libfrontrun_io.dylib; \
	else \
		echo "error: crates/io build did not produce libfrontrun_io.so or libfrontrun_io.dylib in $$release_dir" >&2; \
		exit 1; \
	fi

# Build integration test venv with redis, sqlalchemy, django, psycopg2, psycopg, flask-caching, asyncpg, greenlet
build-integration-%: build-dpor-%
	uv pip install redis sqlalchemy django psycopg2-binary "psycopg[binary]" flask flask-caching asyncpg greenlet --python=$(CURDIR)/.venv-$*/bin/python

# Build example venv with SQLAlchemy + psycopg2 for examples/orm_race.py
build-examples-%: build-dpor-%
	uv pip install sqlalchemy psycopg2-binary --python=$(CURDIR)/.venv-$*/bin/python

.PHONY: default-venv
default-venv: .venv-3.14/bin/activate


# Pattern rule for running the fast suite with specific Python versions.
# Integration and end-to-end tests have dedicated targets below, so exclude
# them here instead of repeating their expensive setup across every version.
test-%: build-dpor-% build-io
	PATH=$(CURDIR)/.venv-$*/bin:$$PATH $(CURDIR)/.venv-$*/bin/frontrun pytest $(PYTEST_ARGS) -m "not integration and not e2e"

# Main test target - runs tests for all Python versions
test: $(addprefix test-,$(PYTHON_VERSIONS))

# Integration tests (Redis, Postgres) for a specific Python version.
# Selected by @pytest.mark.integration tag. Redis tests require redis-server;
# ORM tests require Postgres (skipped if unavailable).
test-integration-%: build-integration-% build-io
	PATH=$(CURDIR)/.venv-$*/bin:$$PATH $(CURDIR)/.venv-$*/bin/frontrun pytest $(PYTEST_ARGS) -m integration

# Integration tests for all Python versions
test-integration: $(addprefix test-integration-,$(PYTHON_VERSIONS))

# End-to-end tests (spawn real subprocesses) for a specific Python version.
# Selected by @pytest.mark.e2e. Cross-process exploration uses stdlib sqlite3,
# so no external services are required.
test-e2e-%: build-dpor-% build-io
	PATH=$(CURDIR)/.venv-$*/bin:$$PATH $(CURDIR)/.venv-$*/bin/frontrun pytest $(PYTEST_ARGS) -m "e2e and not integration"

# End-to-end tests for all Python versions
test-e2e: $(addprefix test-e2e-,$(PYTHON_VERSIONS))

.PHONY: rebuild
rebuild:
	@bash scripts/rebuild.sh

lint: default-venv
	$(VENV_BIN)ruff check frontrun tests build_backend.py scripts docs/conf.py
	$(VENV_BIN)ruff format --check frontrun tests build_backend.py scripts docs/conf.py

type-check: default-venv
	$(VENV_BIN)pyright

check: lint type-check

# Read The Docs documentation targets
docs: docs-html
	@echo "Documentation built in docs/_build/html"

SPHINXBUILD ?= $(CURDIR)/.venv-3.14/bin/sphinx-build

docs-html:
	cd docs && $(MAKE) clean html SPHINXBUILD=$(SPHINXBUILD)

docs-clean:
	cd docs && rm -rf _build

docs-clean-build: docs-clean docs-html

# Take a screenshot of the dining philosophers deadlock diagram.
# Requires playwright: uv pip install playwright --python=.venv-3.14/bin/python
# and chromium: .venv-3.14/bin/python -m playwright install chromium
screenshot: build-dpor-3.14 build-io
	PATH=$(CURDIR)/.venv-3.14/bin:$$PATH $(CURDIR)/.venv-3.14/bin/frontrun $(CURDIR)/.venv-3.14/bin/python scripts/screenshot_deadlock.py

clean: docs-clean
	rm -rf __pycache__ .pytest_cache .ruff_cache .eggs *.egg-info dist build .uv-cache .venv $(addprefix .venv-,$(PYTHON_VERSIONS))
	rm -rf target crates/io/target .cargo-cache
	rm -f frontrun/libfrontrun_io.so frontrun/libfrontrun_io.dylib frontrun/_dpor*.so frontrun/_dpor*.pyd
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
