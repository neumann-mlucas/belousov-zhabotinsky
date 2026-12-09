default:
    @just --list --unsorted

# Install deps from uv.lock
sync:
    uv sync

# Re-resolve and update uv.lock
lock:
    uv lock

# Run the ASCII renderer
run *ARGS:
    uv run belousov-zhabotinsky {{ARGS}}

test *ARGS:
    uv run pytest {{ARGS}}

lint:
    uv run ruff check .
    uv run ruff format --check .
    uv run mypy

fmt:
    uv run ruff format .
    uv run ruff check --fix .

# Done-gate for humans, agents, and CI
check: lint test
