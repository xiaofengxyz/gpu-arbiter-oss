# Contributing to gpu-arbiter

Thank you for your interest in contributing to `gpu-arbiter`!

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install ruff pytest
```

## Running Tests & Lint

```bash
python -m unittest discover -s tests -v
ruff check .
```

## Pull Request Guidelines

1. Keep PRs focused on a single feature, adapter, or bug fix.
2. Add or update async unit tests in `tests/` for any scheduling, proxy, or pool behavior changes.
3. Never commit real API keys, domains, IP addresses, or local machine paths.
4. Follow Google Python Style Guide conventions and include clear docstrings.
