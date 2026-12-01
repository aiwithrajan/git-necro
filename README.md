# GitNecro: Forensic Time-Travel Debugger

> A Probabilistic Guessing Brain Sewn onto a Deterministic Proving Body — Exhuming Culprit Commits from Raw `.git/objects`

## Quickstart

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev]"

# Run offline 5-screen Textual TUI demo (40-commit haunted checkout repo)
gitnecro --demo-offline

# Or serve in a browser via textual serve
textual serve "gitnecro --demo-offline"

# Run property-based zero-mutation tests
pytest tests/test_properties.py
```
