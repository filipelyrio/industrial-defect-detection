SHELL := /bin/bash
.PHONY: setup evaluate serve test

setup:
	uv sync
	.venv/bin/python scripts/prepare_data.py --data-dir data/NEU-DET --output data/prepared

evaluate:
	.venv/bin/python -m defect_vision.evaluate --prepared-dir data/prepared --output runs/neu_det

serve:
	.venv/bin/uvicorn defect_vision.api:app --host 127.0.0.1 --port 8000

test:
	.venv/bin/ruff check src tests scripts
	.venv/bin/ruff format --check src tests scripts
	.venv/bin/python -m pytest -q
