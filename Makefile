.PHONY: run test evaluate benchmark serve docker-build docker-run

run:
	uv sync --frozen --extra dev
	uv run --no-sync pytest -q
	uv run --no-sync quantforge evaluate --benchmark

test:
	uv run --no-sync pytest -v

evaluate:
	uv run --no-sync quantforge evaluate

benchmark:
	uv run --no-sync quantforge benchmark --out outputs/benchmark_results.json

serve:
	uv run --no-sync quantforge serve --host 127.0.0.1 --port 8000

docker-build:
	docker build -t quantforge:latest .

docker-run:
	docker run --rm --network none quantforge:latest
