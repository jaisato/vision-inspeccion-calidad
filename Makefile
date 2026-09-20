.PHONY: install lint test run up down logs demo dataset

install:
	pip install -r requirements-dev.txt

lint:
	ruff check .

test:
	pytest -v

run:                ## API local sin Docker
	PYTHONPATH=src uvicorn vision.api.main:app --reload --port 8030

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f --tail 100

demo:               ## Genera una pieza con defectos y la inspecciona
	PYTHONPATH=src python -c "from vision.synthetic import generate_sample, encode_png; open('/tmp/pieza.png','wb').write(encode_png(generate_sample('both', seed=7)[0]))"
	curl -s -X POST http://localhost:8030/inspect -F "file=@/tmp/pieza.png" | python -m json.tool

dataset:            ## Dataset sintetico formato YOLO para entrenar el backend ONNX
	PYTHONPATH=src python scripts/generate_dataset.py --out data/dataset --train 400 --val 100
