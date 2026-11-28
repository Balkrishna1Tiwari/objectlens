.PHONY: install images index serve test export bench clean

install:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

images:
	.venv/bin/python scripts/fetch_images.py

index: images
	.venv/bin/python scripts/build_index.py

export:
	.venv/bin/python scripts/export_onnx.py

bench: export
	.venv/bin/python scripts/benchmark.py

serve:
	.venv/bin/uvicorn olens.api:app --reload --port 7872

test:
	.venv/bin/python -m pytest tests -q

clean:
	rm -rf data/index reports/benchmark.json weights/*.onnx
