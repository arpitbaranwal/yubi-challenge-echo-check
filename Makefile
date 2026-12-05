PYTHON ?= python3
IMAGE_NAME ?= yubi-voice-verifier

.PHONY: run test bench serve docker-build docker-run

run:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OFFLINE_MODE=1 $(PYTHON) -m src.main run --calls 100000

test:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OFFLINE_MODE=1 $(PYTHON) -m pytest -v

bench:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OFFLINE_MODE=1 $(PYTHON) -m src.main run --calls 100000

serve:
	HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OFFLINE_MODE=1 $(PYTHON) -m src.main serve --host 0.0.0.0 --port 8000

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run:
	docker run --rm --network=none $(IMAGE_NAME)
