.PHONY: install test demo calibrate baseline clean

install:
	pip install -e '.[dev]'

test:
	pytest -q

calibrate:
	evalgate calibrate demo/config.v1.yaml demo/human_labels.jsonl --out demo/calibration.heuristic.json

# Full offline demo: baseline, a bad prompt change (blocked), a good change (passes).
demo:
	rm -rf runs reports
	evalgate run demo/config.v1.yaml --name v1-baseline
	evalgate run demo/config.v2.yaml --name v2-friendly-prompt
	evalgate run demo/config.v3.yaml --name v3-multipart
	-evalgate compare runs/v1-baseline-*.json runs/v2-friendly-prompt-*.json --gate demo/gate.yaml \
	  --calibration demo/calibration.heuristic.json --report reports/v2-vs-v1.html --summary-md reports/v2-vs-v1.md
	evalgate compare runs/v1-baseline-*.json runs/v3-multipart-*.json --gate demo/gate.yaml \
	  --calibration demo/calibration.heuristic.json --report reports/v3-vs-v1.html --summary-md reports/v3-vs-v1.md

# Promote the current system to be the new baseline (commit the file afterwards).
baseline:
	rm -f runs/baseline-*.json
	evalgate run demo/config.v1.yaml --name baseline
	cp runs/baseline-*.json baselines/v1-baseline.json

clean:
	rm -rf runs reports .evalgate_cache .pytest_cache
