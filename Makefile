PY ?= .venv/bin/python

.PHONY: reproduce test clean install

install:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

test:
	$(PY) -m pytest tests/ -q

reproduce:
	$(PY) experiments/exp1_distortion.py
	$(PY) experiments/exp2_innerproduct.py
	$(PY) experiments/exp3_baselines.py
	$(PY) experiments/exp4_dimsweep.py
	$(PY) experiments/exp5_nnrecall.py
	$(PY) experiments/exp6_kvcache.py
	$(PY) experiments/exp7_hadamard.py

clean:
	rm -rf results/figures/* results/data/*
