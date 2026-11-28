.PHONY: setup test check

setup:
	uv venv --python 3.12 .venv
	uv pip install --python .venv\Scripts\python.exe -r requirements.txt

test:
	.venv\Scripts\python.exe -m unittest -v test_strategy_lab.py test_live_collector.py

check: test
	.venv\Scripts\python.exe verify_outputs.py
