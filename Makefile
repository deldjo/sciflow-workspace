.PHONY: help install test calibrate eval clean fmt

help:
	@echo "make install    安装（可编辑模式）"
	@echo "make test       跑测试（含 reset 确定性硬门禁）"
	@echo "make calibrate  用三档样本反向验证 rubric"
	@echo "make eval       跑基线评测（stub 模型）"
	@echo "make clean      清理缓存"

install:
	pip install -e ".[dev]"

test:
	python -m pytest tests/ -v

calibrate:
	python -m sciflow.calibrate --tasks tasks/ -v

eval:
	python -m sciflow.eval --tasks tasks/ --model stub --out export/out

clean:
	rm -rf .pytest_cache .workdir export/out
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
