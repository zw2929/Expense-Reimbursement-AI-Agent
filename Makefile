# ==== config ====
PYTHON ?= python
PDF ?= "Receipts/2nd day hotel to NABS.pdf"
FOLDER ?= Receipts
PROVIDER ?= gpt
ENV_FILE ?= .env

# ==== virtualenv (可选，不需要可以删掉这一段) ====
VENV_DIR ?= .venv
VENV_BIN := $(VENV_DIR)/bin
PYTHON_VENV := $(VENV_BIN)/python
PIP_VENV := $(VENV_BIN)/pip

.PHONY: venv
venv:
	$(PYTHON) -m venv $(VENV_DIR)

.PHONY: install
install: venv
	$(PIP_VENV) install --upgrade pip
	$(PIP_VENV) install -r requirements.txt

# ==== run pipeline ====
# Example usage:
#   make install                             # 创建虚拟环境并安装依赖
#   make run PDF="Receipts_1/xxx.pdf" PROVIDER=deepseek
#   make run-folder FOLDER=Receipts_2 PROVIDER=deepseek
#   make run-web                              # 启动 Web UI（局域网可访问，他人可用自己的 API key）
#
# Single PDF (text extraction + OCR)
.PHONY: run
run:
	@echo "Using provider=$(PROVIDER), pdf=$(PDF)"
	$(PYTHON_VENV) main.py --pdf "$(PDF)" --provider $(PROVIDER)

# All files in folder (PDFs + PNG/JPG via vision LLM)
.PHONY: run-folder
run-folder:
	@echo "Using provider=$(PROVIDER), folder=$(FOLDER)"
	$(PYTHON_VENV) main.py --folder "$(FOLDER)" --provider $(PROVIDER)

# Web UI (bind 0.0.0.0 so others on LAN can use; they enter their own API keys in the app)
.PHONY: run-web
run-web:
	@echo "Starting Streamlit on 0.0.0.0 – others can open the Network URL shown below."
	$(PYTHON_VENV) -m streamlit run web_app.py --server.address 0.0.0.0

.PHONY: run-gpt run-gemini run-deepseek
run-gpt:
	$(MAKE) run PROVIDER=gpt
run-gemini:
	$(MAKE) run PROVIDER=gemini
run-deepseek:
	$(MAKE) run PROVIDER=deepseek

# ==== clean ====
.PHONY: clean
clean:
	rm -rf __pycache__ .pytest_cache .venv
	find . -name "*.pyc" -delete