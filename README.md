# Expense Reimbursement AI Agent

An AI agent that turns a pile of receipts (PDFs + images) into a clean,
categorized expense report in Excel. It reads each receipt with an LLM —
OCR + text models for PDFs, vision models for images — extracts the date,
amount, location, and purpose, classifies each item into reimbursement
categories, and exports a `summary` + `details` spreadsheet.

Works with multiple LLM providers (OpenAI / Gemini / DeepSeek / Qwen) and
ships with both a command-line tool and a Streamlit web app.

## Features

- 📄 **PDF pipeline** — OCR (Tesseract) → text LLM extraction
- 🖼️ **Image pipeline** — receipts go straight to a vision LLM
- 🤖 **Multi-provider** — GPT, Gemini, DeepSeek, Qwen; text and vision providers can differ
- 🏷️ **Auto-categorization** — each item mapped to broad categories and reimbursement types
- 🌐 **Auto-translation** — non-English purposes are translated to English
- 📊 **Excel output** — `summary` (totals per type) + `details` (line items)
- 🖥️ **Two interfaces** — CLI (`main.py`) and web UI (`web_app.py`)

## Requirements

- Python 3.10+
- System dependencies for OCR / PDF rendering:
  - **macOS:** `brew install tesseract poppler`
  - **Ubuntu/Debian:** `sudo apt-get install tesseract-ocr poppler-utils`
- An API key for at least one supported LLM provider

## Setup

```bash
git clone https://github.com/<your-username>/Expense-Reimbursement-AI-Agent.git
cd Expense-Reimbursement-AI-Agent

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then fill in your API key(s)
```

## Usage

### CLI

```bash
# Single PDF
python main.py --pdf receipt.pdf --provider gpt

# A whole folder of PDFs + images
python main.py --folder ./receipts --provider gpt

# Use a different vision model for images
python main.py --folder ./receipts --provider deepseek --vision-provider gpt

# Custom output path + debug dump of raw LLM JSON
python main.py --folder ./receipts --output report.xlsx --debug-dir ./debug_out
```

Providers: `gpt`, `gemini`, `deepseek`, `qwen`. DeepSeek is text-only
(use `gpt`, `gemini`, or `qwen` for image receipts).

### Web app

```bash
streamlit run web_app.py
```

Upload a ZIP of receipts (or point to a local folder), pick the text/vision
providers, optionally paste your own API keys in the sidebar, then download
the resulting Excel.

There's also a `Makefile` with shortcuts: `make install`, `make run-folder FOLDER=...`, `make run-web`.

## Configuration

All settings are read from environment variables (see `.env.example`).
For each provider you can override the model, base URL, and temperature —
e.g. `OPENAI_MODEL`, `OPENAI_BASE_URL`, `OPENAI_TEMPERATURE`.

## Project structure

| File | Responsibility |
|------|----------------|
| `main.py` | CLI entry point |
| `web_app.py` | Streamlit web UI |
| `config.py` | Provider/model configuration from env |
| `llm_client.py` | HTTP clients for each LLM provider (text + vision) |
| `parsing.py` | Prompts, categories, and LLM-output → records |
| `ingestion.py` | Discover receipt files; PDF → image helpers |
| `pdf_text.py` | OCR / text extraction for PDFs |
| `export_excel.py` | Build the Excel report |

## Notes

- `.env` and any local receipt data are git-ignored — keep your keys and
  personal receipts out of the repository.
- Extraction quality depends on the LLM and receipt legibility; review the
  generated report before submitting.

## License

[MIT](LICENSE)
