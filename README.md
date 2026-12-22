# RetailIQ

**Visual product search and demand forecasting for retail.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/Sonu-n-1/RetailIQ-Visual-Product-Search-and-Demand-Forecasting/actions/workflows/ci.yml/badge.svg)

RetailIQ finds similar products from a **photo or a sentence**, **forecasts demand four weeks ahead** for every product, and turns those forecasts into **stock-out and trend alerts**. A local LLM writes product descriptions and restock summaries from the structured data. Everything runs on a laptop with free, open-source tools.

<!-- Add your screenshots to docs/screenshots/ and delete the comment markers around the table:
| Overview | Product search |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Search](docs/screenshots/search.png) |
| **Demand forecast** | **Model performance** |
| ![Forecast](docs/screenshots/forecast.png) | ![Performance](docs/screenshots/performance.png) |
-->

## Features

- **Multimodal search:** query by photo or text, with colour, category and price filters.
- **4-week demand forecast** per product (one model per horizon), compared against a naive baseline.
- **Inventory intelligence:** weeks of cover, stock-out risk, trending items and slow movers.
- **LLM summaries** (LangChain + Ollama) with a template fallback, always labelled by source.
- **Dashboard** (Streamlit) with sidebar navigation, KPI cards with sparklines, and tables with product thumbnails, stock bars and trend lines. Only the selected page runs, so it stays fast.
- **REST API** (FastAPI) with the same search and forecast data.
- **Reproducible:** installable package with a `retailiq` command, SQL schema, tests, linting, Docker and CI.

## Architecture

```mermaid
flowchart LR
  A["Product photos + sales"] --> B["OpenCV<br/>quality, colour, crop"]
  B --> C["Embeddings<br/>CLIP or histogram fallback"]
  C --> D[("FAISS")]
  C --> E[("ChromaDB")]
  A --> F[("SQLite")]
  F --> G["SQL window-function features"]
  G --> H["Forecasting<br/>HGB, RF, LightGBM, LSTM"]
  H --> I["Stock-out risk and trends"]
  I --> J["Local LLM summaries"]
  D --> K["FastAPI"]
  E --> K
  I --> K
  J --> K
  K --> L["Streamlit dashboard"]
```

## Tech stack

| Area | Tools |
|---|---|
| Computer vision | OpenCV (quality checks, foreground crop, k-means colours) |
| Embeddings and search | CLIP (Hugging Face, PyTorch), FAISS, ChromaDB |
| Data and SQL | SQLite, pandas, NumPy, SQL window functions |
| Forecasting | scikit-learn, LightGBM, TensorFlow (LSTM), MLflow |
| LLM | LangChain, Ollama (`llama3.2:3b`) |
| Serving and tooling | FastAPI, Streamlit, Docker, GitHub Actions, pytest, Ruff |

## Quick start (step by step)

Requires Python 3.10 or newer. Run every command from the project folder (the one that contains `pyproject.toml`).

**Step 1. Create and activate a virtual environment**

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate          # macOS / Linux
.venv\Scripts\activate             # Windows (PowerShell or cmd)
```

Your prompt should now start with `(.venv)`.

**Step 2. Install the project**

```bash
pip install -e .
```

**Step 3. Build the demo data, search index and forecasts** (about one minute)

```bash
retailiq build --n-products 300 --embedder histogram
```

Wait for the line that starts with `Done.`. This creates a `data/` folder (git-ignored).

**Step 4. Start the dashboard**

```bash
streamlit run app/streamlit_app.py
```

It opens at `http://localhost:8501`. If Streamlit asks for an email on first launch, press Enter. Stop it with `Ctrl+C`. After a rebuild, refresh the browser page and the dashboard reloads the new data.

**Step 5. Start the API** (optional, in a second terminal with the environment activated)

```bash
uvicorn retailiq.api.main:app --reload
```

Interactive docs: `http://localhost:8000/docs`.

**Step 6. Run the tests** (optional)

```bash
pip install -e ".[dev]"
pytest -q
```

## Full version: real photos, CLIP search, LLM text

The quick start uses generated products and a simple OpenCV embedder. For the complete system, run these steps in order.

**Step 1. Install the full stack** (large download: PyTorch, TensorFlow and others)

```bash
pip install -e ".[ml]"
```

**Step 2. Download real product photos** (fast: streams only the images you need)

```bash
retailiq fetch-fashion --n-items 1500
```

This writes `data/fashion_subset/` (see [Real product photos](#real-product-photos) for the Kaggle alternative).

**Step 3. Build with CLIP embeddings and all forecasting models**

```bash
retailiq build --source fashion --n-products 1500 --embedder clip --models hgb,rf,lgbm --lstm
```

The first run downloads the CLIP model (about 600 MB) and takes several minutes. Embeddings are cached, so later builds are much faster. Use `--models hgb` for the quickest forecasting step.

**Step 4. Start the dashboard**

```bash
streamlit run app/streamlit_app.py
```

The sidebar should show `Embedder: clip`, `Vector store: FAISS + Chroma` and `Data: real photos, simulated sales`.

**Step 5. Compare experiments in MLflow** (optional)

```bash
mlflow ui --backend-store-uri sqlite:///data/artifacts/mlflow.db
```

Opens at `http://127.0.0.1:5000`.

**Step 6. Enable LLM-written text** (optional)

Install [Ollama](https://ollama.com), then run `ollama pull llama3.2:3b` and keep Ollama running. Descriptions and restock summaries then stream in word by word and are labelled "generated by local LLM"; otherwise a template is used. A small local model on a CPU can take 30 to 60 seconds for a summary.

## What to do next

1. **Explore the dashboard:** try text and photo search with filters, open a product's forecast, and read the stock-out risk table.
2. **Check model quality:** the *Model performance* tab shows search metrics and forecast error against the baseline.
3. **Use your own data:** load products, weekly sales and stock into the tables defined in `retailiq/sql/schema.sql`, then re-run the build stages.
4. **Add real sales data**, for example the H&M dataset, to replace the simulated sales.
5. **Deploy:** build the Docker image (see [Development](#development)) or host the dashboard on Streamlit Community Cloud.

## Command reference

| Command | Purpose |
|---|---|
| `retailiq build` | Generate or load data, enrich images, build indexes, train forecasts |
| `retailiq fetch-fashion` | Download a small subset of real product photos |
| `streamlit run app/streamlit_app.py` | Dashboard |
| `uvicorn retailiq.api.main:app` | REST API |

| `build` option | Meaning |
|---|---|
| `--source synthetic\|fashion` | Generated catalogue (default) or real photos |
| `--n-products N` | Number of products |
| `--embedder auto\|clip\|histogram` | `auto` uses CLIP when installed, otherwise an OpenCV colour-and-shape embedder (image search only; text queries then use keyword matching) |
| `--models hgb,rf,lgbm` | Forecasting models to tune and compare (default `hgb`, the fastest) |
| `--lstm` | Also train the TensorFlow LSTM |
| `--skip-forecast` | Build search only |
| `--dataset-dir PATH` | Folder with `styles.csv` and `images/` (default `data/fashion_subset`) |

## Real product photos

By default RetailIQ generates a synthetic catalogue so it runs offline. To use real photos from *Fashion Product Images (Small)*:

**Option A: fast download (recommended).** `retailiq fetch-fashion --n-items 1500` streams only the products you need from the Hugging Face mirror (requires `pip install -e ".[ml]"`), then `retailiq build --source fashion` picks them up automatically.

**Option B: full Kaggle download.** Download and unzip the [dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), then point at the folder that contains `styles.csv` and `images/`:

```bash
retailiq build --source fashion --dataset-dir <path-to-unzipped-folder> --n-products 1500 --embedder clip
```

The dataset has photos and metadata but no prices or sales, so **prices and sales are simulated** (seasonality follows the real `season` field).

## API

| Endpoint | Description |
|---|---|
| `GET /search/text?q=...&color=&category=&max_price=` | Text search with optional filters |
| `POST /search/image` | Search by uploaded photo |
| `GET /forecast/{product_id}` | Recent history and 4-week forecast |
| `GET /risk?n=10` | Products ranked by stock-out risk |
| `GET /describe/{product_id}` | Product description (LLM or template) |
| `GET /restock-summary` | Restock priorities summary |
| `GET /health` | Health check |

## Results

Reference run: 924 real product photos from *Fashion Product Images (Small)*, 104 weeks of **simulated** sales, CLIP ViT-B/32 embeddings. Forecast figures vary slightly between builds because the sales are randomly generated.

| Search (200 perturbed catalogue photos as queries) | Value |
|---|---|
| MRR (same category, colour and usage) | 0.95 |
| Category precision@1 | 0.97 |
| Recall@10 (exact item) | 0.99 |
| Query latency, FAISS vs ChromaDB | 0.13 ms vs 2.5 ms |

| Forecast horizon | Best model | WAPE reduction vs. "same as last week" baseline |
|---|---|---|
| 1 week | HistGradientBoosting | 20.4% |
| 2 weeks | HistGradientBoosting | 19.5% |
| 3 weeks | LightGBM | 19.5% |
| 4 weeks | LightGBM | 20.8% |

The best model per horizon is chosen by test-set WAPE among HistGradientBoosting, random forest and LightGBM. A TensorFlow LSTM trained for the 1-week horizon reaches WAPE 0.352 (MAE 2.03, RMSE 2.76, sMAPE 0.50); it is evaluated on slightly different windows, so treat the comparison with the tree models as approximate.

These results show that the pipeline works end to end. Search queries are perturbed versions of catalogue photos (brightness, crop, blur), so they measure retrieval robustness rather than performance on new shopper photos. Sales are simulated, so forecast accuracy does not describe real retail demand. Evaluation uses a time-based split with a gap equal to the horizon (no target overlap), `TimeSeriesSplit` for tuning, and WAPE rather than MAPE because weekly unit sales contain zeros.

## Project structure

```
retailiq/
  pyproject.toml          packaging, dependencies, Ruff and pytest settings
  app/                    Streamlit dashboard
  retailiq/
    data/                 synthetic catalogue, Kaggle loader, fast photo fetcher
    vision/               OpenCV quality checks, colour extraction
    search/               embedders, FAISS and Chroma indexes, evaluation
    forecast/             SQL features, models, LSTM, risk logic
    llm/                  LangChain + Ollama summaries
    api/                  FastAPI app
    sql/                  schema.sql, features.sql
    service.py            shared application layer
    pipeline.py           `retailiq` command-line interface
  tests/                  pytest suite
```

## Development

```bash
pip install -e ".[dev]"
pytest -q                 # tests
ruff check .              # lint
ruff format --check .     # formatting
```

```bash
docker build -t retailiq .
docker run -p 8000:8000 retailiq
```

GitHub Actions runs linting and tests on every push.

## Limitations and roadmap

- Sales (and prices, for the photo dataset) are simulated; connecting real transaction data such as the H&M dataset is the main next step.
- The product photos in the small dataset are low-resolution thumbnails (the dashboard upscales and sharpens them, but cannot add detail).
- The fallback embedder is not semantic; CLIP is recommended for text search.
- Forecasts are point estimates; prediction intervals would improve inventory decisions.
- No authentication or multi-user support.

## License

MIT. See [LICENSE](LICENSE).

## Author

Built by **Sonu N**, AI and ML engineer ([GitHub](https://github.com/Sonu-n-1)).
