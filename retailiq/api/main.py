import io
from functools import lru_cache

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image

from ..llm.summarize import describe_product, restock_summary
from ..service import RetailIQ

app = FastAPI(
    title="RetailIQ", version="0.1.0", description="Visual product search + 4-week demand forecasting"
)


@lru_cache(maxsize=1)
def svc() -> RetailIQ:
    try:
        return RetailIQ()
    except FileNotFoundError:
        raise HTTPException(503, "Index not built. Run: retailiq build") from None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/search/text")
def search_text(
    q: str, k: int = 8, max_price: float | None = None, color: str | None = None, category: str | None = None
):
    return svc().search_text(q, k, {"max_price": max_price, "color": color, "category": category})


@app.post("/search/image")
async def search_image(
    file: UploadFile = File(...),
    k: int = 8,
    max_price: float | None = None,
    color: str | None = None,
    category: str | None = None,
):
    try:
        img = Image.open(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(400, "Could not read the uploaded image") from None
    return svc().search_image(img, k, {"max_price": max_price, "color": color, "category": category})


@app.get("/forecast/{product_id}")
def forecast(product_id: int):
    s = svc()
    if product_id not in s.products.index:
        raise HTTPException(404, "Unknown product")
    return s.forecast(product_id)


@app.get("/risk")
def risk(n: int = Query(10, ge=1, le=100)):
    return svc().merchandising().head(n).to_dict("records")


@app.get("/describe/{product_id}")
def describe(product_id: int):
    s = svc()
    if product_id not in s.products.index:
        raise HTTPException(404, "Unknown product")
    text, source = describe_product(s.products.loc[product_id].to_dict())
    return {"product_id": product_id, "description": text, "source": source}


@app.get("/restock-summary")
def restock():
    text, source = restock_summary(svc().merchandising())
    return {"summary": text, "source": source}
