import pytest

from retailiq import config


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """Build a tiny end-to-end project once per test session (OpenCV embedder, no MLflow)."""
    root = tmp_path_factory.mktemp("retailiq")
    for name, sub in (
        ("DATA", root),
        ("DB_PATH", root / "t.db"),
        ("IMG_DIR", root / "images"),
        ("ARTIFACTS", root / "artifacts"),
    ):
        setattr(config, name, sub)
    # modules imported `from .config import X` hold their own references, so patch those too
    import retailiq.data.synthetic as syn
    import retailiq.db as dbm
    import retailiq.forecast.models as fm
    import retailiq.pipeline as pl
    import retailiq.service as sv

    syn.IMG_DIR = config.IMG_DIR
    dbm.DB_PATH = config.DB_PATH
    pl.ARTIFACTS = fm.ARTIFACTS = sv.ARTIFACTS = config.ARTIFACTS
    config.ensure_dirs()
    from retailiq import db
    from retailiq.data import synthetic
    from retailiq.vision.enrich import enrich_products

    conn = db.connect(config.DB_PATH)
    db.init_db(conn)
    synthetic.generate(conn, n_products=60, n_weeks=70, seed=1)
    enrich_products(conn)
    pl.build_search(conn, "histogram")
    report = fm.train_all(conn, horizons=(1, 4), n_iter=2, kinds=["hgb"], use_mlflow=False, test_weeks=10)
    fm.predict_next(conn, horizons=(1, 4))
    return conn, report
