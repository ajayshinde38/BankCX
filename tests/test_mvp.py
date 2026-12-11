import sqlite3

from streamlit.testing.v1 import AppTest

from engine import FEATURES, ROOT, build
from warehouse import validate_entities


def test_snapshot(tmp_path):
    results = build(tmp_path, 1000, 99)
    assert len(results) == 4 and results.test_auc.between(0, 1).all()
    assert "churned" not in FEATURES
    assert (tmp_path / "experiments.json").is_file()
    assert validate_entities(tmp_path / "bankcx.db")["passed"] is True

    with sqlite3.connect(tmp_path / "bankcx.db") as db:
        assert db.execute("SELECT count(*) FROM transactions").fetchone()[0] == 10000
        assert db.execute("SELECT count(*) FROM nlp_benchmarks").fetchone()[0] == 8
        assert (
            db.execute("SELECT count(distinct cluster) FROM customers").fetchone()[0]
            >= 3
        )
        assert (
            db.execute(
                "SELECT count(*) FROM transactions LEFT JOIN customers USING(customer_id) WHERE customers.customer_id IS NULL"
            ).fetchone()[0]
            == 0
        )
        # Point-in-time leakage check: no transaction or complaint occurs on or after customer snapshot
        assert (
            db.execute(
                "SELECT count(*) FROM transactions t JOIN customers c USING(customer_id) WHERE t.date >= c.snapshot"
            ).fetchone()[0]
            == 0
        )
        assert (
            db.execute(
                "SELECT count(*) FROM complaints cmp JOIN customers c USING(customer_id) WHERE cmp.date >= c.snapshot"
            ).fetchone()[0]
            == 0
        )


def test_workflow():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception and app.metric[0].value == "10,000"
    app.selectbox[0].select("West").run()
    assert 0 < int(app.metric[0].value.replace(",", "")) < 10000
    app.radio[0].set_value("Churn analytics").run()
    app.button[0].click().run()
    assert not app.exception and "probability" in app.success[0].value
    app.radio[0].set_value("Customer segments").run()
    assert not app.exception and len(app.dataframe) >= 2
    app.radio[0].set_value("Complaint intelligence").run()
    app.button[0].click().run()
    assert (
        not app.exception
        and "Card service" in app.info[0].value
        and "Negative" in app.info[0].value
    )


def test_advanced_workflows():
    from advanced_views import PAGES

    dashboard = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    for page in PAGES:
        dashboard.radio[0].set_value(page).run()
        assert not dashboard.exception, page
    dashboard.radio[0].set_value("Model monitoring").run()
    dashboard.checkbox[0].check().run()
    assert dashboard.dataframe[0].value.loc["inactive_days", "Warning"]
