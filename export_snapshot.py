"""Optional offline rebuild: python export_snapshot.py ../BankCX/data/bankcx.db"""
import io
import json
import sqlite3
import sys
from pathlib import Path

import joblib

def classifier(pipeline):
    vectorizer, lr = pipeline
    return dict(vocab={k:int(v) for k,v in vectorizer.vocabulary_.items()},
                idf=vectorizer.idf_.tolist(), stop=sorted(vectorizer.get_stop_words()),
                labels=list(lr.classes_), weights=lr.coef_.tolist(), bias=lr.intercept_.tolist())

with sqlite3.connect(sys.argv[1]) as db:
    db.row_factory = sqlite3.Row
    bundle = joblib.load(io.BytesIO(db.execute("SELECT payload FROM artifact").fetchone()[0]))
    scaler, model = bundle["model"]
    payload = dict(customers=[dict(r) for r in db.execute("""
        SELECT c.*,t.volume FROM customers c JOIN
        (SELECT customer_id, SUM(amount_inr) AS volume FROM transactions GROUP BY customer_id) t
        ON t.customer_id=c.customer_id UNION ALL SELECT c.*,0 FROM customers c
        WHERE NOT EXISTS (SELECT 1 FROM (SELECT DISTINCT customer_id FROM transactions) q WHERE q.customer_id=c.customer_id)
    """)], cases=[dict(r) for r in db.execute("SELECT * FROM complaints")],
    metrics=[dict(r) for r in db.execute("SELECT * FROM metrics")],
    churn=dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
               weights=model.coef_[0].tolist(),bias=model.intercept_[0],threshold=bundle["threshold"]),
    topics=classifier(bundle["topics"]), tones=classifier(bundle["tones"]))
Path(__file__).with_name("public").joinpath("snapshot.js").write_text("const portfolio = "+json.dumps(payload,separators=(",",":"),allow_nan=False)+";\n")
