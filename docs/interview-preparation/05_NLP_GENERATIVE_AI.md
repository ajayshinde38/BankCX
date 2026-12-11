# 05 · NLP & Generative AI Guide (Upgraded Platform)

---

## 1. Complaint Intelligence NLP Pipeline (`engine.py:49-323`)

### 1.1 Banking-Aware Text Preprocessing & Negation Preservation
- Standard English stop-word lists strip `"not"`, `"no"`, `"never"`, `"cannot"`, destroying crucial banking failure/sentiment polarity (`"Support has not replied"`, `"Card not activated"`).
- BankCX defines `BANKING_STOP_WORDS` (`engine.py:50-52`) by explicitly removing 8 negation terms from `ENGLISH_STOP_WORDS`, and exports that exact stop-word list into `public/snapshot.js` (`export_snapshot.py:37`) so browser JS tokenization reproduces Python 100%.

### 1.2 Disjoint Held-Out Phrasing Benchmark (`653` Unseen Messages)
Instead of fitting and testing on the same 18 phrases as in the baseline, `engine.py` defines `ISSUES_TRAIN` (`32` templates) vs `ISSUES_TEST` (`20` unseen templates with cross-domain phrasing overlap) and `TONES_TRAIN` (`18`) vs `TONES_TEST` (`15`), evaluating all 4 models on the `653` held-out synthetic complaints:

| Task | Model | Train Phrases | Held-Out Cases | Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|
| **Category** | BoW + Logistic regression | 32 | 653 | `88.1%` | `0.870` |
| **Category** | **TF-IDF + Logistic regression** | 32 | 653 | **`90.5%`** | **`0.897`** |
| **Category** | TF-IDF + Multinomial NB | 32 | 653 | `88.4%` | `0.878` |
| **Category** | **TF-IDF + LinearSVC** | 32 | 653 | **`90.5%`** | **`0.897`** |
| **Sentiment** | **BoW + Logistic regression** | 18 | 653 | **`87.0%`** | **`0.857`** |
| **Sentiment** | TF-IDF + Logistic regression | 18 | 653 | `86.7%` | `0.853` |
| **Sentiment** | TF-IDF + Multinomial NB | 18 | 653 | `86.1%` | `0.848` |
| **Sentiment** | TF-IDF + LinearSVC | 18 | 653 | `86.7%` | `0.853` |

- **Confidence Scores & Vocabulary Handling:** Both Python (`classify_detail`) and browser JS (`classifyDetail` via numerically stable `softmax(logits - maxLogit)`) return `{label, confidence, matched_terms}`. Zero-vocabulary-overlap inputs return `"Unclassified"` (`confidence: 0.0`).
- **Disclosure:** Complaint `true_category` and `true_sentiment` are synthetic template-generated labels, not human-annotated bank transcripts.
- **Optional Transformer Comparison (`assistant.py:308-322`):** `optional_transformer_preview()` detects whether `transformers` + offline cached weights exist and cleanly explains unavailability without network downloads or fabricated scores.

---

## 2. SQL-Grounded AI Analytics Assistant (`assistant.py` & `public/analytics.js`)

### Architecture & Non-Negotiable Banking Guardrails
1. **Read-Only Connection (`assistant.py:69-88`):** Connects via `?mode=ro` URI + `PRAGMA query_only = ON` + SQLite `set_progress_handler` instruction budget timeout.
2. **AST / Pattern SQL Validator (`validate_sql`, `L40-L66`):**
   - Rejects empty strings, multiple `;` statements, any statement not starting with `SELECT` or `WITH`, and DDL/DML/PRAGMA keywords (`DROP`, `DELETE`, `INSERT`, `UPDATE`, `ALTER`, `ATTACH`, `PRAGMA`, etc.).
   - Parses all `FROM`/`JOIN` relations (supporting CTE aliases) and blocks unapproved tables (including the serialized `artifact` BLOB table!).
   - Injects `LIMIT 50` when no `LIMIT` exists.
3. **Deterministic NL-to-SQL Fallback + Optional LangChain Hook:**
   - Without any API key, `_deterministic_sql_plan` routes free-text and executive questions (`segment`, `complaint`, `channel resolution`, `credit utilization`, `churn drivers`, `transaction channels`, `model metrics`, `trends`) to verified SQL queries and summarizes ONLY the returned rows.
   - If `OPENAI_API_KEY` and `langchain-core`/`langchain-openai` are installed, `_optional_langchain_sql` generates SQLite `SELECT` SQL, runs it through the **exact same `validate_sql` guardrail**, and falls back deterministically on any validation error.
4. **Security Verification:** `tests/test_release.py::test_assistant_sql_security` explicitly verifies `DROP`, `DELETE`, stacked statements, `PRAGMA`, and `artifact` queries raise `ValueError`.
