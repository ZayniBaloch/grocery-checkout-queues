# DSC293 — Project 10 / 35: Grocery Checkout Queues

**Category:** Food & Shops | **Duration:** 4 Weeks Max | **Data Scope:** 14 Days × 3 Slots/Day (42 observations, `2026-11-04` to `2026-11-17`)

**Decision Question:** *Estimate customer waiting time (`wait_min`) and recommend optimal staffed checkout counters.*

### Group Members

| Name | Registration No. |
|---|---|
| M Zain ul Abideen Asghar | `FA23-BCS-092` |
| Syed Mujtaba | `FA23-BCS-117` |
| Saad Tanveer | `FA23-BCS-102` |

---

## Project Structure

```text
grocery-checkout-queues/
├── project_config.json            # Edit your Group Name, Members, Reg #, Store Name & GitHub URL
├── data/
│   └── checkout_queues.csv        # Collected 14-day dataset (exact 5 columns, 42 rows)
├── src/
│   ├── data_utils.py              # Schema validation, privacy guard & feature engineering
│   ├── eda.py                     # Queue heatmap, wait distribution, load & trend plots
│   ├── train_models.py            # Linear Regression, Decision Tree, Random Forest + Train-Only Bootstrap
│   ├── advisor.py                 # Staffed-counter what-if simulator & store schedule advisor
│   ├── generate_pdf.py            # Auto-builds deliverables/Grocery_Checkout_Queues_Report.pdf
│   ├── generate_ppt.py            # Auto-builds deliverables/Grocery_Checkout_Queues_Presentation.pptx
│   └── generate_logbook.py        # Builds printable 14-day field logbook + permission slip
├── notebooks/
│   └── eda_and_modeling.ipynb     # End-to-end exploratory & modeling notebook
├── tests/
│   └── test_pipeline.py           # Automated end-to-end test suite (uses isolated temp fixtures)
├── deliverables/
│   └── Printable_14Day_Field_Logbook.pdf
├── app.py                         # Interactive Streamlit dashboard (streamlit run app.py)
├── dashboard_server.py            # Zero-extra-dependency local web dashboard (python3 dashboard_server.py)
├── run_all.py                     # One-command pipeline: EDA -> 3 Models -> PDF -> PPT
└── requirements.txt
```

---

## Required Dataset Schema (`data/checkout_queues.csv`)

| Column | Type | Description | Example |
|---|---|---|---|
| `date` | `YYYY-MM-DD` | Observation date | `2026-11-17` |
| `slot` | string | Consistent daily slot (`morning`, `afternoon`, `evening`) | `evening` |
| `queue_size` | integer | Number of shoppers waiting across checkout line(s) | `12` |
| `open_counter` | integer (>=1) | Number of active billing counters open | `2` |
| `wait_min` | float | Average checkout wait time (minutes) from stopwatch timings | `7.4` |

### Privacy & Ethics Policy (`SAFETY / FALLBACK`)
- Obtain store manager permission before logging (see Page 1 of `deliverables/Printable_14Day_Field_Logbook.pdf`).
- **Do NOT record customer faces, receipts, product prices, or payment information.**
- **Do NOT invent observed shoppers.** Optional bootstrap resampling (`SYNTHETIC (OPTIONAL)`) is strictly **train-only** inside the training split *after* train/test splitting — all test metrics are evaluated exclusively on untouched real rows.

---

## Quick Start

### 1. Edit Group & Store Metadata
Open `project_config.json` and fill in your `group_name`, `members` (names + registration numbers), `store_name`, `instructor_name`, `submission_date`, and `github_url`.

### 2. Verify Collected 14-Day CSV
Save your collected observations into `data/checkout_queues.csv` with the exact header:
```csv
date,slot,queue_size,open_counter,wait_min
```

### 3. Run the Full End-to-End Pipeline
```bash
python3 run_all.py
```
This automatically generates:
- **EDA figures** in `outputs/figures/` (`queue_heatmap.png`, `wait_distribution.png`, `queue_vs_wait.png`, `daily_trend.png`)
- **3-Model Comparison** in `outputs/model_comparison.csv`, `outputs/figures/model_comparison.png`, `outputs/figures/feature_importance.png`, and saved models in `models/`
- **Capstone PDF Report** → `deliverables/Grocery_Checkout_Queues_Report.pdf`
- **10-Slide Capstone PowerPoint** → `deliverables/Grocery_Checkout_Queues_Presentation.pptx`

### 4. Launch the Working Dashboard
- **Option A — Zero extra installs (works immediately with Python 3):**
  ```bash
  python3 dashboard_server.py
  ```
  Open `http://127.0.0.1:8501` in your browser.
- **Option B — Streamlit dashboard (for local demo or Streamlit Community Cloud):**
  ```bash
  pip install -r requirements.txt
  streamlit run app.py
  ```

---

## Submission Checklist (`SUBMIT`)
- [ ] **GitHub**: Push repository with collected `data/checkout_queues.csv`, code, notebook, and outputs
- [ ] **Working Dashboard**: Queue heatmap + wait distribution + staffed-counter advice (`app.py` / `dashboard_server.py`)
- [ ] **Model Comparison**: Linear Regression vs Decision Tree vs Random Forest (`outputs/model_comparison.csv` & charts)
- [ ] **PDF Report**: `deliverables/Grocery_Checkout_Queues_Report.pdf`
- [ ] **PPT Presentation**: `deliverables/Grocery_Checkout_Queues_Presentation.pptx`
- [ ] **Handwritten Notes**: Physical completed sheets from `deliverables/Printable_14Day_Field_Logbook.pdf`
