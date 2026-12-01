# GrievanceIQ
**Live demo:** [Open GrievanceIQ](https://6wag5dkm375cmcevzvmf9h.streamlit.app/)

GrievanceIQ is a beginner-friendly, local-first grievance intelligence application built with Streamlit, SQLite, pandas, scikit-learn, and Plotly.

## Features

- Professional complaint submission and persistent SQLite storage
- Rule-based category and priority classification
- TF-IDF/cosine-similarity possible-duplicate detection
- K-Means complaint clustering
- Evidence-based potential root-cause hypotheses
- Explainable rule-based repeat-complaint risk
- Corrective action assignment and verification
- Before-and-after complaint monitoring
- Filterable dashboard and CSV report export
- 160 controlled synthetic demo complaints

Important: similarity results are possible matches, not confirmed duplicates. Root causes remain hypotheses until an administrator verifies them. Post-action changes are observations, not proven causation.

## Public demo privacy

The public demo is for fictional examples only. New submissions require confirmation that they contain no real personal or confidential information. Contact details and attachments are not collected. Complaint records are visible to visitors, and the SQLite database on Community Cloud is not durable storage; do not use this deployment for real grievance handling.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

## Project structure

- `app.py` — Streamlit UI and page workflows
- `database.py` — SQLite schema and data access
- `ai_engine.py` — preprocessing, classification, similarity, clustering, risk, and evidence logic
- `sample_data.py` — synthetic demo dataset
- `test_grievanceiq.py` — focused persistence, AI, validation, and action tests
- `grievanceiq.db` — initialized local database

## Demo workflow

1. Open **Overview Dashboard**.
2. Submit a complaint or review the synthetic registry.
3. Use **AI Intelligence Center** to find semantically similar complaints.
4. Open **Root Cause Explorer**, choose a cluster, and save a Hypothesis or Verified assessment.
5. Create a corrective action in **Preventive Actions**.
6. Update action status, assign an owner and deadline, and record before/after verification.
7. Use **Reports and Analytics** to filter and export the records.

Use **About GrievanceIQ → Reset demo data** to restore the demonstration database.

## AI methods

- Category and priority: transparent keyword and rule logic
- Similarity: TF-IDF vectorization with cosine similarity
- Clustering: K-Means on complaint text
- Root-cause evidence: department/location frequency and unresolved-status patterns
- Repeat risk: additive explainable rule score with Low/Medium/High/Critical levels

## Testing

```bash
python3 -m unittest test_grievanceiq.py -v
```

The tests cover required-field validation, persistence, similar and unrelated text, explainable classification/risk, synthetic data volume, and corrective-action storage.

## Limitations

- Keyword classification may misclassify ambiguous complaints.
- TF-IDF is less robust than modern embeddings for Hindi text.
- The synthetic data is not evidence of real organizational performance.
- Clusters are exploratory and may vary with data volume.

## Future improvements

- Multilingual sentence embeddings
- Authentication and role-based access
- PDF/image attachment scanning
- Tenant-level organizations
- Admin-confirmed labelled training data
