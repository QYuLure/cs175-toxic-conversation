# CS175 · Conversation Forecast

Interactive prototype: three fine-tuned BERT models forecast later attacks from two opening messages. A separate pretrained detector checks current toxicity first.

## Run locally

Python **3.12**; about **8 GB free RAM** and **6 GB free disk** recommended.

```bash
git clone https://github.com/QYuLure/cs175-toxic-conversation.git
cd cs175-toxic-conversation
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows: use `py -3.12 -m venv .venv` and `.venv\Scripts\activate`.

Download **cs175-models-v2.zip** from [Releases](https://github.com/QYuLure/cs175-toxic-conversation/releases/tag/models-v2), then:

```bash
python scripts/download_models.py --archive /path/to/cs175-models-v2.zip
python scripts/app.py
```

Open **http://127.0.0.1:8175**. No retraining or paid API required. This private repository requires collaborator access for both cloning and downloads.

## Docker (optional)

Install the model archive first, then `docker compose up --build`. Open the same local URL.

## Results and reproducibility

- Enhanced BERT ROC-AUC **0.548**; matched TF-IDF **0.568**. Scores are not accuracy or calibrated probabilities. Evaluation reuses the previously inspected test cohort.
- [Final report](reports/enhanced/CS175_Final_Report_Enhanced.pdf) · [Metrics](reports/enhanced/test_results.json)
- Training: `pip install -r requirements-train.txt`; follow [reproduction steps](deployment/REPRODUCE.md).
- Tests: `python -m unittest discover -s tests -v` (training dependencies).
- Optional **cs175-models-v1.zip** contains original full experiment checkpoints; not needed to run the app.

BERT-base and unitary/toxic-bert are third-party pretrained models (Apache-2.0); the three forecasting checkpoints were fine-tuned for this project. See [model notes](deployment/MODELS.md).
