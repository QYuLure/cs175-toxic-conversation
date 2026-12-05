# Reproduction

Inference requires only README setup. Training is optional and much slower (Apple M2/MPS or CPU supported).

```bash
pip install -r requirements-train.txt
python scripts/download_data.py
python scripts/preprocess.py
python scripts/setup_bert.py
python scripts/prepare_enhanced.py
python scripts/run_enhanced.py
```

Inspect each script's CLI before changing defaults. The pipeline skips completed BERT runs; use a separate checkout with no generated models or reports to train anew. Evaluation and selection files are frozen evidence: do not delete or overwrite them in the original project to manufacture a new result. On a fresh reproduction checkout, move `reports/enhanced` out of the checkout before running the enhanced pipeline. Original baseline and v1 results are retained for comparison.

The full original source as executed before deployment cleanup is preserved in `archive/executed-source.zip`. Frozen selection hashes referring to subsequently edited source can be checked against that snapshot. The executed environment is `requirements-enhanced-lock.txt`; the smaller root requirements support inference. Historical v1 training/report scripts remain because the enhanced evaluation imports their grouped-bootstrap code and the original experiments must remain reproducible.

`python scripts/package_enhanced.py` rebuilds both Release archives and SHA-256 manifests. It requires v1 and v2 models locally. `python scripts/verify_enhanced.py` performs real offline loading and regression predictions for all enhanced models. The prototype defaults to localhost; Docker binds inside its container and publishes only localhost.
