# Model notes

The v2 release contains complete weights for seeds 175, 176 and 177, a trained TF-IDF pipeline, the shared tokenizer, and the externally pretrained `unitary/toxic-bert` detector. The v1 release preserves the four original full BERT experiments and baselines. No optimizer states or tiny smoke-test models are needed for deployment.

`cs175-models-v2.json` and `cs175-models-v1.json` record SHA-256 and byte counts for every file and archive. The installer verifies all files before installation. Only install trusted project archives: joblib files can execute code when loaded.

## Training and intended use

Forecasting uses CGA-WIKI attack-free two-turn openings, balanced to 256 tokens. Three full BERT-base models use 2,846 training conversations, validation checkpoint selection, and equal-weight mean inference. Seeds selected epochs 2, 4, and 4. Deployment threshold is selected by validation balanced accuracy (0.47), not by user inputs.

Current toxicity uses pinned `unitary/toxic-bert`, independently of forecasting. Flagged openings receive a current-text result and no future-attack forecast. This does not guarantee that unflagged text is attack-free. Current toxicity scores are not evaluated by the future-attack metrics.

Retrospective test ROC-AUC: BERT 0.5476, TF-IDF 0.5676. The original test set was already examined before enhancements; these results are not a new untouched evaluation. Scores are uncalibrated. Research/demo use only; quotations, profanity and domain shifts can produce errors. No BERT+LSTM was trained.

## Sources and licenses

- [BERT-base](https://huggingface.co/google-bert/bert-base-uncased), Apache-2.0, revision `86b5e0934494bd15c9632b12f734a8a67f723594`.
- [unitary/toxic-bert](https://huggingface.co/unitary/toxic-bert), Apache-2.0, revision `4d6c22e74ba2fdd26bc4f7238f50766b045a0d94`. Its original model card and source metadata are included with the weights.
- [CGA-WIKI](https://convokit.cornell.edu/documentation/awry.html). The corpus is downloaded separately; observe its terms and citations.

See `APACHE-2.0.txt` for the pretrained-weight license. Project fine-tuning and packaging modifications are documented here; no endorsement by the original authors is implied. OpenAI Codex assisted implementation, experiments and documentation.
