# Early Prediction of Toxic Conversations — CS 175

Python preprocessing for the Wikipedia **Conversations Gone Awry (CGA-WIKI)** dataset.
The goal is to predict a later personal attack from an attack-free conversation opening.
The repository includes reproducible preprocessing, a trained TF-IDF/logistic-regression
baseline, validation results, figures, and a progress-check draft. BERT and final
test evaluation remain future work.

## Quick start

Python **3.12** is recommended for the verified training environment. Preprocessing
alone still uses only the standard library (3.10+). From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/download_data.py
python scripts/preprocess.py
python scripts/train_baseline.py
python -m unittest discover -s tests -v
```

On Windows, create the environment with `python -m venv .venv` and activate with
`.venv\Scripts\activate` (Command Prompt). All paths default to this
project's directory, so scripts also work when invoked from another working directory.
Download size is about 45 MB; allow about 500 MB of disk space for extracted and
processed files. The downloader pins the archive's SHA-256 and verifies ZIP CRCs.

## Outputs

- `data/raw/conversations-gone-awry-corpus/`: untouched official corpus.
- `data/processed/prefix_2/{train,val,test}.jsonl`: main experiment.
- `data/processed/prefix_3/` and `prefix_4/`: longer-prefix experiments.
- `data/processed/common/prefix_{2,3,4}/`: identical eligible conversation set at every length.
- `data/processed/audit/splits.jsonl`: group assignment, page/pair IDs, original split.
- `data/processed/audit/examples.jsonl`: source utterance IDs and future-only audit fields.
- `data/processed/summary.json`: counts, exclusions, checks and source hashes.
- `reports/preprocessing_summary.json`: checked-in summary of the default run (seed 175).

Each model-data record contains `conversation_id`, `prefix_length`, `split`, `text`,
and `label`. **Only `text` is a model feature; `label` is the target.** Other fields
are identifiers for bookkeeping. Never train on the audit files, raw metadata,
toxicity scores, labels, page IDs or future messages.

```python
import json
from pathlib import Path
rows = [json.loads(line) for line in Path(
    'data/processed/prefix_2/train.jsonl').open(encoding='utf-8')]
X_train = [row['text'] for row in rows]
y_train = [row['label'] for row in rows]
```

## Preprocessing choices

1. Validate utterance IDs, timestamps and attack labels. Require agreement between
   conversation labels and the non-header utterance labels; inconsistent input fails.
2. Order each conversation using reply relationships (parents before children).
   Among available nodes, use timestamp, then utterance ID to break ties. This is a
   deterministic linearization of branching conversations, not a guarantee of exact
   real-world chronology. External parents are unavailable and fall back to the
   timestamp queue. Invalid self-replies are ignored; other cycles cause an error.
   The default corpus has 1,215 external-parent references, 84 self-replies, and
   1,338 internal reply edges whose parent timestamp is later than the child's.
   These limitations should be mentioned in the progress report.
3. Remove section headers (3,833). Normalize whitespace and links to `[LINK]`.
   Preserve case, punctuation and negation. Do not stem or remove stopwords.
   Speaker metadata becomes local `[SPEAKER_1]`, `[SPEAKER_2]`, etc.; `[TURN]`
   separates messages. This does not claim to redact names embedded in message text.
4. Before eligibility filtering, connect conversations sharing a Wikipedia page,
   matched pair, normalized full conversation, or normalized 2/3/4-message prefix.
   Duplicate signatures ignore speaker identity and case. All transitive connections
   stay together. Exact normalized duplicates remain within their group; near-duplicate
   or paraphrased text is not detected. Speakers can occur on different pages/splits.
5. Assign these groups to approximately 70% train / 15% validation / 15% test using
   seed 175 and a deterministic largest-group-first allocator. It balances sizes,
   **not labels**, and replaces the dataset's original splits to enforce the proposal's
   page/pair constraints. Original splits are preserved in the audit file.
6. For each prefix length k=2,3,4, require more than k non-header messages, no
   annotated attack in the first k messages, and nonempty normalized prefix text.
   Exclude the entire example if it fails; never delete an attacking message to
   construct a misleading opening. Exclusion reasons are mutually exclusive, in
   that order (continuation, attack, empty text).
7. The target is 1 iff an annotated attack occurs in the remaining recorded messages;
   otherwise 0. Only the first k messages enter `text`. No claim is made about events
   beyond the recorded conversation. The common subset includes only conversations
   eligible at all three lengths. Labels on that subset are consistent across k.
8. Audit separation of groups and identical inputs across partitions. Separate audit
   files retain future information exclusively for analysis. `messages_until_first_attack`
   is one-based after the prefix: 1 means the next message attacks.

The baseline fits its TF-IDF vocabulary on **train only** and tunes on validation.
The training script never opens test files. No BERT token truncation is applied yet. Before comparing TF-IDF and BERT, define a shared BERT-token-aware
truncation rule (within the 512-token limit including special tokens) and use the same
retained text for both models. These outputs preserve full prefixes for that step.

## Verified default-run counts

| Prefix messages | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| 2 | 2,846 | 617 | 604 | 4,067 |
| 3 | 2,547 | 534 | 541 | 3,622 |
| 4 | 2,275 | 478 | 484 | 3,237 |

The common set has 3,237 conversations: 2,275 train, 478 validation, 484 test.
The original 4,188 conversations form 1,816 connected groups; the largest has 22.
Detailed positive/negative counts and excluded examples are in the JSON summary.
These are data preparation results, **not model performance**.

## Sharing on GitHub

Commit `scripts/`, `tests/`, `.github/`, `.gitignore`, `requirements.txt`, `README.md`,
`reports/`, `requirements-lock.txt`, and optionally the proposal. `.gitignore` excludes raw data, generated
examples, Python caches, saved models and environment files. Teammates clone the repository and
run the quick-start commands to reproduce the data locally.
The raw corpus contains a file over 100 MB; use the downloader instead of committing
raw or processed data. GitHub repository: https://github.com/QYuLure/cs175-toxic-conversation

## Sources

- Official dataset documentation: https://convokit.cornell.edu/documentation/awry.html
- Zhang et al. (2018), *Conversations Gone Awry: Detecting Early Signs of Conversational Failure*: https://aclanthology.org/P18-1125/
- Archive URL and checksum: `scripts/download_data.py` and `data/download_manifest.json`.

The dataset belongs to its original providers; this repository does not relicense it.
Preprocessing uses the Python standard library; ConvoKit is not required to run it.

## Baseline training and current findings

`python scripts/train_baseline.py` runs the primary two-message experiment and
three common-subset experiments (prefixes 2, 3, 4). Each common-subset model is
trained on the same 2,275 conversations and validated on the same 478 conversations.
Only the primary experiment uses all 2,846 eligible training conversations.

- Features: lowercase word/punctuation unigrams and bigrams; contractions kept;
  `min_df=2`, `max_features=50000`, smoothed IDF, sublinear TF, L2 normalization,
  no stopword removal. Full prefixes are retained for this provisional baseline.
- Classifier: L2 logistic regression, LBFGS, max 2,000 iterations, tolerance 1e-5.
  Search C in {0.1, 1, 10, 100}, select highest validation ROC-AUC; ties prefer smaller C.
- Threshold: maximize validation F1 over 0.05–0.95 in steps of 0.01; ties prefer
  nearest 0.5, then higher. Also report the fixed 0.5 threshold and constant baselines.
- The same validation set selects parameters and measures development results:
  these figures are optimistically selected, not independent generalization estimates.
- Seed is 175. LBFGS is deterministic here; repeated seeds are not presented as
  independent experiments. Multiple BERT seeds and final test results remain pending.

Primary validation ROC-AUC is **0.5899**. At threshold 0.5, accuracy is **0.5640**
and F1 is **0.4694**. F1 selection chooses threshold **0.46**, predicting all 617
examples positive (F1 **0.6631**), exactly matching the always-positive baseline.
This is a functioning proof of concept with weak predictive performance, not a
successful moderation system. Never present 0.6631 alone as evidence of improvement.

Results are in `reports/baseline/`: `comparison.csv`, experiment-specific
`metrics.json`, all search scores, validation predictions, example cases, top feature
weights, figures, and a version/hash manifest. Predictions and examples contain
validation data only. Read `reports/progress_check_draft.txt` for the five-section
status-report draft and `reports/baseline/error_analysis.txt` for qualitative notes.

Saved models are local under `models/` and can be regenerated by teammates.
A small inference demo accepts an already-preprocessed prefix:

```bash
python scripts/predict.py --text "[SPEAKER_1] I disagree. [TURN] [SPEAKER_2] Can you explain why?"
```

The selected primary threshold currently predicts every validation sample positive.
The demo displays that threshold and a development model score, not a calibrated
risk estimate. Load joblib files only from trusted sources.

### Remaining experiments

Implement a shared BERT-token-aware 512-token input policy, refit this baseline on
that same retained text, then fine-tune BERT with validation-only selection. Keep
all split assignments fixed. Investigate ordering artifacts and duplicates without
using test performance to change the protocol. Freeze the final protocol before
one final test evaluation. The current all-positive F1 optimum makes threshold
tradeoffs and constant-baseline comparisons especially important.

### Library references

- TF-IDF: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
- Logistic regression: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
