"""Predict from an already-preprocessed prefix. Use only locally trusted joblib models."""
import argparse
import json
from pathlib import Path
import joblib
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=ROOT/'models/main_prefix_2.joblib')
    parser.add_argument('--text',required=True,help='Preprocessed prefix with speaker/turn markers; no future messages.')
    args=parser.parse_args()
    if not args.text.strip():
        parser.error('Text must not be empty')
    bundle=joblib.load(args.model)
    p=float(bundle['pipeline'].predict_proba([args.text])[0,1])
    print(json.dumps({'attack_score':p,'threshold':bundle['threshold'],
                     'prediction':int(p>=bundle['threshold']),
                     'note':'Development model score; not a calibrated risk estimate.'},indent=2))
