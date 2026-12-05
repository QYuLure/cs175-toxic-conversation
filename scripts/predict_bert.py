"""Run the same real BERT/baseline inference as the GUI from the command line."""
import argparse
import json
from app import Predictor

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first',required=True)
    parser.add_argument('--second',required=True)
    parser.add_argument('--same-speaker',action='store_true')
    args=parser.parse_args()
    predictor=Predictor()
    if not predictor.status()['bert_ready']:
        parser.error('Model files missing. Run scripts/download_models.py first.')
    print(json.dumps(predictor.infer([{'speaker':'A','text':args.first},
        {'speaker':'A' if args.same_speaker else 'B','text':args.second}]),indent=2))
