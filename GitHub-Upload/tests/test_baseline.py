import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import joblib
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from train_baseline import metrics, select_threshold, train_experiment


class BaselineTests(unittest.TestCase):
    def test_metrics_known_confusion(self):
        result=metrics([0,0,1,1], [0.1,0.8,0.2,0.9], .5)
        self.assertEqual(result['confusion_matrix'],[[1,1],[1,1]])
        self.assertEqual(result['accuracy'],.5)
        self.assertEqual(result['f1'],.5)
        self.assertEqual(result['roc_auc'],.75)

    def test_threshold_tie_prefers_point_five(self):
        threshold,_=select_threshold(np.array([0,1]),np.array([.1,.9]))
        self.assertEqual(threshold,.5)

    def test_saved_pipeline_has_no_validation_vocabulary_or_id_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            base=Path(temporary)
            for split in ('train','val'):
                rows=[]
                for i in range(8):
                    y=i%2
                    rows.append({'conversation_id':f'{split}_id_secret_{i}', 'prefix_length':2,
                                 'split':split,'label':y,'text':('kind calm dialogue' if not y else 'hostile angry dialogue')+
                                 (' validationonlysentinel' if split=='val' else '')})
                (base/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            # Deliberately provide no test.jsonl: training must not require it.
            with patch('train_baseline.plot_results'):
                result=train_experiment(base,base/'report',base/'models','fixture',2,175)
            bundle=joblib.load(base/'models/fixture.joblib')
            vocab=bundle['pipeline'].named_steps['tfidf'].vocabulary_
            self.assertNotIn('validationonlysentinel',vocab)
            self.assertFalse(any('secret' in token for token in vocab))
            rows=[json.loads(l) for l in (base/'val.jsonl').read_text().splitlines()]
            score=bundle['pipeline'].predict_proba([r['text'] for r in rows])[:,1]
            computed=metrics([r['label'] for r in rows],score,bundle['threshold'])
            self.assertEqual(computed,result['validation_selected_threshold'])
            self.assertFalse(result['test_evaluated'])


if __name__=='__main__':
    unittest.main()
