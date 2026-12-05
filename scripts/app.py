"""Local interactive BERT prototype: python scripts/app.py, then localhost:8175."""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import joblib
from preprocess import clean_text

ROOT = Path(__file__).resolve().parents[1]


def make_prefix(messages):
    if not isinstance(messages,list) or len(messages)!=2:
        raise ValueError('Enter exactly two opening messages.')
    speakers={}; turns=[]
    for message in messages:
        if not isinstance(message,dict):
            raise ValueError('Each message needs speaker and text fields.')
        text=message.get('text'); speaker=message.get('speaker')
        if not isinstance(text,str) or not text.strip() or len(text)>12000:
            raise ValueError('Each message must contain 1–12,000 characters.')
        if not isinstance(speaker,str) or not speaker.strip() or len(speaker)>80:
            raise ValueError('Choose a speaker for each message.')
        marker=speakers.setdefault(speaker.strip(),f'SPEAKER_{len(speakers)+1}')
        turns.append(f'[{marker}] {clean_text(text)}')
    return '\n[TURN]\n'.join(turns)


class Predictor:
    def __init__(self):
        self.lock=threading.Lock()
        self.tokenizer=None; self.bert=None; self.loaded_run=None
        self.detector=None; self.enhanced_models=[]; self.enhanced_baseline=None

    def status(self):
        selection_path = ROOT / 'reports/enhanced/selection.json'
        record = json.loads(selection_path.read_text()) if selection_path.exists() else None
        ready = bool(record) and all(
            (ROOT / 'models/enhanced' / name / 'model.safetensors').exists()
            for name in record['runs'])
        return {'bert_ready': ready, 'bert_run': 'Enhanced BERT ensemble (3 trained seeds)',
                'bert': record, 'enhanced': True,
                'current_toxicity_ready': (ROOT/'models/current_toxicity/model.safetensors').exists(),
                'baseline': json.loads((ROOT/'reports/enhanced/baseline/metrics.json').read_text()),
                'test': json.loads((ROOT/'reports/enhanced/test_results.json').read_text())}

    def infer(self,messages):
        prefix=make_prefix(messages)
        if not self.status()['bert_ready'] or not self.status()['current_toxicity_ready']:
            raise RuntimeError('Model files missing. Run python scripts/download_models.py first.')
        with self.lock:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch
            torch.set_num_threads(2)
            current=None
            if (ROOT/'models/current_toxicity/model.safetensors').exists():
                from current_toxicity import CurrentToxicity
                if self.detector is None:self.detector=CurrentToxicity()
                current=self.detector.check([m['text'] for m in messages])
                if current['flagged']:
                    return {'results':[],'current_toxicity':current,'forecast_applicable':False,
                        'forecast_note':'Current input was flagged for possible toxicity. The attack-free opening assumption is not established, so no future-attack forecast is shown.',
                        'bert_ready':True}
            enhanced=(ROOT/'reports/enhanced/test_results.json').exists()
            if enhanced:
                from enhanced_policy import retain_balanced,MAX_TOKENS
                if self.tokenizer is None:self.tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/bert_tokenizer',local_files_only=True)
                retained=retain_balanced(prefix,self.tokenizer)
                selection=json.loads((ROOT/'reports/enhanced/selection.json').read_text())
                if not self.enhanced_models:
                    self.bert=None
                    self.enhanced_models=[AutoModelForSequenceClassification.from_pretrained(ROOT/'models/enhanced'/name,local_files_only=True).eval() for name in selection['runs']]
                    self.enhanced_baseline=joblib.load(ROOT/'models/enhanced/baseline.joblib')
                tokens=self.tokenizer(retained,return_tensors='pt',truncation=False)
                with torch.inference_mode():
                    members=[float(m(**tokens).logits.softmax(-1)[0,1]) for m in self.enhanced_models]
                base=float(self.enhanced_baseline['pipeline'].predict_proba([retained])[0,1])
                results=[{'model':'Fine-tuned BERT · 3-seed ensemble','score':sum(members)/len(members),'threshold':selection['deployment_threshold'],'member_scores':members},
                    {'model':'Matched TF-IDF baseline','score':base,'threshold':self.enhanced_baseline['deployment_threshold']}]
                for r in results:r['prediction']=int(r['score']>=r['threshold'])
                return {'results':results,'current_toxicity':current,'forecast_applicable':True,'retained_text':retained,
                    'truncated':retained!=prefix,'token_count':len(self.tokenizer(retained)['input_ids']),'max_tokens':MAX_TOKENS,
                    'bert_ready':True,'enhanced':True,'threshold_note':'Operating threshold maximizes validation balanced accuracy; no changes based on this input.'}


def make_handler(predictor):
    class Handler(BaseHTTPRequestHandler):
        def respond(self,status,payload,kind='application/json; charset=utf-8'):
            body=payload if isinstance(payload,bytes) else json.dumps(payload).encode()
            self.send_response(status); self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            if self.path=='/':
                return self.respond(200,(ROOT/'web/index.html').read_bytes(),'text/html; charset=utf-8')
            if self.path in ('/styles.css', '/app.js'):
                kind = 'text/css' if self.path.endswith('.css') else 'application/javascript'
                return self.respond(200, (ROOT/'web'/self.path[1:]).read_bytes(), kind)
            if self.path=='/health':
                status = predictor.status()
                ready = status['bert_ready'] and status['current_toxicity_ready']
                return self.respond(200 if ready else 503, {'ready': ready})
            if self.path=='/api/status': return self.respond(200,predictor.status())
            if self.path=='/api/examples':
                rows=json.loads((ROOT/'reports/final/baseline/main_prefix_2/review_examples_threshold_0_5.json').read_text())
                return self.respond(200,rows)
            self.respond(404,{'error':'Not found'})

        def do_POST(self):
            if self.path!='/api/predict': return self.respond(404,{'error':'Not found'})
            # Same-origin local requests only; no cross-site prediction calls.
            origin=self.headers.get('Origin')
            if origin and origin!=f'http://{self.headers.get("Host")}':
                return self.respond(403,{'error':'Cross-origin requests are not accepted.'})
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=100000: raise ValueError('Invalid request size.')
                payload=json.loads(self.rfile.read(size))
                if not isinstance(payload,dict): raise ValueError('Expected a JSON object.')
                result=predictor.infer(payload.get('messages'))
                self.respond(200,result)
            except (ValueError,TypeError,KeyError) as error:
                self.respond(400,{'error':str(error)})
            except Exception:
                import traceback
                traceback.print_exc()
                self.respond(500,{'error':'Prediction failed. Check the server terminal.'})

        def log_message(self,format,*args):
            # Do not log submitted conversation text.
            pass
    return Handler


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8175)
    parser.add_argument('--host', default='127.0.0.1')
    args=parser.parse_args()
    server=ThreadingHTTPServer((args.host,args.port),make_handler(Predictor()))
    print(f'Conversation Forecast: http://127.0.0.1:{args.port}',flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: server.server_close()
