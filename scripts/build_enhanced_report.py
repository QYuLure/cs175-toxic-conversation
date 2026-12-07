"""Final enhanced report, generated only from completed training/evaluation artifacts."""
import json
from pathlib import Path
from html import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/enhanced'

def main():
    result=json.loads((OUT/'test_results.json').read_text());selection=json.loads((OUT/'selection.json').read_text())
    verification=json.loads((OUT/'verification.json').read_text());assert verification['all_enhanced_training_complete']
    policy=json.loads((OUT/'input_policy.json').read_text());baseline=json.loads((OUT/'baseline/metrics.json').read_text())
    runs=[json.loads((OUT/name/'metrics.json').read_text()) for name in selection['runs']]
    m=result['main'][0]['metrics'];original=result['original_results'][0]['metrics'];f1m=result['main'][1]['metrics'];ci=result['confidence_intervals']
    styles=getSampleStyleSheet()
    for name,size,leading,color in [('BodyCustom',10,14,'#263d4a'),('SmallCustom',8.5,11,'#506778'),('H1Custom',18,23,'#087e83'),('H2Custom',12,16,'#102b3b'),('TitleCustom',25,30,'#102b3b'),('CellCustom',8.2,11,'#263d4a')]:
        styles.add(ParagraphStyle(name=name,fontName='Helvetica-Bold' if name.startswith(('H1','H2','Title')) else 'Helvetica',fontSize=size,leading=leading,textColor=colors.HexColor(color),spaceAfter=10))
    story=[];plain=[]
    def p(t,style='BodyCustom'):
        story.append(Paragraph(escape(t).replace('\n','<br/>'),styles[style]));plain.append(t)
    def page(t):
        if story:story.append(PageBreak())
        p(t,'H1Custom')
    def table(rows,widths):
        t=Table([[Paragraph(escape(str(c)),styles['CellCustom']) for c in row] for row in rows],colWidths=widths,repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7f2f4')),('VALIGN',(0,0),(-1,-1),'TOP'),
            ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('LINEBELOW',(0,0),(-1,-1),.4,colors.HexColor('#d9e4eb'))]))
        story.extend([t,Spacer(1,10)]);plain.extend(' | '.join(map(str,row)) for row in rows)
    f=lambda x:f'{x:.3f}'
    p('EARLY PREDICTION OF\nTOXIC CONVERSATIONS','TitleCustom')
    p('CS 175 | Final Project Report - Enhanced Version\nGroup 19: Rui Fu, Zhiheng Xu, Yiyan Qu | Fall 2026','SmallCustom')
    p('1. Project Summary','H1Custom')
    p('We study whether the first two attack-free messages of a Wikipedia discussion predict a personal attack later in the recorded conversation. The target is future attack, not the toxicity of the opening itself. This distinction matters: a clearly abusive input is outside the early-warning task rather than evidence that a future-attack score should be forced close to one. The problem is difficult because civil disagreement can have different continuations and the prefix omits relevant future context [1,2].')
    p('The final system contains three fully fine-tuned BERT-base forecasting models, a matched TF-IDF baseline, a separate externally pretrained current-text toxicity detector, and a local interactive interface. A message check runs first. If it flags possible current toxicity, the interface displays that result and withholds the attack-free-opening forecast. Otherwise, the three BERT forecasts are averaged and shown alongside the baseline. All inference uses local saved weights; the complete model package includes weights, tokenizer files and configurations, with code and evaluation artifacts in the GitHub repository.')
    p('The enhanced version addresses two weaknesses of the original prototype. First, it uses a 256-token budget allocated across both turns, rather than cutting off the beginning of a concatenated 128-token prefix. Second, its operational threshold maximizes validation balanced accuracy, giving false alerts and missed attacks equal class-level weight. The validation-F1 threshold is retained in the report for comparison; changing a threshold changes decisions, not the underlying ranking score.')
    p(f'The enhanced BERT ensemble obtains ROC-AUC {m["roc_auc"]:.3f}, accuracy {m["accuracy"]:.3f}, and F1 {m["f1"]:.3f} at its operational threshold on the 604-conversation follow-up cohort. Original BERT ROC-AUC was {original["roc_auc"]:.3f}; the descriptive difference is {m["roc_auc"]-original["roc_auc"]:+.3f}. The original test cohort was already examined before this enhancement, so these are retrospective follow-up results, not a fresh untouched generalization estimate. No test score selects the enhanced checkpoints, seeds, thresholds, or ensemble weights.')
    p('A working prototype has been completed, with real trained-model loading and live predictions. Predictive utility remains a separate question. The model is not a deployed moderation policy, and neither a high current-toxicity score nor a successful demonstration establishes forecasting accuracy. Optional BERT+LSTM is not implemented. The previous frozen experiment and full-prefix TF-IDF/lead-time study remain available in the archived original final report.')

    page('2. System Architecture and Algorithms')
    table([['Stage','Method / output'],['Data preparation','CGA-WIKI; remove headers, normalize links and whitespace; local speaker markers'],['Grouped partitioning','Page/pair/normalized duplicate connected groups; fixed train/validation/test memberships'],['Forecast input','Two eligible attack-free turns; 256-token balanced original-text retention'],['Forecast training','Three BERT-base seeds; matched word/character TF-IDF search'],['Current-message check','Pinned unitary/toxic-bert; sigmoid scores for six categories, overlapping windows'],['Interactive decision','Current toxicity flag: show check and withhold forecast. Otherwise: show future scores.']],[125,379])
    p('The corpus has 4,188 conversations and 30,021 comments. Section headers are excluded. Parent-before-child topological ordering uses timestamp and utterance ID to break ties; missing parents fall back to timestamps, self-replies are ignored, and other cycles fail. The original audit found 1,215 external parents, 84 self-replies, and 1,338 inverted parent/child timestamps. Ordering is deterministic but not guaranteed chronological. Names embedded in message text are not automatically anonymized [2].')
    p('Before example construction, conversations connected by page, matched pair, normalized full text, or normalized 2/3/4-turn prefix are kept together. Group assignment targets 70/15/15 with seed 175, replacing the original corpus split. Each example requires two non-attacking, nonempty opening messages and a continuation. Labels indicate any annotated attack in that continuation. IDs, future text, toxicity metadata, and audit fields are not forecast features. Speakers may recur across pages; near duplicates and pretraining overlap have not been eliminated.')
    p('Balanced truncation first reserves half of the content budget for each turn, transfers unused quota to the other turn, clips using tokenizer character offsets, and verifies the final count including separators and special tokens. It preserves original characters and includes both speaker/turn structures. Both forecast models see the same retained text. Current-toxicity checking separately scans each original message in overlapping 256-token windows with stride 48, taking per-label maxima; it is not limited by the forecast truncation.')
    table([['Input audit','Original 128-token policy','Enhanced balanced policy'],['Truncated train / validation / test','1830 / 387 / 390','778 / 172 / 151'],['Test inputs lacking second-turn marker','194 of 604','0 of 604'],['Exact retained-text overlap across splits','1 train/validation pair','0 detected']],[210,147,147])

    page('2. Training, Selection, and Saved Models')
    p('BERT-base [3] uses the pinned google-bert/bert-base-uncased revision 86b5e0934494bd15c9632b12f734a8a67f723594. A binary head is trained with all encoder parameters; these are full model checkpoints, not adapters or untrained architectures. Each run starts from pretrained BERT rather than continuing the old fine-tuned checkpoint. Seeds are 175, 176, and 177. The learning rate is fixed at 2e-5 from the original validation comparison; the enhanced run does not search based on test results.')
    p('AdamW uses weight decay 0.01, micro-batch size 2, gradient accumulation of 8 (effective batch about 16), norm clipping 1.0, 10% warmup, and linear decay. The maximum is four epochs with early stopping after two non-improving validation ROC-AUC epochs. Ties keep the earlier checkpoint. Training runs sequentially on Apple M2/MPS with periodic cache release. Epoch-boundary checkpoints preserve model/optimizer/scheduler/RNG state for interruption recovery. All 2,846 training examples are used each epoch; test rows are never read by the training script.')
    table([['Seed','Epochs run','Selected epoch','Validation AUC','Training minutes']]+[[r['seed'],len(r['history']),r['selected_epoch'],f(r['validation_selected_threshold']['roc_auc']),f'{r["elapsed_seconds"]/60:.1f}'] for r in runs],[60,93,103,123,125])
    p('The ensemble is the arithmetic mean of all three saved-model scores; it does not choose the best test seed or fit weights on test predictions. Its operational threshold maximizes validation balanced accuracy, (sensitivity + specificity)/2, on 0.05..0.95 in steps of 0.01. Ties prefer closest to 0.5, then higher. A separate F1-optimal threshold uses the same grid and tie rule. The original test metrics stay unchanged. Scores are not calibrated event probabilities.')
    p(f'The matched baseline compares word TF-IDF alone with word plus character TF-IDF. Word features use unigrams/bigrams, min_df=2, 50,000 features, sublinear TF and L2 normalization. Character features use char_wb n-grams 3..5, min_df=3 and 50,000 features. Logistic regression searches C in {{0.1,1,10}} by validation ROC-AUC, with loop order favoring simpler/smaller tied candidates. Selection chose {baseline["features"]}, C={baseline["selected_C"]:g}. Vocabulary fitting uses train only.')
    p('The current-text detector is unitary/toxic-bert revision 4d6c22e74ba2fdd26bc4f7238f50766b045a0d94, externally trained for Jigsaw toxic-comment classification [4]. It was imported as a complete pretrained model, not trained by this project. Its six sigmoid outputs are toxic, severe_toxic, obscene, threat, insult, and identity_hate. A fixed 0.50 per-category threshold flags a message; category semantics and source domain differ from CGA future-attack labels. Profanity, quotations, reclaimed terms, or sarcasm can be flagged without a personal attack.')

    page('3. Evaluation: Forecasting Results')
    p('The main split remains 2,846 train (1,410 positive), 617 validation (306 positive), and 604 test (302 positive). Enhanced checkpoint selection and thresholds use validation only. Because the original test results motivated follow-up work, this report labels reuse of those 604 conversations retrospective. An independent new corpus or genuinely untouched cohort is needed for a fresh confirmation. Current-toxicity detection is not scored by the future-attack table.')
    rows=[['Follow-up operating point','Acc.','Prec.','Recall','F1','AUC']]
    for r in result['main']:rows.append([r['name'].replace(' · ',' / ')]+[f(r['metrics'][k]) for k in ('accuracy','precision','recall','f1','roc_auc')])
    table(rows,[204,60,60,60,60,60])
    story.append(Image(str(OUT/'enhanced_performance.png'),width=504,height=202))
    p('Retrospective ROC and confusion matrix for the validation-balanced operating point. Matrix rows are actual class and columns predicted class (0=no later attack; 1=later attack).','SmallCustom')
    p(f'At threshold {selection["deployment_threshold"]:.2f}, BERT alerts on {m["predicted_positive"]}/604 inputs, producing {m["confusion_matrix"][0][1]} false alerts and {m["confusion_matrix"][1][0]} missed attacks. Its F1-selected threshold is {selection["threshold"]:.2f}. Reporting both prevents a high F1 obtained through near-universal alerting from being mistaken for useful discrimination.')

    page('3. Evaluation: Comparison and Uncertainty')
    p('The original frozen experiment used a 128-token leading prefix and seed 175 as its primary BERT model; the enhanced system changes token allocation, context length, training duration, and ensembling together. A before/after difference cannot isolate the contribution of any one change. The archived original report remains the source for its original held-out claims; the follow-up does not erase a negative result or replace it with an allegedly untouched test.')
    table([['Comparison','Original BERT','Enhanced BERT ensemble'],['ROC-AUC',f(original['roc_auc']),f(m['roc_auc'])],
        ['F1 at validation-F1 threshold',f(original['f1']),f(f1m['f1'])],
        ['Operational alert count','590 / 604',f'{m["predicted_positive"]} / 604'],
        ['Operational threshold rule','Maximum validation F1','Maximum validation balanced accuracy']],[220,142,142])
    p(f'The descriptive AUC difference from original BERT is {m["roc_auc"]-original["roc_auc"]:+.3f}; the F1 difference at F1-selected thresholds is {f1m["f1"]-original["f1"]:+.3f}. Different operating rules mean the displayed operational F1 values must not be treated as a controlled threshold-independent improvement. The enhancement is useful only to the extent supported by ranking, mistakes, and input handling together.')
    table([['Enhanced seed','Selected epoch','Test AUC','Operational F1']]+[[r['run'],r['selected_epoch'],f(r['metrics']['roc_auc']),f(r['metrics']['f1'])] for r in result['seed_results']],[180,100,112,112])
    p(f'Paired connected-group bootstrap resamples {ci["groups"]} test groups 1,000 times. The enhanced BERT AUC interval is [{ci["bert_auc"][0]:.3f}, {ci["bert_auc"][1]:.3f}]. Against its matched baseline, the AUC-difference interval is [{ci["auc_difference"][0]:.3f}, {ci["auc_difference"][1]:.3f}] and operational F1-difference interval is [{ci["f1_difference"][0]:.3f}, {ci["f1_difference"][1]:.3f}]. These percentile intervals account for within-group correlation but not all model-selection or retrospective-reuse uncertainty. They do not establish transfer to other domains.')
    p('The original common-cohort TF-IDF experiment is preserved: full-text prefixes of 2/3/4 turns achieved AUC 0.567/0.608/0.635, with mean available warning lead 5.207/4.207/3.207 messages among positives. These descriptive results motivated preserving more context; they are not an enhanced BERT prefix-length study. The common cohort excludes earlier attacks and is not representative of all discussions.')

    page('3. Evaluation: Interaction and Failure Cases')
    p('The user supplied an opening whose second message contained explicit direct insults and profanity. It received a relatively high future-attack score in the original prototype, but interpreting that score as current-toxicity severity was a task mismatch. The final interface checks current text first and withholds the attack-free-opening forecast when the separate detector flags possible toxicity. The original score is not artificially increased, transformed, or replaced with a fabricated forecasting probability.')
    rows=[['Illustrative input check','Flagged','Maximum current toxic score','Windows scanned']]
    for case in verification['current_toxicity_cases']:
        rows.append([case['case'],str(case['flagged']),f(max(m['scores']['toxic'] for m in case['messages'])),sum(m['windows_scanned'] for m in case['messages'])])
    table(rows,[200,65,134,105])
    p('These are three regression examples chosen to verify behavior: a civil exchange, the user-provided abusive input, and abuse after a long neutral prefix. They are not a representative evaluation set and provide no estimate of detector accuracy or fairness. The long-input check verifies that the end of a message is scanned rather than silently dropped. Quotes and profanity without personal attacks remain potential false positives. The system does not guarantee that an unflagged opening is attack-free.')
    p('For eligible-looking inputs, the interface displays the three-seed future-attack mean, a matched baseline, operating thresholds, and exact retained input. Editing a message invalidates the previous result until resubmission. Model outputs are clearly distinguished from accuracy. The default server binds to localhost, text is not sent to a remote inference service, and malformed/empty inputs are rejected. Full model files are bundled so the demonstration is not dependent on retraining or a paid API.')
    p('Automated checks cover original data preparation and leakage boundaries, matched token limits, preservation of both long turns, short-input identity, and HTTP validation. Each enhanced checkpoint is loaded offline and used for an actual forward pass; the current-text detector is separately tested. The manifest records weight-file hashes, and the archive is integrity-checked. Completed optimizer-resume files are removed during cleanup and omitted from the deployment archive because inference needs model weights rather than optimizer state.')
    p('The final system is an operational research prototype with complete trained forecasting models and explicit handling of unsuitable inputs. It is not a production moderation system. Better generalization would require a new untouched evaluation, a context-budget ablation, calibration, and a representative current-toxicity study. The report makes no claim that the interface improvement alone raises forecast accuracy or that third-party training was performed by this team.')

    page('4. References and Resources Used')
    for ref in [
        '[1] Zhang et al. (2018). Conversations Gone Awry: Detecting Early Signs of Conversational Failure. ACL. https://aclanthology.org/P18-1125/',
        '[2] Cornell ConvoKit. CGA-WIKI corpus and metadata documentation. https://convokit.cornell.edu/documentation/awry.html',
        '[3] Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL. https://aclanthology.org/N19-1423/ ; pretrained distribution: https://huggingface.co/google-bert/bert-base-uncased',
        '[4] Unitary / Laura Hanu. unitary/toxic-bert model distribution and model card, Apache-2.0. https://huggingface.co/unitary/toxic-bert . This pinned Hugging Face model is used directly; it is not claimed to reproduce the current Detoxify library exactly.',
        '[5] Transformers BERT sequence-classification API: https://huggingface.co/docs/transformers/model_doc/bert . PyTorch autograd, AdamW and MPS: https://pytorch.org/docs/stable/index.html',
        '[6] scikit-learn TF-IDF, logistic regression and metrics: https://scikit-learn.org/stable/ . NumPy, SciPy, Matplotlib, joblib, safetensors and ReportLab support computation, persistence and report generation. Versions: requirements-enhanced-lock.txt.'
    ]:p(ref,'SmallCustom')
    for label, url in [('Project repository', 'https://github.com/QYuLure/cs175-toxic-conversation'),
                       ('Trained model downloads', 'https://github.com/QYuLure/cs175-toxic-conversation/releases/tag/models-v2')]:
        story.append(Paragraph(f'{label}: <link href="{url}" color="#087e83">{url}</link>', styles['SmallCustom']))
        plain.append(f'{label}: {url}')
    table([['Saved artifact','Purpose'],['models/enhanced/bert_seed_175, 176, 177','Three complete locally fine-tuned checkpoints and tokenizers'],['models/enhanced/baseline.joblib','Trained matched-input lexical pipeline'],['models/current_toxicity','Complete externally trained current-text classifier'],['reports/enhanced/selection.json','Validation decisions and frozen enhanced hashes'],['reports/enhanced/test_results.json','Retrospective metrics and original comparison'],['reports/enhanced/verification.json','Offline loading and illustrative input checks'],['deliverables/cs175-models-v2.zip','Deployment weights; original full runs in cs175-models-v1.zip']],[260,244])
    p('Reproduce or resume training with scripts/run_enhanced.py in the installed environment. Run scripts/app.py for local inference, or double-click Start Prototype.command on this Mac. Original full experiments remain under models/final and reports/final. The package excludes the temporary 16-example smoke model, optimizer-resume states, virtual environment, and corpus; these are not needed for the interactive demonstration. Data can be regenerated with the original download/preprocessing scripts.')
    p('Team responsibilities: the proposal and overall experimental study were team work; Yiyan Qu was responsible for model training and coding, Rui Fu for the video, and Zhiheng Xu for presentation slides. Codex assisted with coding, experiment execution, evaluation, interface design, and report drafting. Corpus and pretrained weights belong to their respective providers. Plots are generated from saved predictions; no third-party images are used.')
    def footer(c,d):
        c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#506778'));c.drawString(54,30,'CS 175 | Enhanced Final Report | Group 19');c.drawRightString(558,30,str(d.page))
    path=OUT/'CS175_Final_Report_Enhanced.pdf'
    SimpleDocTemplate(str(path),pagesize=letter,leftMargin=54,rightMargin=54,topMargin=44,bottomMargin=54).build(story,onFirstPage=footer,onLaterPages=footer)
    (OUT/'CS175_Final_Report_Enhanced.txt').write_text('\n\n'.join(plain));print(path)

if __name__=='__main__':main()
