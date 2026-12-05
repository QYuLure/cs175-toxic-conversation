"""Build the final academic report directly from frozen experimental artifacts."""
import csv
import json
from pathlib import Path
from html import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak,KeepTogether

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/final'
WIDTH=504


def main():
    result=json.loads((OUT/'test_results.json').read_text())
    protocol=json.loads((OUT/'selection.json').read_text())
    policy=json.loads((OUT/'text_policy.json').read_text())
    bert=json.loads((OUT/protocol['bert_run']/'metrics.json').read_text())
    baseline=json.loads((OUT/'baseline/main_prefix_2/metrics.json').read_text())
    examples=json.loads((OUT/'test_examples.json').read_text())
    prep=json.loads((ROOT/'reports/preprocessing_summary.json').read_text())
    bm=result['main'][0]['metrics'];lm=result['main'][2]['metrics'];ci=result['confidence_intervals']
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='TitleCustom',fontName='Helvetica-Bold',fontSize=26,leading=30,textColor=colors.HexColor('#102b3b'),spaceAfter=18))
    styles.add(ParagraphStyle(name='BodyCustom',fontName='Helvetica',fontSize=10,leading=14,spaceAfter=9,textColor=colors.HexColor('#263d4a')))
    styles.add(ParagraphStyle(name='SmallCustom',fontName='Helvetica',fontSize=8.2,leading=11,spaceAfter=6,textColor=colors.HexColor('#506778')))
    styles.add(ParagraphStyle(name='H1Custom',fontName='Helvetica-Bold',fontSize=17,leading=21,spaceAfter=12,textColor=colors.HexColor('#087e83')))
    styles.add(ParagraphStyle(name='H2Custom',fontName='Helvetica-Bold',fontSize=11.5,leading=15,spaceBefore=7,spaceAfter=7,textColor=colors.HexColor('#102b3b')))
    styles.add(ParagraphStyle(name='CellCustom',fontName='Helvetica',fontSize=8.3,leading=10.5,textColor=colors.HexColor('#263d4a')))
    story=[];text=[]
    def p(value,style='BodyCustom'):
        story.append(Paragraph(escape(value).replace('\n','<br/>'),styles[style]));text.append(value+'\n')
    def h(value):p(value,'H2Custom')
    def page(title):
        if story:story.append(PageBreak())
        p(title,'H1Custom')
    def table(rows,widths):
        formatted=[[Paragraph(escape(str(v)),styles['CellCustom']) for v in row] for row in rows]
        t=Table(formatted,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7f2f4')),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
            ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),
            ('LINEBELOW',(0,0),(-1,-1),.4,colors.HexColor('#d9e4eb'))]))
        story.extend([t,Spacer(1,10)]);text.extend([' | '.join(map(str,row)) for row in rows]);text.append('\n')
    def figure(name,height,caption):
        story.append(Image(str(OUT/name),width=WIDTH,height=height));p(caption,'SmallCustom')
    def interval(values):return f'[{values[0]:.3f}, {values[1]:.3f}]'
    f=lambda value:f'{value:.3f}'

    p('EARLY PREDICTION OF\nTOXIC CONVERSATIONS','TitleCustom')
    p('CS 175 - Project in Artificial Intelligence | Fall 2026\nFinal Project Report | Group 19\nRui Fu, Zhiheng Xu, Yiyan Qu','SmallCustom')
    p('1. Project Summary','H1Custom')
    p('Our task is to forecast whether a recorded online discussion will later contain a personal attack, using only its first two non-attacking messages. For eligible conversations, the target is 1 if any annotated attack occurs in the remaining recorded messages, and 0 otherwise. The input never includes the continuation, attack annotations, or conversation identifiers as features. The motivation is to study early warning signals while a discussion may still be recoverable, following the task introduced by Zhang et al. [1].')
    p('This differs from recognizing toxic language already present. Civil disagreement can remain constructive or become hostile; the same opening can lead to different outcomes. Short prefixes provide incomplete context, implicit escalation is difficult to identify lexically, and annotations and conversation ordering are imperfect. Machine learning provides a way to estimate patterns across examples, but cannot remove this uncertainty or establish causation.')
    p('We completed an end-to-end local prototype: reproducible corpus preparation, leakage-aware grouped partitions, a TF-IDF/logistic-regression baseline, full fine-tuning of pretrained BERT-base, validation-only model selection, three-seed evaluation, frozen held-out testing, and a browser interface that loads the trained checkpoints and performs real inference. Two messages enter the interface; the output contains each model\'s score, selected-threshold prediction, and exact retained text. The working system is the main response to the progress feedback requesting a trained BERT prototype.')
    p(f'On the {result["main_count"]}-conversation test set, primary BERT achieves ROC-AUC {bm["roc_auc"]:.3f} and F1 {bm["f1"]:.3f}, versus matched-input logistic regression at ROC-AUC {lm["roc_auc"]:.3f} and F1 {lm["f1"]:.3f}. The absolute F1 difference is {result["target_f1_difference"]:+.3f}; the proposed +0.030 target was {"met" if result["target_met"] else "not met"}. These results demonstrate a functioning research system, not a deployment-ready moderation tool. The always-positive baseline and uncertainty intervals are necessary to interpret the apparent F1 performance.')
    h('Delivered scope and deliberate limitations')
    p('The required two-message BERT comparison is implemented. Prefix-length experiments use separately fitted TF-IDF models on a common cohort; we do not claim a BERT prefix-length comparison. The optional BERT+LSTM extension was not implemented. To make full BERT-base training practical on an 8GB Apple M2, the fixed input budget is 128 tokens including special tokens, within BERT\'s 512-token maximum. This compute tradeoff discards substantial context and is a limitation, not an algorithmic improvement.')

    page('2. System Architecture and Approaches')
    h('Components and data flow')
    table([['Component','Input','Output / responsibility'],
        ['Corpus preparation','Official CGA-WIKI archive [2]','Checked archive; validated messages; ordered conversations'],
        ['Group assignment','Page, pair, duplicate links','Fixed train/validation/test memberships'],
        ['Example construction','Ordered non-header messages','Attack-free prefix; future-attack target in separate label'],
        ['Shared text policy','Prefix with local speaker/turn markers','Original-character prefix within 128 BERT tokens'],
        ['Training / selection','Train text and labels; validation scores','TF-IDF model and fine-tuned BERT checkpoints, thresholds'],
        ['Local inference','Two user-supplied messages','Same preprocessing; actual model scores and binary forecasts'],
        ['Final evaluation','Frozen checkpoints + held-out test','Metrics, paired intervals, examples, figures']], [105,150,249])
    h('Data and chronological reconstruction')
    p('CGA-WIKI contains 4,188 conversations and 30,021 comments from Wikipedia talk pages [2]. We remove 3,833 section headers, normalize whitespace and links, and preserve punctuation and negation. Speaker metadata is replaced with conversation-local [SPEAKER_1], [SPEAKER_2], etc.; [TURN] separates messages. Names written inside message text are not automatically redacted. The resulting text is the only model feature.')
    p('Replies are ordered parent-before-child using a topological traversal; timestamps and utterance IDs break ties among available nodes. There are 1,215 external-parent references, 84 invalid self-replies, and 1,338 internal reply edges whose parent timestamp is later than the child\'s. External parents fall back to timestamp ordering; self-replies are ignored; other cycles are rejected. This is a deterministic linearization of branching threads, not guaranteed real-world chronology.')
    h('Eligibility and split isolation')
    p('A k-message example requires more than k non-header messages, no annotated attack among the first k, and nonempty normalized text in every prefix message. Ineligible conversations are excluded rather than repaired by deleting attacks. The label is computed only from the continuation. Page IDs, matched pairs, and normalized full/prefix duplicates form transitive groups before eligibility filtering. The 4,188 conversations form 1,816 groups, with largest size 22. A seeded, size-based allocator targets 70/15/15 partitions without balancing labels; original dataset splits are retained for audit but replaced.')
    p('The common cohort requires eligibility at all k in {2,3,4}, with consistent memberships and labels. Grouping controls these known leakage paths but does not eliminate paraphrases or speakers shared across pages. Audit files may contain future-derived metadata and are never training features. Preprocessing verifies label agreement, group separation, and full-prefix duplicate separation.')

    page('2. Approaches: Training and Reproducibility')
    h('Matched text, two different representations')
    p('The tokenizer is pinned google-bert/bert-base-uncased [3,4]. We keep the earliest original-character substring that fits 126 content WordPieces plus [CLS]/[SEP], using tokenizer offsets and re-tokenizing to verify the budget. Both models receive exactly that retained substring. This preserves the original case and punctuation for the baseline; BERT\'s uncased tokenizer applies its own normalization. Marker strings use ordinary vocabulary tokens, not newly trained special embeddings. Text selection is deterministic and independent of labels.')
    h('TF-IDF + logistic regression')
    p('The baseline uses lowercase word/punctuation unigrams and bigrams, retains contractions and stopwords, requires document frequency >=2, caps the vocabulary at 50,000 features, uses sublinear term frequency 1+log(tf), smoothed IDF log((1+n)/(1+df))+1, and L2-normalizes each vector. The vocabulary and IDF are fit on train only. Logistic regression computes sigmoid(w^T x + b) with L2 regularization; LBFGS uses max_iter=2000 and tolerance=1e-5. C is selected from {0.1,1,10,100} by validation ROC-AUC; ties prefer smaller C. This is inexpensive and interpretable through lexical coefficients, but cannot model context as flexibly as a Transformer.')
    h('Fine-tuned BERT-base')
    p('A two-class linear head is attached to the pooled BERT representation, and all encoder parameters are fine-tuned using cross-entropy. AdamW uses weight decay 0.01, gradient norm clipping at 1.0, a 10% warmup followed by linear decay, micro-batch size 2, and gradient accumulation over 8 batches (nominal effective batch 16). Dynamic padding limits wasted computation. Each run trains for two epochs, selecting the epoch with highest validation ROC-AUC, ties earlier. Candidate learning rates are 1e-5 and 2e-5 on seed 175. The selected rate is repeated with seeds 176 and 177; each seed selects its own checkpoint and threshold on validation. GPU caches are released periodically to reduce memory pressure.')
    p(f'The chosen rate is {protocol["selected_learning_rate"]:g}, with primary seed 175 and epoch {bert["selected_epoch"]}. A BERT run processes all 2,846 training examples, not the 16-example smoke test. The smoke test only verified execution and is excluded from selection and reported results. BERT can transfer contextual language knowledge from pretraining, but is more expensive, sensitive to seeds and optimization, and prone to overfitting on this small corpus. Its pretraining data may overlap Wikipedia text; we have not audited that overlap.')
    h('Threshold selection and executable artifacts')
    p('For each selected model, validation positive-class F1 selects a threshold over 0.05 through 0.95 in steps of 0.01; ties prefer the value closest to 0.5, then the higher value. The fixed 0.50 operating point is also reported. selection.json freezes checkpoint hashes, thresholds, selection rules, and the primary seed before final evaluation. Saved safetensors checkpoints and joblib pipelines are loaded by scripts/app.py. Exact installed package versions are recorded in requirements-final-lock.txt; the tokenizer/model revision is recorded in text_policy.json. Deterministic seeds support repeatability but do not guarantee bitwise identical MPS results across hardware and library versions.')

    page('3. Evaluation: Setup and Main Test Results')
    p('Each conversation contributes one binary prediction. Accuracy measures correctness, precision measures true attacks among alerts, recall measures detected positives, and F1=2PR/(P+R). ROC-AUC measures ranking; 0.5 is chance. Selected and fixed thresholds plus constant baselines expose nearly universal alerting.')
    table([['Dataset','Train','Validation','Test'],['Two-message main','2,846 (1,410 positive)','617 (306 positive)',f'{result["main_count"]} ({result["positive_count"]} positive)'],['Common 2/3/4 cohort','2,275','478','484']],[135,123,123,123])
    p('All model fitting uses training data. Validation chooses C, BERT learning rate/checkpoint, and thresholds; validation scores are therefore optimistically selected development estimates. The fixed primary seed is 175, not the best test seed. Test predictions are produced only after protocol freezing, with no subsequent retuning. The replaced page/pair-aware splits differ from the original papers, so these scores are not a direct reproduction of their benchmark numbers.')
    rows=[['Test model / operating point','Acc.','Prec.','Recall','F1','AUC']]
    for r in result['main']:
        rows.append([r['name'].replace(' · ',' / ')]+[f(r['metrics'][key]) for key in ('accuracy','precision','recall','f1','roc_auc')])
    table(rows,[204,60,60,60,60,60])
    figure('test_performance.png',148,'Held-out two-message test results. Confusion matrices use the validation-selected thresholds; rows are actual class and columns are predicted class, with 0=no later attack and 1=later attack. The same 604 conversations and retained text are used for the primary comparison.')
    p(f'BERT alerts on {bm["predicted_positive"]}/{result["main_count"]} conversations at threshold {bert["threshold"]:.2f}; TF-IDF alerts on {lm["predicted_positive"]}/{result["main_count"]} at {baseline["threshold"]:.2f}. BERT makes {bm["confusion_matrix"][0][1]} false alerts and misses {bm["confusion_matrix"][1][0]} attacks. Validation-F1 optimization does not account for moderation costs. The +3-point F1 goal was {"achieved" if result["target_met"] else "not achieved"}.')

    page('3. Evaluation: Uncertainty and Sensitivity')
    h('Paired uncertainty at the correct sampling unit')
    p(f'We resample the {ci["groups"]} connected test groups, with replacement, for 1,000 paired bootstrap replicates using seed 175. Each sampled group contributes all its conversations, preserving dependence induced by page/pair/duplicate grouping. The two models use the same resampled indices. The 2.5th and 97.5th percentiles give descriptive 95% intervals; they are not a guarantee about new domains and do not include all training/selection uncertainty.')
    table([['Quantity','Point estimate','95% group-bootstrap interval'],
        ['BERT ROC-AUC',f(bm['roc_auc']),interval(ci['bert_auc'])],
        ['TF-IDF ROC-AUC',f(lm['roc_auc']),interval(ci['baseline_auc'])],
        ['BERT - TF-IDF F1',f(result['target_f1_difference']),interval(ci['f1_difference'])],
        ['BERT - TF-IDF ROC-AUC',f(bm['roc_auc']-lm['roc_auc']),interval(ci['auc_difference'])]],[202,100,202])
    h('Training-seed variability')
    rows=[['Seed','Selected epoch','Threshold','Test F1','Test AUC']]
    for item in result['seed_results']:
        run=json.loads((OUT/item['run']/'metrics.json').read_text())
        rows.append([item['seed'],run['selected_epoch'],f(item['threshold']),f(item['metrics']['f1']),f(item['metrics']['roc_auc'])])
    table(rows,[70,120,104,105,105])
    ss=result['seed_summary']
    stdf='not estimable' if ss['f1']['std'] is None else f(ss['f1']['std'])
    stda='not estimable' if ss['roc_auc']['std'] is None else f(ss['roc_auc']['std'])
    p(f'Across {len(result["seed_results"])} completed seeds, mean test F1 is {ss["f1"]["mean"]:.3f} (sample SD {stdf}) and mean ROC-AUC is {ss["roc_auc"]["mean"]:.3f} (sample SD {stda}). These are repeated fits on the same split, not independent datasets or cross-validation. The primary result remains seed 175; no best-test-seed selection is performed.')
    h('Input-budget and overlap audit')
    dp=policy['datasets']
    p(f'Truncation affects {dp["prefix_2/train"]["truncated"]}/2846 training prefixes, {dp["prefix_2/val"]["truncated"]}/617 validation prefixes, and {dp["prefix_2/test"]["truncated"]}/604 test prefixes. In {dp["prefix_2/test"].get("second_turn_marker_missing","unrecorded")}/604 test inputs, even the second-turn marker is absent after truncation. Consequently, the nominal two-message task often supplies less than two complete messages. This can suppress conversational cues and limits comparisons to longer-context systems.')
    p('A post-truncation exact, case-insensitive audit found one train/validation collision: training conversation 575697309.2726.2726 and validation conversation 767556183.1101.1101. It affects 1/617 validation examples and can slightly bias model selection; memberships and selection rules were not altered after identifying it. There are no main-test retained-text collisions with train/validation and no cross-partition collisions in the common-cohort retained text. This audit does not rule out near-duplicates or pretraining contamination.')

    page('3. Evaluation: Prefix Length and Warning Time')
    p('The secondary experiment compares separately fitted TF-IDF models at k=2,3,4 on exactly the same 2,275 training, 478 validation, and 484 test conversations. The paired cohort prevents changes in eligible sample composition from masquerading as a prefix-length effect. We report both original full-prefix models and models refit on the 128-token policy. This is a baseline ablation; BERT was fine-tuned only for the main two-message task, so these curves cannot be claimed as BERT improvement with more turns.')
    rows=[['Policy','Messages','Test AUC','Test F1','Mean warning turns']]
    for item in result['common_prefix']:
        rows.append([item['policy'],item['prefix_length'],f(item['metrics']['roc_auc']),f(item['metrics']['f1']),f(item['warning_messages_mean'])])
    table(rows,[105,79,100,100,120])
    figure('prefix_warning_tradeoff.png',176,'Common-cohort test results and available warning lead. Lead is the one-based number of messages after the opening until the first annotated attack, evaluated only on positive conversations. It is not wall-clock time or the lead time of correct alerts specifically.')
    p('The full-text and truncated models answer different context-budget questions. A strict leading-token budget often removes the additional third/fourth message, so additional nominal turns need not supply additional information. Differences here are descriptive and should not be treated as causal effects of waiting or statistically established improvements; no multiple-comparison claim is made.')
    p('Warning time necessarily decreases as more observed messages are consumed. The lead-time calculation uses a separate audit file only after model prediction; future attack positions never enter model features. Our conclusion is therefore about the tradeoff between available prefix information and remaining recorded messages before attack, not about the effect of an intervention. The common cohort also excludes conversations with earlier attacks, so it does not describe all Wikipedia discussions.')

    page('3. Evaluation: Errors, Demo, and Conclusions')
    h('Qualitative examples from the held-out set')
    p('We export the two most extreme model scores in each outcome category, at both the selected BERT threshold and fixed 0.50 thresholds. These deliberately selected cases illustrate failure modes, not category prevalence. The label describes the recorded continuation, which is withheld from the input. Excerpts below are shortened for readability; the complete retained inputs, conversation IDs, thresholds, and predictions are saved in test_examples.json.')
    for outcome,title in [('FP','False alert'),('FN','Missed attack')]:
        candidates=[r for r in examples if r['model']=='bert_fixed' and r['outcome']==outcome]
        if candidates:
            r=candidates[0];excerpt=r['text'].replace('\n',' ')[:440].replace('\u25ba','[pointer symbol]')
            h(f'{title} at threshold 0.50: score {r["probability"]:.3f}')
            p(f'Conversation {r["conversation_id"]}; recorded-continuation label {r["label"]}. Input excerpt: "{excerpt}"','SmallCustom')
    p('The false alert includes disagreement about consensus and accusations of process abuse, yet the recorded continuation is labeled attack-free. The missed case begins with a procedural question about NFL article naming and a tentative reply; the later attack is not directly visible in this opening. These examples show why disagreement is not sufficient evidence of future attack, and a neutral-looking opening cannot rule one out. They do not establish a psychological cause or a representative error taxonomy. The displayed pointer symbol is described in brackets for font compatibility; saved input text is unchanged.')
    h('Interactive prototype and verification')
    p('The local browser form accepts two message texts and speaker identities, normalizes them using the same routine as corpus preparation, applies the shared tokenizer policy, and passes the retained string to both saved models. Scores, thresholds, binary decisions, and retained input are displayed. Illustrative example buttons are explicitly unlabeled; validation error cases are clearly distinguished from those examples. Empty, malformed, oversized, and cross-origin requests are rejected. The app binds only to localhost and does not send submitted text to a hosted inference API.')
    p('Automated tests cover reply ordering, future-only labels, group isolation, training-only vocabulary fitting, known metric calculations, threshold ties, local speaker mapping, the token budget, and HTTP validation. The demonstration guide provides a three-minute sequence and explicit limitations. A functioning prototype is established by trained checkpoint loading and live predictions; it does not require a complex production interface.')
    h('Conclusions and next steps supported by the evidence')
    p(f'We achieved an executable BERT-based forecasting system and a reproducible comparison. The main F1 target was {"met" if result["target_met"] else "not met"}. The test AUC difference is {bm["roc_auc"]-lm["roc_auc"]:+.3f} with interval {interval(ci["auc_difference"])}. {"Because this interval includes zero, this evaluation does not establish a reliable ranking improvement." if ci["auc_difference"][0]<=0<=ci["auc_difference"][1] else "This interval describes this sampled grouped test set; it does not establish generalization to other domains."} A useful future study would allocate tokens across messages, use a larger context budget on suitable hardware, perform group-based calibration/operating-point selection, and evaluate on new domains. Those changes require a new evaluation design; this test set must not become a tuning set.')

    page('4. References and Resources Used')
    references=[
      '[1] Zhang, J., Chang, J., Danescu-Niculescu-Mizil, C., Dixon, L., Hua, Y., Taraborelli, D., and Thain, N. (2018). Conversations Gone Awry: Detecting Early Signs of Conversational Failure. ACL, pp. 1350-1361. https://aclanthology.org/P18-1125/',
      '[2] Cornell ConvoKit. Conversations Gone Awry Dataset - Wikipedia version (CGA-WIKI). Corpus, schema, section-header and attack annotations. https://convokit.cornell.edu/documentation/awry.html',
      '[3] Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL-HLT, pp. 4171-4186. https://aclanthology.org/N19-1423/',
      '[4] Hugging Face model distribution: google-bert/bert-base-uncased. Revision 86b5e0934494bd15c9632b12f734a8a67f723594. Pretrained weights and tokenizer. https://huggingface.co/google-bert/bert-base-uncased',
      '[5] Hugging Face Transformers. BERT model and sequence-classification documentation. https://huggingface.co/docs/transformers/model_doc/bert',
      '[6] scikit-learn. TfidfVectorizer, LogisticRegression, and classification metric implementations. https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html ; https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html',
      '[7] PyTorch. Autograd, AdamW, DataLoader, and MPS execution. https://pytorch.org/docs/stable/index.html',
      '[8] NumPy, SciPy, Matplotlib, joblib, safetensors, and ReportLab support numerical computation, plotting, checkpoint persistence, and report generation. Exact experiment dependencies: requirements-final-lock.txt. Report builder dependency: requirements-report.txt.'
    ]
    for ref in references:p(ref,'SmallCustom')
    h('Reproducibility map')
    table([['Artifact / entry point','Purpose'],['scripts/setup_bert.py; scripts/prepare_final.py','Pinned tokenizer and identical retained input datasets'],['scripts/train_baseline.py; scripts/train_bert.py','Training and validation selection only'],['scripts/finish_experiments.py','Resume candidate/seed runs, freeze, then evaluate'],['scripts/freeze_protocol.py; scripts/evaluate_final.py','Frozen model hashes; held-out metrics and plots'],['scripts/app.py; web/index.html','Local working prototype'],['reports/final/*.json and *_predictions.csv','Machine-readable results, settings, audit and predictions'],['reports/DEMO_GUIDE.txt; README.md','Run commands, demonstration sequence and limitations']],[240,264])
    h('Resource and assistance disclosure')
    p('The corpus and pretrained model belong to their respective providers. No third-party images were used; plots are generated from the saved experimental predictions. Original preprocessing/baseline code is extended with local training and serving code, using the libraries listed above. OpenAI Codex assisted with implementation, experiment execution, evaluation code, prototype design, and this report draft. Team members should review the artifacts, verify their understanding, and ensure the disclosure follows course requirements. This draft does not claim that unperformed manual review or authorship work has been completed.')
    p('The original progress-report files are preserved. The final implementation and evaluation directly address the feedback prioritizing BERT and a simple working system. No course submission, email, or GitHub push is performed by the prototype or report-generation scripts.','SmallCustom')
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor('#d9e4eb'));canvas.line(54,43,558,43)
        canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#506778'))
        canvas.drawString(54,30,'CS 175 | Early Prediction of Toxic Conversations | Group 19')
        canvas.drawRightString(558,30,str(doc.page))
    pdf=OUT/'CS175_Final_Report.pdf'
    SimpleDocTemplate(str(pdf),pagesize=letter,rightMargin=54,leftMargin=54,topMargin=45,bottomMargin=57,
        title='Early Prediction of Toxic Conversations - Final Report',author='Group 19').build(story,onFirstPage=footer,onLaterPages=footer)
    (OUT/'CS175_Final_Report.txt').write_text('\n'.join(text))
    print(pdf)


if __name__=='__main__':main()
