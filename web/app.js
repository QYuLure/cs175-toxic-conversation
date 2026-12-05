const $=id=>document.getElementById(id);let requestVersion=0;
function resetResult(){requestVersion++;$('results').innerHTML='<div class="empty"><h3>Ready for a new forecast</h3><p class="hint">Submit the updated opening to see its result.</p></div>';$('error').textContent='';}
for(const id of ['message1','message2','speaker1','speaker2'])$(id).addEventListener('input',resetResult);
function example(a,b){$('message1').value=a;$('message2').value=b;$('speaker1').value='A';$('speaker2').value='B';resetResult();}
$('civil').onclick=()=>example('I think this paragraph needs another source. The current citation does not support the date.','Thanks for checking. Could you share the source you found so we can compare them?');
$('tense').onclick=()=>example('You keep reverting this paragraph without discussing the sources. I have explained this twice.','I disagree with your interpretation. Please stop restoring the same version before we reach agreement.');
$('abusive').onclick=()=>example('Could we discuss the sources for this paragraph?', 'You are an idiot. Shut up. Fuck you.');
$('clear').onclick=()=>example('','');
function line(parent,tag,text,className){let el=document.createElement(tag);el.textContent=text;if(className)el.className=className;parent.appendChild(el);return el;}
function renderAnalysis(data){
  $('results').replaceChildren();
  const current=data.current_toxicity;
  if(current){
    const block=line($('results'),'div','','model');
    line(block,'h3','Current-message toxicity');
    line(block,'p',current.flagged?'Possible toxicity already present':'No current toxicity flagged','badge'+(current.flagged?' alert':''));
    const names={toxic:'Toxic language',severe_toxic:'Severe toxicity',obscene:'Profanity',threat:'Threat',insult:'Insult',identity_hate:'Identity-based hate'};
    for(const message of current.messages){
      const ordered=Object.entries(message.scores).sort((a,b)=>b[1]-a[1]);
      const row=line(block,'div','','score-row');
      line(row,'span','Message '+message.message+' · '+names[ordered[0][0]],'hint');
      line(row,'span',ordered[0][1].toFixed(3),'score');
      line(block,'p',ordered.slice(0,3).map(([key,value])=>names[key]+' '+value.toFixed(3)).join(' · '),'hint');
    }
    line(block,'p','Separate pretrained toxicity classifier · fixed threshold 0.50 · uncalibrated scores','hint');
  }else line($('results'),'p','Current-text check is unavailable. Forecast eligibility is unverified.','note');
  if(data.forecast_applicable===false){
    line($('results'),'h3','Early-warning forecast not applicable');
    line($('results'),'p',data.forecast_note,'note');
    line($('results'),'p','A high current-toxicity score does not prove that the future-prediction model is accurate. Review the current messages directly.','hint');
    return;
  }
  line($('results'),'h3','Future-attack forecast');
  for(const result of data.results){
    const section=line($('results'),'div','','model');line(section,'h3',result.model);
    const row=line(section,'div','','score-row');line(row,'div',result.score.toFixed(3),'score');
    line(row,'span',result.prediction?'Alert: later attack predicted':'No alert at operating threshold','badge'+(result.prediction?' alert':''));
    const meter=line(section,'div','','meter');line(meter,'div','','fill').style.width=(result.score*100)+'%';
    line(meter,'div','','threshold').style.left=(result.threshold*100)+'%';
    line(section,'p','Future-attack score · validation-selected threshold '+result.threshold.toFixed(2),'hint');
  }
  if(data.threshold_note)line($('results'),'p',data.threshold_note,'hint');
  const d=line($('results'),'details','');line(d,'summary',(data.truncated?'Input shortened':'Full input retained')+' · '+data.token_count+' / '+data.max_tokens+' tokens');
  line(d,'p','Exact retained input sent to both forecasting models:','hint');line(d,'pre',data.retained_text);
}
$('predictForm').onsubmit=async e=>{
  e.preventDefault();const version=++requestVersion;
  const messages=[1,2].map(i=>({speaker:$('speaker'+i).value,text:$('message'+i).value}));
  $('predict').disabled=true;$('predict').textContent='Checking and predicting…';$('error').textContent='';
  try{
    const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({messages})});
    const data=await response.json();if(!response.ok)throw Error(data.error||'Prediction failed');
    if(version===requestVersion)renderAnalysis(data);
  }catch(err){if(version===requestVersion)$('error').textContent=err.message;}
  finally{$('predict').disabled=false;$('predict').textContent='Analyze conversation';}
};
function metricRow(name,m){const tr=document.createElement('tr');line(tr,'td',name);for(const key of ['accuracy','precision','recall','f1','roc_auc'])line(tr,'td',m[key].toFixed(3));$('metricsBody').appendChild(tr);}
async function loadStatus(){try{const r=await fetch('/api/status');if(!r.ok)throw Error('Status unavailable');const s=await r.json();$('status').textContent=s.bert_ready&&s.current_toxicity_ready?'Enhanced models ready':'Model files missing — see README';$('metricsBody').replaceChildren();if(s.test){$('evalLabel').textContent=(s.enhanced?'Follow-up evaluation · ':'Original held-out test · ')+s.test.main_count+' conversations';$('evalNote').textContent=s.enhanced?'Future-attack models only. Enhanced settings use validation; this original test cohort was previously inspected, so the follow-up is retrospective. Current-toxicity detection is not scored by this table.':'Original frozen future-attack experiment. Current-toxicity detection is a separate added module and is not scored by this table.';for(const m of s.test.main)metricRow(m.name,m.metrics);}else{if(s.bert)metricRow('BERT · selected threshold',s.bert.validation_selected_threshold);metricRow('TF-IDF · selected threshold',s.baseline.validation_selected_threshold);metricRow('TF-IDF · threshold 0.50',s.baseline.validation_threshold_0_5);metricRow('Always positive',s.baseline.always_positive);}}catch(e){$('status').textContent='Server unavailable';$('error').textContent=e.message;}}
async function loadCases(){try{const r=await fetch('/api/examples');const rows=await r.json();for(const outcome of ['FP','FN','TP','TN']){let row=rows.find(r=>r.outcome===outcome);if(!row)continue;const b=line($('caseControls'),'button',{'FP':'False alert','FN':'Missed attack','TP':'Correct alert','TN':'Correct no alert'}[outcome]);b.onclick=()=>{$('caseMeta').textContent='Conversation '+row.conversation_id+' · baseline score '+row.probability.toFixed(3)+' · continuation label '+row.label;$('caseText').textContent=row.text;};}}catch(e){$('caseMeta').textContent='Examples could not be loaded.';}}
loadStatus();loadCases();setInterval(loadStatus,60000);
