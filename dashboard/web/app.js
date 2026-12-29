'use strict';
const $=selector=>document.querySelector(selector);
const $$=selector=>Array.from(document.querySelectorAll(selector));
const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=value=>value==null?'—':Number(value).toLocaleString('zh-CN');
const pct=(value,digits=2)=>value==null?'—':`${(Number(value)*100).toFixed(digits)}%`;
function screeningRate(rate){
  const rounded=pct(rate,2);
  if(!(rate>0&&rate<1)||!['0.00%','100.00%'].includes(rounded))return rounded;
  const digits=Math.max(4,Math.ceil(-Math.log10(100*Math.min(rate,1-rate))));
  return pct(rate,digits);
}
const englishNames={en:'English',ja:'Japanese',ko:'Korean',id:'Indonesian',pt:'Portuguese',es:'Spanish',vi:'Vietnamese',th:'Thai'};
const iconPaths={
  grid:'<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  route:'<rect x="3" y="3" width="6" height="6" rx="1.5"/><rect x="15" y="15" width="6" height="6" rx="1.5"/><path d="M9 6h6a3 3 0 0 1 0 6H9a3 3 0 0 0 0 6h6"/>',
  globe:'<circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/>',
  chevron:'<path d="m7 10 5 5 5-5"/>',
  'arrow-right':'<path d="M5 12h14m-5-5 5 5-5 5"/>',
  'arrow-left':'<path d="M19 12H5m5-5-5 5 5 5"/>',
  refresh:'<path d="M20 7v5h-5M4 17v-5h5"/><path d="M6.1 6.1A8 8 0 0 1 19.8 10M4.2 14A8 8 0 0 0 17.9 17.9"/>',
  download:'<path d="M12 3v12m-4-4 4 4 4-4M4 16v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>',
  search:'<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 4.5 4.5"/>',
  menu:'<path d="M4 6h16M4 12h16M4 18h16"/>',
  expand:'<path d="M8 3H3v5m13-5h5v5M3 16v5h5m8 0h5v-5"/>',
  wave:'<path d="M3 10v4m4-8v12m5-16v20m5-16v12m4-8v4"/>',
  play:'<path d="m9 5 11 7-11 7z" fill="currentColor" stroke="none"/>',
  pause:'<path d="M9 5v14M16 5v14" stroke-width="3"/>'
};
const icon=name=>`<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${iconPaths[name]||iconPaths.grid}</svg>`;
function fillIcons(root=document){root.querySelectorAll('[data-icon]').forEach(el=>{el.innerHTML=icon(el.dataset.icon);});}
const state={data:null,signature:'',view:'',language:null,batch:'overview',tab:'voices',voiceFilter:'retained',query:'',sort:'duration-desc',page:1,busy:false,allRules:false};
const knownSum=(items,key)=>{const values=items.map(item=>item[key]).filter(value=>value!=null);return values.length?values.reduce((a,b)=>a+Number(b),0):null;};
const commonVoiceJaId='common-voice-ja-27';
const isAlignedJaBatch=dataset=>['duplexchat-ja','genshin-ja','ja-50000h'].includes(dataset?.id)&&dataset.aligned_references;
const hasFinalListening=dataset=>dataset?.final_listening_count!=null;
const isJaCerBatch=dataset=>dataset?.id===commonVoiceJaId||isAlignedJaBatch(dataset)||hasFinalListening(dataset);
const datasetSubsetLabel=dataset=>dataset.id===commonVoiceJaId?'':dataset.subset;
const datasetLabel=(dataset,subset=datasetSubsetLabel(dataset))=>[dataset.name,subset].filter(Boolean).join(' · ');
const hasStageListening=dataset=>dataset.stage_listening_available??(dataset.listening_available!==false);
const reviewAccessMessage='请在当前浏览器使用项目审听链接开启试听。';
let reviewLinkError='';
const errorMetric=code=>['ja','ko','th'].includes(code)?'CER':'WER';
const asrLabel={passed:'ASR 达标',rejected:'ASR 超限',pending:'ASR 待判'};
const cerLabel={passed:'CER 通过',rejected:'CER 不通过',pending:'CER 待判'};
const limitPercent=rate=>Number(rate).toLocaleString('zh-CN',{style:'percent',minimumFractionDigits:2,maximumFractionDigits:8});
const gateRule=gate=>`每音色汇总 ${gate.metric.toUpperCase()} ≤ ${limitPercent(gate.max_error_rate)}`;
const gateCounts=gate=>`达标 ${num(gate.passed)} 组，超限 ${num(gate.rejected)} 组，待判 ${num(gate.pending)} 组`;
const sourceNames=language=>Array.from(new Set(language.datasets.map(dataset=>dataset.name))).join(' / ');
const referenceRange=dataset=>dataset.reference_min_duration_s==null||dataset.reference_max_duration_s==null?'—':
  `${num(dataset.reference_min_duration_s)}–${num(dataset.reference_max_duration_s)} 秒`;
const statusClass=item=>['evaluation_complete','screening_complete','annotation_complete','delivered','pilot_complete'].includes(item.status_code)?'complete':/review|asr|partial|failed|interrupted/.test(item.status_code||'')?'review':'';
const statusBadge=item=>`<span class="status-label ${statusClass(item)}">${esc(item.status||'待开始')}</span>`;
const languageSymbol=language=>`<span class="language-symbol lang-${esc(language.code)}">${esc(language.code.toUpperCase())}</span>`;
function renderNavigation(){
  $('#language-nav').innerHTML=state.data.languages.map(language=>`<a class="language-link" href="#languages/${esc(language.code)}" data-language="${esc(language.code)}"><span class="language-dot"></span><span>${esc(language.name)}</span><span class="lang-nav-count" title="最终评测通过" aria-label="最终评测通过 ${num(language.final_passed)} 个">${num(language.final_passed)}</span></a>`).join('');
}
function quotaCell(cell){
  return `<div class="quota-cell ${cell.met?'quota-met':''}" aria-label="已有${num(cell.existing)}，目标${num(cell.target)}，${cell.met?(cell.target?'已足':'无需补充'):'还需'+num(cell.remaining)}"><strong>${num(cell.existing)}<span>/</span>${num(cell.target)}</strong>${cell.met?`<small>${cell.target?'已足':'无需补充'}</small>`:''}</div>`;
}
function quotaTable(quota){
  if (!quota.groups.length) return '<p class="muted">未配置本地配额。</p>';
  return `<table class="quota-table"><thead><tr><th>年龄</th><th>男 · 已有 / 目标</th><th>男 · 待补</th><th>女 · 已有 / 目标</th><th>女 · 待补</th></tr></thead><tbody>${quota.groups.map(group=>`<tr data-age="${esc(group.code)}"><td><span class="age-code">${esc(group.code)}</span><strong class="age-name">${esc(group.name)}</strong></td><td>${quotaCell(group.male)}</td><td class="quota-remaining">${num(group.male.remaining)}</td><td>${quotaCell(group.female)}</td><td class="quota-remaining">${num(group.female.remaining)}</td></tr>`).join('')}</tbody><tfoot><tr><td>合计</td><td colspan="4">原目标 <strong>${num(quota.target)}</strong><span>·</span>已有 <strong>${num(quota.existing)}</strong><span>·</span>还需补充 <strong>${num(quota.remaining)}</strong></td></tr></tfoot></table>`;
}
function expansionProgress(quota){
  const count=quota.final_passed, delivered=quota.delivered;
  const progress=count?Math.min(delivered/count,1):0;
  const note=count?'交付进度按最终评测通过数计算':'暂无已通过最终评测的音色';
  return `<div class="quota-progress-heading"><strong>最终评测通过 ${num(count)} 个</strong><span>已交付 ${num(delivered)} 个</span></div><div class="quota-progress-track"><span data-width="${progress*100}"></span></div><div class="quota-progress-footer"><span>${note}</span><strong>${count?pct(progress,1):'—'}</strong></div>`;
}
function applyWidths(root=document){root.querySelectorAll('[data-width]').forEach(el=>{el.style.width=`${Math.max(0,Math.min(100,Number(el.dataset.width)||0))}%`;});}
function summaryMetrics(quota,hasTargets,activeBatches){
  if(!hasTargets)return [
    ['已运行批次',num(activeBatches),'批','包含筛选阶段记录'],
    ['REF 通过',num(quota.unallocated_candidates),'组','按参考音频时长验收'],
    ['已交付',num(quota.delivered),'个','按交付清单统计']
  ];
  return [
    ['配置目标',num(quota.target),'个',`还需补充 ${num(quota.remaining)} 个`],
    ['已有音色',num(quota.existing),'个','按本地配额表统计'],
    ['配额覆盖',pct(quota.progress,2),'',`${num(quota.covered)} / ${num(quota.target)}`]
  ];
}
function renderOverview(){
  const languages=state.data.languages,quota=state.data.quota_summary;
  $('#overview-scope').textContent=`${languages.length} 个语种`;
  $('#overview-language-count').textContent=languages.length;
  const configured=languages.filter(language=>language.quota.groups.length);
  const active=languages.flatMap(language=>language.datasets).filter(d=>d.stages.length).length;
  const metrics=summaryMetrics(quota,configured.length,active).map(([label,value,unit,note])=>
    `<div class="hero-metric"><div class="hero-metric-label">${label}</div><div class="hero-metric-value">${value}<small>${unit}</small></div><div class="hero-metric-foot">${note}</div></div>`
  ).join('');
  $('#overview-hero').innerHTML=`<div class="hero-primary"><div class="hero-caption"><span class="status-dot"></span>最终评测通过</div><div class="hero-value">${num(quota.final_passed)}<small>个</small></div><div class="hero-foot">按各语种 S11 整音色评测结果汇总</div></div><div class="hero-metrics">${metrics}</div>`;
  $('#overview-expansion-progress').innerHTML=expansionProgress(quota);
  $('#overview-languages').innerHTML=languages.map(language=>`<tr data-language-row="${esc(language.code)}"><td><a class="language-cell" href="#languages/${esc(language.code)}">${languageSymbol(language)}<span><span class="language-name">${esc(language.name)}</span><span class="language-english">${englishNames[language.code]||''}</span></span></a></td><td><span class="cell-number">${num(language.quota.groups.length?language.quota.target:null)}</span></td><td><span class="cell-number">${num(language.quota.groups.length?language.quota.existing:null)}</span></td><td><span class="cell-number green">${num(language.quota.groups.length?language.quota.remaining:null)}</span></td><td><div class="quota-coverage"><span>${pct(language.quota.progress,1)}</span><div><i data-width="${language.quota.progress*100}"></i></div></div></td><td><span class="cell-number ${language.final_passed?'':'faded'}">${num(language.final_passed)}<small>个</small></span></td><td><a class="row-arrow" href="#languages/${esc(language.code)}" aria-label="查看${esc(language.name)}">${icon('arrow-right')}</a></td></tr>`).join('');
  $$('.language-table tr').forEach(row=>{
    for(let i=1;i<=4;i++)row.children[i].hidden=!configured.length;
  });
  $('#overview-quota-details').hidden=!configured.length;
  $('#overview-quota-breakdown').innerHTML=configured.map(language=>`<div class="quota-breakdown-group"><div class="quota-breakdown-heading"><h3>${esc(language.name)}</h3><span>还需 ${num(language.quota.remaining)} 个</span></div><div class="table-scroll">${quotaTable(language.quota)}</div></div>`).join('');
  const batches=languages.flatMap(language=>language.datasets
    .filter(dataset=>dataset.selected_clips>0||dataset.status_code==='screening_complete'||dataset.yodas_ja_summary||dataset.s10_summary)
    .map(dataset=>({...dataset,language})));
  batches.sort((a,b)=>(Date.parse(b.completed_at)||0)-(Date.parse(a.completed_at)||0));
  $('#recent-batches').innerHTML=batches.length?batches.map(dataset=>{
    const selection=dataset.selection_summary;
    const y=dataset.yodas_ja_summary;
    const verified=dataset.s10_summary;
    const stats=dataset.final_passed!=null
      ?[[num(dataset.final_passed),'个','最终评测通过'],[num(dataset.retained),'组','REF 通过'],[pct(dataset.selected_wer,2),'',`汇总 ${errorMetric(dataset.language.code)}`]]
      :verified&&dataset.aligned_references
      ?[[num(verified.verified_groups),'组','声纹通过'],[num(dataset.retained),'组','REF 通过'],[num(dataset.duration_rejected),'组','时长未达标']]
      :verified
      ?[[num(verified.passed),'段','S10 保留'],[num(verified.verified_groups),'组','声纹通过'],[num(verified.feasible),'组','预计可拼 58–65 秒']]
      :y
      ?[[num(y.hours),'小时','本批输入'],[num(y.late_batches),'批','S08 已提交'],y.complete?[num(y.clips),'段',`${y.last} 保留`]:[num(y.late_passed),'段','S08 暂留']]
      :selection?.trial
      ?[[num(selection.clips),'段','S09 保留'],[num(selection.trial.clips),'段','试跑入选'],[num(selection.trial.groups),'组','预计满 58 秒']]
      :selection
      ?[[num(selection.clips),'段','S09 保留'],[num(selection.hours),'小时','候选时长'],[num(selection.groups),'组','局部说话人']]
      :dataset.selected_clips>0
      ?[[num(dataset.retained),'组','REF 通过'],[num(dataset.selected_clips),'句','完成评测'],[pct(dataset.selected_wer,2),'',`汇总 ${errorMetric(dataset.language.code)}`]]
      :[[num(dataset.reference_total),'组','参考音频'],[num(dataset.retained),'组','时长达标候选'],[num(dataset.reference_max_duration_s),'秒','最长参考音频']];
    return `<a class="batch-card" href="#languages/${esc(dataset.language.code)}?dataset=${encodeURIComponent(dataset.id)}"><div class="batch-card-top"><div><div class="batch-title">${esc(datasetLabel(dataset))}</div><div class="batch-subtitle">${esc(dataset.language.name)} · ${num(dataset.source_recordings)} 条源录音</div></div>${statusBadge(dataset)}</div><div class="batch-metrics">${stats.map(([value,unit,label])=>`<div><strong>${value}${unit?`<small>${unit}</small>`:''}</strong><span>${label}</span></div>`).join('')}</div></a>`;
  }).join(''):'<div class="panel dataset-empty">暂无已完成的批次</div>';
  applyWidths();
}

const ruleDescriptions={
  s1:['完整解码并检查静音、采样率与源位深。原始采样率至少 24kHz，整数无损编码至少 16bit，峰值不低于 −60dBFS。','多声道保留源文件，在后续分析中转换为单声道；MP3、Opus不按整数源位深筛选。'],
  s2:['按人声区间提取候选，裁去多余首尾留白，保留内部停顿。有效人声至少 5 秒，占候选时长至少 70%，内部非语音间隔不超过 1 秒。','比较相邻有效人声窗口的电平，最大变化不超过 6dB。长录音按超过 1 秒的人声间隔分组，保留源时间轴。'],
  s3:['逐窗口检查音乐、耳语、喊叫、哭泣、歌唱及明显笑声。单个窗口分数须低于 0.50，不能出现相邻两窗均达到 0.30 的情况。','分析窗口为 0.96 秒，步长 0.48 秒。'],
  s4:['人声质量 SIG ≥3.5、背景质量 BAK ≥4.0、整体质量 OVRL ≥3.5，三项均值同时达标。','使用 9.01 秒窗口、1 秒步长；先校准每窗分数，再计算均值。'],
  s5:['候选中恰好一个人说话，且重叠语音时长为零。多人或重叠语音进入筛除或重切复核。','重切后的单人片段需要重新验证，不能直接继承原候选的通过状态。'],
  s6:['有可靠原文时独立转写，逐条 WER / CER ≤5%，转写须非空。英语、西语、葡语和印尼语按词比较，日语、韩语、越语和泰语按字符比较。','缺少可靠原文时，Whisper 和 Qwen3-ASR 各自转写。两份转写都须非空，编辑距离除以较长转写的长度须 ≤5%。各批次的执行情况见筛选进度。'],
  s7:['结合 VAD 和词级对齐，分别检查句首和句尾的真实非语音余量。','人工放行仅作用于获得授权的具体批次。'],
  s8:['以 S06 转写和扣除停顿的有效人声时长计算语速。西班牙语同时检查每分钟词数和每秒估计音节数。各批 S08 详情列出实际门槛，含上下限。'],
  s9:['在同语种、同说话人内比较文本，去除完全重复。两条文本均至少 10 词／字符时，再去除相似度 ≥0.90 的近似重复。','不足 10 词／字符的文本只做完全去重，保留质量更好的代表片段。'],
  s10:['同一音色组至少包含两条候选；每个声纹窗口至少 3 秒，窗口内及跨片段的每一对余弦相似度均须达到校准阈值。','阈值读取自当前配置或校准报告。证据不足的单条候选进入复核。'],
  reference:['同一已核验音色组使用完整片段，片段之间间隔 75 毫秒。','各批次按实际采样数验收。默认时长为 58–65 秒，按批次配置调整。输出 24 kHz 单声道 16 位 PCM WAV。'],
  s11:['每音色生成 50 句测试音频，独立 ASR 评分。整音色汇总错误率等于全部测试句的总编辑数除以总参考词数或字符数。各批次显示本语种的最终门槛。','单句错误率用于分组试听。'],
  s12:['按音色 ID 读取完成克隆评测的最终参考 WAV。使用配置的模型标注听感性别、年龄和声学特征。','性别优先采用可靠资料或人工确认结果。各批 S12 详情列出标注字段，最终清单按该批交付规范展示。']
};
function renderRules(){
  if(state.data.pipeline_rules.some(rule=>rule.id==='s12')){
    $('#view-pipeline .page-subtitle').textContent='从源音频筛选、克隆评测到听感标注与交付';
    $('.pipeline-phases div:last-child strong').textContent='评测与听感标注';
    $('.pipeline-phases div:last-child small').textContent='S11 · S12';
  }
  $('#rules-list').innerHTML=state.data.pipeline_rules.map(rule=>`<details class="rule" id="rule-${esc(rule.id)}" ${state.allRules?'open':''}><summary><span class="rule-number">${esc(rule.number)}</span><div><div class="rule-title">${esc(rule.id==='s8'?'语速筛选':rule.title)}</div><div class="rule-model">${esc(rule.model)}</div></div><span class="rule-preview">${esc(rule.chips.slice(0,2).join(' · '))}</span><span class="rule-chevron">${icon('chevron')}</span></summary><div class="rule-body"><div class="rule-chips">${rule.chips.map(chip=>`<span class="rule-chip">${esc(chip)}</span>`).join('')}</div><div class="rule-description">${(ruleDescriptions[rule.id]||[]).map(text=>`<p>${esc(text)}</p>`).join('')}${rule.review_condition?`<p><strong>待复核条件</strong>　${esc(rule.review_condition)}</p>`:''}</div></div></details>`).join('');
  const chips=$('#rule-s11 .rule-chips');
  if(chips){
    const shown=new Set();
    for(const language of state.data.languages){
      for(const dataset of language.datasets){
        const policy=dataset.asr_policy;
        if(!policy)continue;
        const scope=policy.scope==='batch'?`${language.name} · ${datasetLabel(dataset)}`:language.name;
        const label=`${scope} ${policy.metric.toUpperCase()} ≤ ${limitPercent(policy.max_error_rate)}`;
        if(shown.has(label))continue;
        shown.add(label);
        const chip=document.createElement('span');chip.className='rule-chip';chip.textContent=label;
        chips.append(chip);
      }
    }
  }
}
function renderLanguages(){
  const languages=state.data.languages;
  $('#language-target-total').textContent=`最终评测通过 ${num(state.data.quota_summary.final_passed)} 个`;
  $('#language-cards').innerHTML=languages.map(language=>`<a class="language-card lang-${esc(language.code)}" href="#languages/${esc(language.code)}"><div class="language-card-top">${languageSymbol(language)}${statusBadge(language)}</div><div class="language-card-title">${esc(language.name)}<small>${englishNames[language.code]||''}</small></div><div class="language-card-source">${esc(sourceNames(language))}</div><div class="language-card-metrics"><div><div class="language-card-number">${num(language.final_passed)}<small>个</small></div><span>最终评测通过</span></div><div class="language-card-target"><strong>${pct(language.quota.progress,1)}</strong><span>配额覆盖</span></div></div><div class="card-quota-track"><span data-width="${language.quota.progress*100}"></span></div></a>`).join('');
  applyWidths($('#language-cards'));
}

function currentLanguage(){return state.data?.languages.find(language=>language.code===state.language);}
function selectedDatasets(){const language=currentLanguage();return language?language.datasets.filter(dataset=>dataset.id===state.batch):[];}
function allVoices(){
  return selectedDatasets().flatMap(dataset=>{
    const annotations=new Map((dataset.s12_catalog?.rows||[]).map(row=>[row.voice_id,row]));
    return dataset.voices.map(voice=>({...voice,annotation:annotations.get(voice.id),qwen:dataset.s12_comparison?.[voice.id],batch_id:dataset.id,
      asr_decision:voice.asr_decision??(dataset.id===commonVoiceJaId&&voice.retained?'pending':null),
      batch_name:datasetLabel(dataset),min_reference_seconds:dataset.min_reference_seconds,
      max_reference_seconds:dataset.max_reference_seconds,new_reference_max_seconds:dataset.new_reference_max_seconds}));
  });
}
function defaultVoiceFilter(dataset){
  if(isAlignedJaBatch(dataset)&&!dataset.final_asr_gate?.evaluated)return 'pending';
  if(dataset?.final_asr_gate||dataset?.id===commonVoiceJaId)return 'passed';
  return dataset?.private_review&&dataset.retained===0&&dataset.duration_rejected>0?'removed':'retained';
}
function voiceDurationLabel(voice){
  if(voice.retained&&voice.new_reference_max_seconds!=null&&voice.duration>voice.new_reference_max_seconds)return '已有参考 · 保留';
  if(voice.retained)return '时长达标';
  if(voice.max_reference_seconds!=null&&voice.duration>voice.max_reference_seconds)return `超过 ${voice.max_reference_seconds} 秒 · 暂缓`;
  return voice.min_reference_seconds!=null?`不足 ${voice.min_reference_seconds} 秒`:'时长不足';
}
function showVoiceFilters(dataset, voices){
  const gate=dataset.final_asr_gate;
  const commonVoiceCer=isJaCerBatch(dataset);
  const labels=commonVoiceCer?cerLabel:asrLabel;
  const retained=voices.filter(voice=>voice.retained).length;
  $('#language-voice-count').textContent=num(dataset.final_listening_count??gate?.passed??(commonVoiceCer?0:dataset.private_review?voices.length:retained));
  $('#retained-count').textContent=num(retained);
  $('#removed-count').textContent=num(voices.length-retained);
  $('#voice-filters [data-filter="retained"]').hidden=Boolean(gate)||commonVoiceCer;
  $('#voice-filters [data-filter="removed"]').hidden=commonVoiceCer;
  $('#voice-filters [data-filter="all"]').hidden=commonVoiceCer;
  for(const key of Object.keys(labels)){
    const button=$(`#voice-filters [data-filter="${key}"]`);
    const count=gate?.[key]??(key==='pending'?retained:0);
    button.hidden=hasFinalListening(dataset)?key!=='passed':commonVoiceCer?key==='pending'&&count===0:!gate;
    button.firstChild.textContent=labels[key];
    button.querySelector('span').textContent=gate||commonVoiceCer?num(count):'';
  }
  const rule=$('#voice-gate-rule');
  rule.hidden=!commonVoiceCer;
  rule.textContent=gate?`每音色 50 句汇总 CER ≤ ${limitPercent(gate.max_error_rate)}`
    :'整音色 50 句汇总 CER 门槛待定';
  const current=$(`#voice-filters [data-filter="${state.voiceFilter}"]`);
  if(current.hidden)state.voiceFilter=defaultVoiceFilter(dataset);
}
function stopAudio(){$$('#voice-rows audio,#language-delivery audio').forEach(audio=>audio.pause());}
function setLanguageTab(tab,updateLink=false){
  const dataset=selectedDatasets()[0];
  if(tab==='delivery'&&!dataset?.delivery)tab='progress';
  if(tab==='voices'&&dataset?.listening_available===false&&!hasFinalListening(dataset))tab='progress';
  if(tab!==state.tab)stopAudio();
  state.tab=tab;
  if(updateLink&&state.batch!=='overview'){
    const hash=`#languages/${state.language}?dataset=${encodeURIComponent(state.batch)}&tab=${tab}`;
    history.replaceState(null,'',hash);
    state.view=hash;
  }
  $$('[data-language-tab]').forEach(button=>{const active=button.dataset.languageTab===tab;button.setAttribute('aria-selected',String(active));button.tabIndex=active?0:-1;});
  $('#language-voices').hidden=tab!=='voices';$('#language-progress').hidden=tab!=='progress';
  $('#language-delivery').hidden=tab!=='delivery';
  if(tab==='delivery')renderDelivery(dataset);
  else $('#language-delivery').replaceChildren();
}

function renderDelivery(dataset){
  const delivery=dataset.delivery,panel=$('#language-delivery');
  if(!delivery){panel.replaceChildren();return;}
  const base=`./api/delivery/${encodeURIComponent(dataset.id)}/`;
  const asset=path=>base+path.split('/').map(encodeURIComponent).join('/');
  const file=(path,label,download)=>delivery.live?`<a class="text-link" href="${esc(asset(path))}" download="${esc(download)}">${esc(label)}</a>`:'';
  const combined=delivery.transcript_file;
  const columns=['名称 / 音色 ID','性别与音色特质',...(combined?['语种']:[]),'优先级',...(combined?['demowave']:[]),'参考音频与转写'];
  const rows=delivery.voices.map(voice=>{
    const id=voice.voice_id,wav=voice.wave,txt=`audio/${id}.txt`,typeNames={female:'女声',male:'男声',child:'童声'};
    let modelDetails='';
    if(voice.probabilities){
      const probabilities=Object.entries(typeNames).map(([type,label])=>`${label} ${pct(voice.probabilities[type],1)}`).join(' · ');
      modelDetails=`<details><summary>模型标注</summary><small>听感年龄 ${Number(voice.age).toFixed(1)} 岁 · ${esc(voice.age_label)}</small><small>${esc(typeNames[voice.model_type])} · ${esc(probabilities)}</small></details>`;
    }
    const audio=delivery.live?`<audio controls preload="none" aria-label="试听 ${esc(voice['名称'])}" src="${esc(asset(wav))}"></audio>`:'';
    const annotation=[voice['性别'],voice['音色特质']].filter(Boolean).map(esc).join(' · ');
    const transcript=combined?`<details class="delivery-transcript"><summary>查看转写</summary><p lang="${esc(state.language)}">${esc(voice.transcript)}</p></details>`:file(txt,'逐段转写 TXT',id+'.txt');
    return `<tr><td><strong>${esc(voice['名称'])}</strong><small>${esc(id)}</small>${voice['昵称']?`<small>昵称　${esc(voice['昵称'])}</small>`:''}</td><td>${annotation}${modelDetails}</td>${combined?`<td>${esc(voice['语种'])}</td>`:''}<td>${esc(voice['优先级'])}</td>${combined?`<td>${esc(voice.demowave)}</td>`:''}<td>${audio}<div class="delivery-links">${file(wav,'WAV',id+'.wav')}${transcript}</div></td></tr>`;
  }).join('');
  const documentLink=combined?file(combined,delivery.total>delivery.voices.length?'下载数据集转写':'下载整批转写',combined):file('message.txt','交付说明','message.txt');
  const header=columns.map(label=>`<th scope="col">${esc(label)}</th>`).join('');
  panel.innerHTML=`<div class="section-heading compact"><div><h2>交付音色</h2><p class="muted">${esc(delivery.directory)} · 本批 ${num(delivery.voices.length)} 个，数据集共 ${num(delivery.total)} 个</p></div><div class="delivery-links">${file('音色清单.csv','数据集清单 CSV','音色清单.csv')}${documentLink}</div></div><div class="panel table-scroll"><table class="delivery-table"><thead><tr>${header}</tr></thead><tbody>${rows||`<tr><td class="empty-row" colspan="${columns.length}">本批无最终音色</td></tr>`}</tbody></table></div>`;
}
function renderDatasetButtons(){
  const language=currentLanguage();
  $('#dataset-tabs').innerHTML=[{id:'overview',name:'总览',subset:null},...language.datasets].map(dataset=>{
    const subset=datasetSubsetLabel(dataset);
    return `<button id="dataset-tab-${esc(dataset.id)}" type="button" role="tab" data-dataset="${esc(dataset.id)}" aria-selected="${state.batch===dataset.id}" aria-controls="${dataset.id==='overview'?'language-summary':'dataset-workspace'}" tabindex="${state.batch===dataset.id?0:-1}"><span>${esc(dataset.name)}</span>${subset?`<small>${esc(subset)}</small>`:''}</button>`;
  }).join('');
}
function recordedStages(dataset){
  return (dataset.stage_progress||dataset.stages).filter(stage=>{
    if(stage.actual_executed===false||['pending','skipped','no_input'].includes(stage.status))return false;
    return (stage.mode==='annotation'&&stage.annotation_finalized===false)||stage.processed>0||stage.sources_processed>0||stage.passed>0||stage.rejected>0||
      stage.review>0||stage.evaluated>0||stage.annotated>0||stage.scored_clips>0||stage.generated_clips>0;
  });
}
function progressTableStages(dataset){
  const recorded=recordedStages(dataset);
  if(state.language!=='ja'||dataset.whole_sentence)return recorded;
  const byId=new Map(recorded.map(stage=>[stage.id,stage]));
  return [byId.get('s0'),...state.data.pipeline_rules.map(({id,number,title})=>
    byId.get(id)||{id,number,title,placeholder:true,status_label:dataset.rerun_stages?.includes(id)?'待重做':'未执行'}
  )].filter(Boolean);
}
function applyJapaneseReruns(data){
  const language=data.languages.find(item=>item.code==='ja');
  if(!language)return;
  // Reconnect each batch when its new reference and MiniMax results are published.
  const rerunFrom={
    'genshin-ja':'reference',
    'duplexchat-ja':'reference',
    [commonVoiceJaId]:'s11',
  };
  for(const dataset of language.datasets){
    if(isJaCerBatch(dataset) && dataset.aligned_references && dataset.final_asr_gate && (isAlignedJaBatch(dataset)||dataset.final_asr_gate.finalized)){
      dataset.rerun_stages=isAlignedJaBatch(dataset)||dataset.stages.some(stage=>stage.id==='s12'&&stage.annotated>0)?[]:['s12'];
      if(dataset.s12_backend==='qwen3_omni'){
        const rows=dataset.voices.map(v=>v.qwen_annotation).filter(Boolean)
          .sort((a,b)=>a['审听序号'].localeCompare(b['审听序号'],'en',{numeric:true}));
        dataset.s12_catalog=rows.length?{rows}:null;
      }
      continue;
    }
    const first=rerunFrom[dataset.id];
    if(!first)continue;
    const hidden=new Set((first==='reference'?['reference']:[]).concat('s11','s12'));
    for(const key of ['stages','stage_progress']){
      if(dataset[key])dataset[key]=dataset[key].filter(stage=>!hidden.has(stage.id));
    }
    dataset.execution_order=(dataset.execution_order||[]).filter(id=>!hidden.has(id));
    dataset.rule_notes=(dataset.rule_notes||[]).filter(note=>!note.stages.some(id=>hidden.has(id)));
    Object.assign(dataset,{
      status:first==='reference'?'已完成至 S10':'参考音频已对齐响度',
      status_code:'screening_in_progress',
      reference_summary_only:first==='s11',
      rerun_stages:first==='reference'?['reference','s11']:['s11','s12'],
      stage_listening_available:hasStageListening(dataset),
      voices:[],listening_available:false,sentence_results_available:false,delivery:null,
      selected_clips:null,selected_errors:null,selected_words:null,selected_wer:null,
      final_asr_gate:null,manual_admission:null,s12_catalog:null,s12_comparison:null,
    });
    if(first==='reference'){
      Object.assign(dataset,{retained:null,reference_total:null,duration_rejected:null,
        reference_min_duration_s:null,reference_max_duration_s:null});
    }
  }
  for(const key of ['reference_total','duration_rejected','selected_clips','selected_errors','selected_words']){
    language[key]=knownSum(language.datasets,key);
  }
  language.selected_wer=language.selected_words?language.selected_errors/language.selected_words:null;
}
function renderLanguage(){
  const language=currentLanguage();if(!language)return;
  const quota=language.quota;
  $('#language-title').innerHTML=`${esc(language.name)}<span class="title-code">${esc(language.code.toUpperCase())}</span>`;
  const focus=language.datasets.find(dataset=>dataset.id===language.default_dataset);
  const focusStatus=language.datasets.some(d=>d.final_passed!=null)?language.status:focus?`${datasetLabel(focus)} · ${focus.status}`:'';
  $('#language-subtitle').textContent=focusStatus||`${sourceNames(language)} · ${language.datasets.length} 个数据批次`;
  $('#language-status').textContent=focusStatus||language.status;
  const metric=errorMetric(language.code);
  $('#metric-heading').textContent=`汇总 ${metric}`;
  $('#language-stats').innerHTML=[
    ['最终评测通过',num(language.final_passed),'个',`按整音色 ${metric} 判定`],
    ...summaryMetrics(quota,quota.groups.length,language.datasets.filter(d=>d.stages.length).length)
  ].map(([label,value,unit,note])=>`<article class="stat"><div class="stat-label">${label}</div><div class="stat-value">${value}${unit?`<small>${unit}</small>`:''}</div><div class="stat-note">${note}</div></article>`).join('');
  $('#language-quota-panel').hidden=!quota.groups.length;
  $('#language-quota-table').innerHTML=quotaTable(quota);
  $('#language-expansion-progress').innerHTML=expansionProgress(quota);
  $('#language-dataset-cards').innerHTML=language.datasets.map(dataset=>{
    const applicable=recordedStages(dataset);
    const checked=applicable.filter(stage=>stage.status==='completed'||stage.status==='awaiting_review'||(stage.status==null&&stage.total!=null)).length;
    const partial=applicable.filter(stage=>stage.status==='historical_partial');
    const formal=dataset.full_run_progress;
    const progress=formal||dataset.yodas_ja_summary||dataset.castbox_progress?applicable.reduce((sum,stage)=>sum+(stage.progress_rate??0),0):checked+partial.reduce((sum,stage)=>sum+(stage.progress_rate??0),0);
    const steps=dataset.whole_sentence?4:dataset.id==='openslr-es'?null:dataset.castbox_progress?14:dataset.s10_summary?(dataset.aligned_references?(dataset.retained?14:12):11):null;
    const caption=steps?`${checked} / ${steps} 个环节已完成`:dataset.yodas_ja_summary?`${checked} / ${dataset.yodas_ja_summary.steps} 个环节已完成`:partial.length?`${checked} 个环节已完成 · ${partial.length} 个环节有历史进度`:`${checked} / ${applicable.length} 个环节已检查`;
    const pilot=dataset.screening_pilot;
    const y=dataset.yodas_ja_summary;
    const count=dataset.final_passed!=null?`最终评测通过 ${num(dataset.final_passed)} 个`
      :dataset.increment_count!=null?(dataset.joint_count!=null?`S10 合并 ${num(dataset.joint_count)} 段`:`S04 新增 ${num(dataset.increment_count)} 段`):dataset.castbox_progress?`已检查 ${num(dataset.castbox_progress.processed)} 段`:dataset.s10_summary&&dataset.aligned_references
      ?`REF 通过 ${num(dataset.retained)} 组`
      :dataset.s10_summary?`S10 通过 ${num(dataset.s10_summary.verified_groups)} 组`:y?(y.complete?`${y.last} 保留 ${num(y.clips)} 段`:`${num(y.shards)} 个分片`):dataset.selection_summary?.trial?`S10 试跑 ${num(dataset.selection_summary.trial.groups)} 组候选`:dataset.selection_summary?`S09 保留 ${num(dataset.selection_summary.clips)} 段`:formal?`${num(formal.total_batches)} 个输入分片`:pilot?`${num(pilot.sample_count)} 段试跑`:dataset.retained!=null?`${num(dataset.retained)} 组候选`:'';
    const progressLine=applicable.length&&(!dataset.metadata_prescreen||formal)?`<div class="dataset-card-progress"><span data-width="${progress/(steps||(y?y.steps:applicable.length))*100}"></span></div><div class="dataset-card-progress-caption">${caption}</div>`:'';
    return `<button type="button" class="dataset-overview-card" data-open-dataset="${esc(dataset.id)}"><div class="dataset-card-line"><strong>${esc(datasetLabel(dataset))}</strong>${icon('arrow-right')}</div><div class="dataset-card-meta">${dataset.source_recordings!=null?`${num(dataset.source_recordings)} 条源录音`:dataset.increment_count!=null?'复用西语 0000–0420 分片':dataset.whole_sentence?'复用首批 11 段录音':'源录音待接入'}</div><div class="dataset-card-line bottom">${statusBadge(dataset)}<span>${count}</span></div>${progressLine}</button>`;
  }).join('');
  renderDatasetButtons();
  $('#search').value=state.query;$('#sort').value=state.sort;
  renderBatchContent();applyWidths($('#view-language'));
}
function renderBatchContent(){
  const overview=state.batch==='overview';
  $('#language-summary').hidden=!overview;$('#dataset-workspace').hidden=overview;
  $('#language-summary').setAttribute('aria-labelledby','dataset-tab-overview');
  if(overview){stopAudio();$('#voice-rows').innerHTML='';$('#dataset-progress').innerHTML='';return;}
  const dataset=selectedDatasets()[0];if(!dataset)return;
  const hasVoiceList=dataset.listening_available!==false||hasFinalListening(dataset);
  $('#language-voices').classList.toggle('final-listening',hasFinalListening(dataset));
  $('#tab-voices').firstChild.textContent=hasFinalListening(dataset)?'最终音色试听':'音色试听';
  $('#tab-voices').hidden=!hasVoiceList;
  $('#tab-delivery').hidden=!dataset.delivery;
  $('#delivery-count').textContent=dataset.delivery?num(dataset.delivery.voices.length):'';
  const prescreen=dataset.metadata_prescreen,pilot=dataset.screening_pilot,formal=dataset.full_run_progress;
  const selection=dataset.selection_summary;
  const y=dataset.yodas_ja_summary;
  const currentEvaluation=dataset.stages.find(s=>s.id==='s11');
  const inc=dataset.castbox_progress;
  $('.progress-explanation').textContent=dataset.increment_count!=null
    ?`S04 复核原先未通过的片段。新增 ${num(dataset.increment_count)} 段进入 S05–S09。S10 再合入旧批次的 ${num(dataset.carryover_count)} 段，按原录音分组核验声纹。${dataset.held_groups?`另有 ${num(dataset.held_groups)} 组疑似与旧音色重复，已单列复核。`:''}`
    :dataset.id==='openslr-es'&&dataset.aligned_references
    ?'S10 按录音片段计数，REF 按通过声纹核验的说话人组计数。点击环节可查看指标并试听。'
    :inc
    ?`输入分片分为 ${num(inc.batches)} 批。仅统计各环节已完成的批次。更新于北京时间 ${inc.checked_at.slice(5,16).replace('T',' ')}。`
    :dataset.s10_summary&&dataset.aligned_references
    ?(currentEvaluation?`MiniMax 已生成 ${num(currentEvaluation.generated_clips)} / ${num(currentEvaluation.requested_clips)} 句，独立 ASR 已评分 ${num(currentEvaluation.scored_clips)} 句。每组评满 50 句后判定。`:'暂无合成评测进度。')
    :dataset.s10_summary
    ?`S10 已完成。表内按片段计数，声纹组数和可拼接组数见上方。更新于北京时间 ${dataset.s10_summary.checked_at.slice(5,16).replace('T',' ')}。`
    :y?`${num(y.shards)} 个分片分为 ${num(y.batches)} 批。仅统计各环节已提交的批次，S09 统一去重。更新时间为北京时间 ${y.checked_at.slice(5,16).replace('T',' ')}。`:selection?.trial?'S10 为试跑。表中按片段计数，点击声纹分组可查看复核原因。':selection?'本批执行至 S09。点击环节查看实际判定规则和筛选结果。':formal?'全量执行至 S09。各阶段只计入已提交的处理结果。'
    :pilot?`S01–S04 显示 ${num(pilot.sample_count)} 段试跑结果。`
    :dataset.historical_coverage?'点击有历史进度的步骤可查看本范围的处理记录。'
    :hasStageListening(dataset)?'点击筛选环节可试听样例，查看本轮指标和每段实测值。':'点击筛选环节可查看本轮指标、筛除和待复核原因。';
  $('#dataset-workspace').setAttribute('aria-labelledby',`dataset-tab-${dataset.id}`);
  $('#dataset-title').textContent=datasetLabel(dataset);
  $('#dataset-subtitle').textContent=dataset.source_recordings!=null?`${num(dataset.source_recordings)} 条源录音${dataset.source_segments!=null?` · ${num(dataset.source_segments)} 个标注片段`:''}${dataset.source_speakers!=null?` · ${num(dataset.source_speakers)} 位说话人`:''}`:dataset.status;
  if(dataset.source_speaker_labels!=null)$('#dataset-subtitle').textContent+=` · ${num(dataset.source_speaker_labels)} 个说话人标签`;
  if(dataset.source_hours!=null)$('#dataset-subtitle').textContent+=` · ${prescreen?'清洗后':'元数据时长'} ${num(Math.round(dataset.source_hours*100)/100)} 小时`;
  if(dataset.original_audio){
    const link=document.createElement('a');
    link.className='text-link';link.href=dataset.original_audio.issues_url;link.textContent='下载原音缺项';
    $('#dataset-subtitle').append(dataset.original_audio.ready?' · 正式原音已接入 · ':' · 正式原音待完整接入 · ',link);
  }
  $('#dataset-status').innerHTML=statusBadge(dataset);
  $('#batch-notes').innerHTML=batchRuleSummary(dataset);
  const manifest=dataset.stages.find(stage=>stage.mode==='manifest');
  const measurements=manifest||dataset.status_code==='screening_in_progress'
    ?recordedStages(dataset).reverse().filter(stage=>stage.passed!=null&&stage.rate!=null):[];
  const measured=measurements.find(stage=>stage.status==='running')||measurements[0];
  const unit=measured?.id==='s0'||measured?.id==='s1'?'录音':'片段';
  const active=measured&&['running','paused','interrupted','failed'].includes(measured.status);
  const vad=dataset.id===currentLanguage().default_dataset&&measurements.find(stage=>stage.id==='s2'&&stage.sources_processed!=null&&stage.source_total!=null);
  const history=dataset.historical_coverage;
  const minRef=num(dataset.min_reference_seconds), maxRef=dataset.max_reference_seconds;
  const durationRule=maxRef==null?`≥${minRef}`:`${minRef}–${num(maxRef)}`;
  const verified=dataset.s10_summary;
  const metrics=inc
    ?[['增量输入',`${num(inc.input_segments)} 段`],['S01 已检查',`${num(inc.processed)} 段`],['S08 已完成',`${num(inc.late_batches)} / ${num(inc.batches)} 批`]]
    :dataset.id==='openslr-es'&&dataset.final_asr_gate?.finalized
    ?[['REF 通过',`${num(dataset.retained)} 组`],['WER 达标',`${num(dataset.final_asr_gate.passed)} 组`],['汇总 WER',pct(dataset.selected_wer,3)]]
    :verified&&dataset.aligned_references
    ?[['声纹通过',`${num(verified.verified_groups)} 组`],['REF 通过',`${num(dataset.retained)} 组`],['时长未达标',`${num(dataset.duration_rejected)} 组`]]
    :verified
    ?[['S10 保留',`${num(verified.passed)} 段`],['声纹通过',`${num(verified.verified_groups)} 组`],['预计可拼 58–65 秒',`${num(verified.feasible)} 组`]]
    :y
    ?(y.complete?[[`${y.last} 保留`,`${num(y.clips)} 段`],['候选时长',`${num(y.kept_hours)} 小时`],[y.reading?'入选说话人':y.video_scope?'视频内说话人标签':'全局说话人标签',`${num(y.groups)} 组`]]
      :[['本批输入',`${num(y.hours)} 小时`],['S01 已检查',`${num(y.processed)} 段`],['S08 已提交',`${num(y.late_batches)} / ${num(y.batches)} 批`]])
    :selection?.trial
    ?[['S09 去重后保留',`${num(selection.clips)} 段`],['S10 试跑入选',`${num(selection.trial.clips)} 段`],['预计满 58 秒',`${num(selection.trial.groups)} 组`]]
    :selection
    ?[['S09 去重后保留',`${num(selection.clips)} 段`],['候选音频时长',`${num(selection.hours)} 小时`],['局部说话人组',`${num(selection.groups)} 组`]]
    :prescreen
    ?[[`参考时长预估 ≥${num(prescreen.target_seconds)} 秒`,`${num(prescreen.labels)} 个标签`],
      [`仅计 ≥${num(prescreen.min_cut_seconds)} 秒切片`,`${num(prescreen.labels_with_min_cut)} 个标签`],
      ...(pilot?[[`S04 试跑保留`,`${num(pilot.passed)} 段 · ${num(pilot.passed_seconds)} 秒`]]:[])]
    :history
    ?[['音频与元数据已配对',`${num(history.shard_pairs)} 个分片`],['历史 S00 已核验',`${num(history.legacy_s00_recordings)} 条录音`],['历史 S01 已判定',`${num(history.legacy_s01_processed)} 条录音`]]
    :dataset.reference_max_duration_s!=null
    ?[[`时长达标（${durationRule} 秒）`,`${num(dataset.retained)} 组`],
      [maxRef==null?'时长不足':'时长未达标',`${num(dataset.duration_rejected)} 组`],['达标参考音频时长',referenceRange(dataset)]]
    :vad
    ?[['S02 已处理源录音',`${num(vad.sources_processed)} 条`],
      ['S02 待处理源录音',`${num(vad.source_total-vad.sources_processed)} 条`],
      ['S02 保留片段',`${num(vad.passed)} 段`]]
    :measured&&dataset.retained==null
    ?[[`${measured.number} ${active?'已判定':'输入'}${unit}`,`${num(measured.total)} 条`],
      [`${measured.number} ${measured.id==='s0'?'核验保留':'保留'+unit}`,`${num(measured.passed)} 条`],
      [`${measured.number} ${measured.rate_label}`,screeningRate(measured.rate)]]
    :[['时长达标',`${num(dataset.retained)} 组`],['已评测',`${num(dataset.selected_clips)} 句`],[`汇总 ${errorMetric(state.language)}`,pct(dataset.selected_wer,4)]];
  const gateMetrics=dataset.final_asr_gate;
  const shown=gateMetrics?[[gateRule(gateMetrics),`${num(gateMetrics.passed)} 组达标`],
    ['已评完 / 时长达标',`${num(gateMetrics.evaluated)} / ${num(gateMetrics.voices)} 组`],
    ['超限 / 待判',`${num(gateMetrics.rejected)} / ${num(gateMetrics.pending)} 组`]]:metrics;
  $('#dataset-stats').innerHTML=shown.map(([label,value])=>`<div><span>${label}</span><strong>${value}</strong></div>`).join('');
  const admission=dataset.manual_admission;
  const admissionLine=$('#manual-admission');
  admissionLine.hidden=!admission;
  if(admission)admissionLine.textContent=`人工入库 · 已入库 ${num(admission.admitted)} 组 · 已否决 ${num(admission.rejected)} 组 · 待判定 ${num(admission.pending)} 组`;
  const voices=allVoices();
  const gate=dataset.final_asr_gate;
  showVoiceFilters(dataset,voices);
  const pendingThreshold=dataset.stages.find(stage=>stage.id==='s11')?.pending_asr_threshold;
  $('#voice-note').textContent=gate?`${gateRule(gate)}。已评完 ${num(gate.evaluated)}/${num(gate.voices)} 组。`
    :pendingThreshold?`当前名单按参考时长筛选。${pendingThreshold}。`:'按参考音频实际时长筛选，克隆评测结果供入库复核。';
  const access=$('#voice-access');
  const locked=dataset.final_listening_count>0&&!dataset.listening_available;
  access.hidden=!locked;
  if(locked){
    if(access.dataset.batch!==dataset.id){
      access.dataset.batch=dataset.id;
      showReviewAccess(access,{datasetId:dataset.id,tab:'voices'});
      const prompt=document.createElement('p');
      prompt.textContent=`本批已交付 ${num(dataset.final_listening_count)} 个音色。使用已有的项目审听链接，即可在此浏览器试听。`;
      access.prepend(prompt);
    }
  }else{
    delete access.dataset.batch;
    access.replaceChildren();
  }
  $('#voice-panel').hidden=!voices.length;$('#voices-empty').hidden=locked||Boolean(voices.length);
  $('#voice-note').hidden=!voices.length||dataset.id===commonVoiceJaId;
  $('#voices-empty h3').textContent=hasFinalListening(dataset)?'暂无最终音色':'暂无参考音色';
  $('#voices-empty-text').textContent=dataset.final_listening_count===0&&dataset.s10_summary?.ge58===0
    ?`通过声纹核验的 ${num(dataset.s10_summary.verified_groups)} 组音频均不足 ${num(dataset.min_reference_seconds)} 秒，未进入合成评测。`
    :`${datasetLabel(dataset)} · ${dataset.status}`;
  renderVoiceFilters();renderVoices();renderDatasetProgress();setLanguageTab(state.tab);
}
function selectDataset(datasetId){
  const language=currentLanguage();
  if(datasetId!=='overview'&&!language.datasets.some(dataset=>dataset.id===datasetId))return;
  const dataset=language.datasets.find(item=>item.id===datasetId);
  if(state.batch!==datasetId&&dataset?.default_tab)state.tab=dataset.default_tab;
  stopAudio();state.batch=datasetId;state.page=1;state.query='';state.voiceFilter=defaultVoiceFilter(dataset);state.sort='duration-desc';
  $('#search').value='';$('#sort').value=state.sort;
  const explicit=datasetId!=='overview'||language.default_dataset;
  const hash=`#languages/${state.language}`+(explicit?`?dataset=${encodeURIComponent(datasetId)}`:'');
  if(location.hash!==hash)history.pushState(null,'',hash);state.view=hash;
  renderDatasetButtons();renderBatchContent();
}

function speakerLabel(voice){
  const speaker=String(voice.speaker??'未知');
  if(voice.batch_id===commonVoiceJaId&&/^[0-9a-f]{24,}$/i.test(speaker)){
    return `${speaker.slice(0,8)}…${speaker.slice(-6)}`;
  }
  return speaker;
}
function voiceRows(){
  let rows=allVoices().filter(voice=>{
    if(state.voiceFilter==='all')return true;
    if(state.voiceFilter in asrLabel)return voice.asr_decision===state.voiceFilter;
    return voice.retained===(state.voiceFilter==='retained');
  });
  const query=state.query.trim().toLowerCase();
  if(query)rows=rows.filter(voice=>[voice.speaker,voice.id,voice.qwen?.public_id,voice.batch_name,speakerLabel(voice),...Object.values(voice.annotation||{})]
    .join(' ').toLowerCase().includes(query));
  const [field,direction]=state.sort.split('-'),factor=direction==='asc'?1:-1;
  return rows.sort((a,b)=>{if(a[field]==null&&b[field]!=null)return 1;if(a[field]!=null&&b[field]==null)return -1;return ((a[field]??0)-(b[field]??0))*factor||String(a.speaker).localeCompare(String(b.speaker),'zh-CN',{numeric:true});});
}
function clockTime(seconds){if(!Number.isFinite(seconds))return '0:00';return `${Math.floor(seconds/60)}:${String(Math.floor(seconds%60)).padStart(2,'0')}`;}
function renderVoiceFilters(){$$('#voice-filters button').forEach(button=>{const active=button.dataset.filter===state.voiceFilter;button.classList.toggle('selected',active);button.setAttribute('aria-pressed',String(active));});}
const acousticFields=[['pitch','音高感'],['pace','语速感'],['emotion','情绪'],['environment','录音环境']];
function voiceEstimates(voice,compare){
  const label=voice.annotation,qwen=voice.qwen;
  if(!label)return `<span class="gender">${voice.gender==='female'?'女':voice.gender==='male'?'男':'—'}</span>`;
  const gender=esc(label['性别']),age=esc(label['听感年龄（岁）']),band=esc(label['年龄段']);
  if(label['审听序号']){
    const years=age?age+' 岁':'待复核';
    return `<span class="gender">${esc(label['审听序号'])} · ${gender}</span><div class="wer-detail">${years} · ${band}</div>
      <details class="model-traits"><summary>${esc(label['音色特质']||'待复核')}</summary>
      <dl>${acousticFields.map(([,name])=>`<dt>${name}</dt><dd>${esc(label[name])}</dd>`).join('')}</dl></details>`;
  }
  if(!compare)return `<span class="gender">${gender}</span><div class="wer-detail">${age} 岁 · ${band}</div>`;
  const differences=[];
  if(qwen && qwen.gender!=='待复核' && qwen.gender!==label['性别'])differences.push('性别');
  if(qwen?.age_years!=null && qwen.age_band!==label['年龄段'])differences.push('年龄段');
  const qwenEstimate=qwen?[esc(qwen.gender),qwen.age_years==null?'':esc(qwen.age_years)+' 岁',esc(qwen.age_band)].filter(Boolean).join(' · '):'未评测';
  const traits=qwen?`<details class="model-traits"><summary>Qwen 音色 · ${esc(qwen.timbre||'未标注')}</summary>
    <dl>${acousticFields.map(([key,name])=>`<dt>${name}</dt><dd>${esc(qwen[key])}</dd>`).join('')}</dl></details>`:'';
  return `<dl class="model-estimates" aria-label="性别与听感年龄">
    <dt title="audEERING Wav2Vec2">Wav2Vec2</dt><dd>${gender} · ${age} 岁 · ${band}</dd>
    <dt title="Qwen3-Omni-30B-A3B-Instruct">Qwen3-Omni</dt><dd>${qwenEstimate}</dd></dl>
    ${differences.length?`<span class="model-disagreement">${differences.join('、')}不同</span>`:''}${traits}`;
}
function renderVoices(){
  stopAudio();
  const rows=voiceRows(),pages=Math.max(1,Math.ceil(rows.length/15));state.page=Math.min(Math.max(1,state.page),pages);
  const start=(state.page-1)*15,visible=rows.slice(start,start+15);
  const dataset=selectedDatasets()[0];
  const compare=Boolean(dataset?.s12_comparison);
  const commonVoiceCer=isJaCerBatch(dataset);
  const labels=commonVoiceCer?cerLabel:asrLabel;
  $('#voice-gender-heading').textContent=compare?'双模型 · 性别 / 听感年龄':dataset?.s12_backend==='qwen3_omni'?'千问 · 听感标注':dataset?.s12_catalog?'性别 / 听感年龄':'性别';
  $('#voice-rows').closest('table').classList.toggle('has-model-comparison',compare||hasFinalListening(dataset));
  const admission=dataset?.manual_admission;
  $('#admission-heading').hidden=!admission;
  $('#voice-status-heading').textContent=commonVoiceCer?'CER 判定':dataset?.final_asr_gate?'筛选结果':admission?'参考时长筛选':'状态';
  $('#voice-rows').innerHTML=visible.length?visible.map(voice=>{
    const speaker=String(voice.speaker??'未知');
    const label=speakerLabel(voice);
    const unit=errorMetric(state.language)==='CER'?'字符':'词';
    const scoreDetail=voice.scored?`${num(voice.errors)} 次${unit}级错误 / ${num(voice.words)} 个参考${unit} · ${num(voice.scored)} 句`:'未评测';
    const audio=voice.audio_url?`<div class="audio-player"><button class="play-button" type="button" aria-label="播放说话人 ${esc(label)} 的参考音频" aria-pressed="false">${icon('play')}</button><input class="audio-seek" type="range" min="0" max="100" value="0" step="0.1" aria-label="说话人 ${esc(label)} 的播放进度"><span class="audio-time">${clockTime(voice.duration)}</span><audio preload="none" src="${esc(voice.audio_url)}" hidden></audio></div>`:'<span class="audio-unavailable">本地工作台可试听</span>';
    const verdict=voice.manual_admission??voice.voice_verdict??(admission?.pending===admission?.total?'pending':null);
    const manual=admission?`<td>${voice.retained?({admitted:'已入库',rejected:'已否决',pending:'待判定'}[verdict]||'暂无记录'):'—'}</td>`:'';
    const sentences=dataset?.sentence_results_available&&state.data.mode==='live'&&voice.scored>0
      ?`<button type="button" class="button sentence-results" data-voice-sentences="${esc(voice.id)}" aria-haspopup="dialog" aria-controls="sentence-dialog">逐句结果</button>`:'';
    return `<tr><td class="voice-name"><div class="speaker-cell"><span class="speaker-symbol">${esc(speaker.slice(-2))}</span><div><div class="speaker-title" title="${esc(speaker)}">${esc(voice.qwen?.public_id||label)}</div><div class="voice-id" title="${esc(voice.id)}">${esc(voice.id)}</div></div></div></td>
      <td class="voice-batch"><span class="batch-cell">${esc(voice.batch_name.replace('LibriTTS · ',''))}</span></td>
      <td class="voice-profile">${voiceEstimates(voice,compare)}</td>
      <td class="voice-duration"><span class="duration ${voice.retained?'':'short'}">${Number(voice.duration).toFixed(2)}<small>s</small></span></td>
      <td class="voice-score" data-metric="${errorMetric(state.language)}"><div class="wer-value">${pct(voice.wer,4)}</div><div class="wer-detail">${esc(scoreDetail)}</div>${sentences}</td>
      <td class="voice-verdict"><span class="status-label ${(voice.asr_decision?voice.asr_decision==='passed':voice.retained)?'complete':'review'}">${esc(labels[voice.asr_decision]||voiceDurationLabel(voice))}</span></td>${manual}<td class="voice-audition">${audio}</td></tr>`;
  }).join(''):`<tr><td class="empty-row" colspan="${admission?8:7}">没有匹配的音色</td></tr>`;
  $('#table-count').textContent=`共 ${num(rows.length)} 组${rows.length?` · 显示 ${start+1}–${start+visible.length}`:''}`;
  $('#export-voices').disabled=commonVoiceCer&&!rows.length;
  $('#page-number').textContent=`${state.page} / ${pages}`;$('#previous').disabled=state.page<=1;$('#next').disabled=state.page>=pages;
  wirePlayers();
}
function wirePlayers(){
  $$('.audio-player').forEach(player=>{
    const audio=player.querySelector('audio'),button=player.querySelector('button'),seek=player.querySelector('input'),time=player.querySelector('.audio-time');
    const label=button.getAttribute('aria-label');
    const sync=()=>{button.innerHTML=icon(audio.paused?'play':'pause');button.setAttribute('aria-pressed',String(!audio.paused));button.setAttribute('aria-label',audio.paused?label:label.replace('播放','暂停'));};
    button.addEventListener('click',async()=>{if(!audio.paused){audio.pause();return;}$$('#voice-rows audio').forEach(other=>{if(other!==audio)other.pause();});try{await audio.play();}catch{time.textContent='重试';button.setAttribute('title','音频加载失败，点击重试');}});
    audio.addEventListener('play',sync);audio.addEventListener('pause',sync);audio.addEventListener('ended',()=>{sync();seek.value=0;time.textContent=clockTime(audio.duration);});
    audio.addEventListener('timeupdate',()=>{if(Number.isFinite(audio.duration)&&audio.duration>0){seek.value=audio.currentTime/audio.duration*100;time.textContent=clockTime(audio.currentTime);}});
    seek.addEventListener('input',()=>{if(Number.isFinite(audio.duration)&&audio.duration>0)audio.currentTime=Number(seek.value)/100*audio.duration;});
  });
}
let sentenceRequest=null;
function showSentences(box,clips){
  if(!clips.length){box.textContent='本音色暂无已评测句。';return;}
  const options=clips.map((clip,index)=>`<option value="${index}">${index+1} / ${clips.length} · ${esc(clip.utt_id)} · CER ${pct(clip.cer,2)}</option>`).join('');
  box.innerHTML=`<label>选择评测句<select id="sentence-select">${options}</select></label><section id="sentence-detail" aria-live="polite"></section>`;
  const select=box.querySelector('select');
  const detail=box.querySelector('section');
  function show(){
    const clip=clips[select.selectedIndex];
    detail.querySelector('audio')?.pause();
    const result=clip.passed==null?'':clip.passed?' · 单句达标':' · 单句超标';
    detail.innerHTML=`<dl><dt>目标原文</dt><dd lang="ja">${esc(clip.target_text??'—')}</dd>
      <dt>识别转写</dt><dd lang="ja">${esc(clip.asr_text||'（空转写）')}</dd>
      <dt>字错误率</dt><dd>CER ${pct(clip.cer,4)}${result} · ${num(clip.errors)} 处编辑 / ${num(clip.reference_units)} 个参考字符</dd></dl>
      ${clip.audio?`<audio controls preload="none" aria-label="播放 S11 合成样音 ${esc(clip.utt_id)}" src="${esc(clip.audio)}"></audio>`:'<p class="sample-note">本句合成样音尚未接入。</p>'}`;
  }
  select.addEventListener('change',show);show();
}
async function openSentences(voice){
  const dialog=$('#sentence-dialog'),box=$('#sentence-content');
  sentenceRequest?.abort();
  const request=new AbortController();sentenceRequest=request;
  stopAudio();
  $('#sentence-voice').textContent=`${voice.batch_name} · ${voice.speaker||voice.id}`;
  $('#sentence-summary').textContent=`已评测 ${num(voice.scored)} 句 · 汇总字错误率（CER）${pct(voice.wer,4)}`;
  box.textContent='正在读取逐句结果…';
  if(!dialog.open)dialog.showModal();
  try{
    const query=new URLSearchParams({voice:voice.id});
    const response=await fetch(`./api/stage-examples/${encodeURIComponent(voice.batch_id)}/s11?${query}`,{signal:request.signal});
    if(!response.ok)throw Error('逐句结果读取失败');
    const data=await response.json();
    if(!request.signal.aborted)showSentences(box,data.clips);
  }catch(error){
    if(request.signal.aborted)return;
    box.innerHTML='<p role="status">逐句结果暂时无法加载。 <button class="button" type="button">重新加载</button></p>';
    box.querySelector('button').addEventListener('click',()=>openSentences(voice));
  }
}
$('#voice-rows').addEventListener('click',event=>{
  const button=event.target.closest('[data-voice-sentences]');
  if(!button)return;
  const voice=allVoices().find(item=>item.id===button.dataset.voiceSentences);
  if(voice)openSentences(voice);
});
$('#close-sentences').addEventListener('click',()=>$('#sentence-dialog').close());
$('#sentence-dialog').addEventListener('click',event=>{if(event.target===event.currentTarget)event.currentTarget.close();});
$('#sentence-dialog').addEventListener('close',()=>{
  if($('#sentence-dialog').open)return;
  sentenceRequest?.abort();sentenceRequest=null;
  $('#sentence-content audio')?.pause();
  $('#sentence-content').replaceChildren();
});
function reasonShare(count,total){
  if(!total)return '—';
  if(count===0)return '0%';
  const percent=100*count/total;
  const digits=percent>=0.1?2:Math.min(10,2-Math.floor(Math.log10(percent)));
  return `${percent.toFixed(digits)}%`;
}
function stepLabel(id){return id==='reference'?'REF':`S${id.slice(1).padStart(2,'0')}`;}
const batchStageNames={s2:'人声检测',s4:'音质',s6:'转写核对',s7:'首尾边界',s8:'语速',s9:'文本去重',s10:'声纹核验',reference:'参考音频',s11:'克隆评测'};
function batchRuleSummary(dataset){
  if(dataset.whole_sentence)return '<p>按已核验组选择完整句，优先接近 65 秒，最低 58 秒，可保留超过 65 秒的整句。组内对齐响度，句间隔 75 毫秒。</p>';
  if(dataset.id==='openslr-es'){
    const stats=dataset.s10_summary;
    const gate=dataset.final_asr_gate;
    const outcome=gate?.finalized
      ?`MiniMax 每组生成 50 句，按音色汇总词错误率（WER），${num(gate.passed)} 组达到 WER ≤ ${pct(gate.max_error_rate,2)} 的要求。`
      :gate?'正在进行克隆评测。':'尚未进入克隆评测。';
    if(stats&&dataset.aligned_references)return `<p>有效人声至少 4 秒。同一说话人编号下至少两段录音通过声纹核验，才可组装参考音频。共 ${num(stats.verified_groups)} 组通过声纹核验，另有 ${num(stats.review)} 段待补样或复核。</p><p>先对齐各句响度，再按 75 毫秒间隔拼接完整句。${num(dataset.retained)} 组达到 58–65 秒。${outcome}</p>`;
    return '<p>按说话人编号对西语朗读录音进行分组和文本去重。各阶段的筛选结果见下表。</p>';
  }
  if(dataset.castbox_progress)return '<p>按清单排除已处理分片。筛选新增录音，按录音内的说话人标签去重，再做声纹核验。达标音色以每组 50 句汇总的字符错误率为准。</p>';
  const verified=dataset.s10_summary;
  if(verified){
    const v=verified;
    const scope=dataset.stages.find(s=>s.id==='s10').rules;
    const priority=v.priority_groups?`其中 ${num(v.priority_groups)} 组已做边界核验，尚未人工复听。`:'';
    const similar=v.similar_ge58?`另有 ${num(v.similar_ge58)} 组累计满 58 秒，因批内声纹相近单列复核。`:'';
    const prior=v.prior_voices?`与首批声纹相近的共 ${num(v.prior_hits)} 组，其中 ${num(v.prior_new_holds)} 组仅因跨批相近而暂留。此处统计包含不足 58 秒的组。`:'';
    if(dataset.aligned_references){
      const ref=dataset.stages.find(s=>s.id==='reference');
      const gate=dataset.final_asr_gate;
      const review=priority+similar;
      const result=gate?`每组按完整句拼接，句间隔 75 毫秒。响度对齐至组内平均值，真峰值不超过 −1 dBTP。每个音色按 50 句汇总字符错误率，CER ≤ 3% 才进入千问标注。`:'按实际组装时长核验参考音频，未满足要求的组暂留。';
      return `<p>${esc(scope)} ${num(v.verified_groups)} 组通过声纹核验，${num(ref.passed)} 组通过 REF。${review}${prior}</p><p>${result}</p>`;
    }
    const detail=priority+similar+(v.yodas3_pairs?`已完成与日语 YODAS3 的 ${num(v.yodas3_pairs)} 对跨库比对。`:'');
    return `<p>${esc(scope)} 共 ${num(v.verified_groups)} 组通过，${num(v.review)} 段待补样或复核。${detail}${prior}</p><p>按 75 毫秒句间隔估算，通过组中有 ${num(v.ge58)} 组累计满 58 秒，${num(v.feasible)} 组可用完整句拼成 58–65 秒。尚未组装参考音频，未计入交付。</p>`;
  }
  const y=dataset.yodas_ja_summary;
  if(y){
    const result=y.complete?`按 75 毫秒句间隔估算，${num(y.ge58)} 组满 58 秒，其中 ${num(y.ge60)} 组满 60 秒。`:'S08 的保留数会随批次增加，最终候选以 S09 全集去重为准。';
    if(y.reading)return `<p>JVS 仅筛选普通朗读，排除耳语和假声。S06 按朗读原文核对转写，字符错误率不超过 5%。${y.complete?result:'正在筛选普通朗读。'}本批止于 S08，未去重、未核验声纹，未计入交付。</p>`;
    const scope=y.video_scope?'日语 Emilia-YODAS 在同一视频内按说话人标签去重，跨视频保留候选。':'日语 YODAS3 按 spk080 全局说话人标签跨视频去重。';
    return `<p>${scope}${result}尚未进行 S10 声纹核验，未计入交付。</p>`;
  }
  if(dataset.selection_summary){
    const s=dataset.selection_summary;
    const t=s.trial;
    if(t)return `<p>按原局部标签，${num(s.ge58)} 组预计满 58 秒。跨录音比对声纹并重新去重后，${num(t.before_review)} 组达到这一时长。暂列 ${num(t.before_review-t.groups)} 组相似声纹待复核，留下 ${num(t.groups)} 组候选，其中 ${num(t.ge60)} 组预计满 60 秒。</p><p>时长按完整片段和 75 毫秒句间隔估算。尚未组装参考音频，候选未计入交付。</p>`;
    return `<p>Castbox 日语播客按分片、源录音和局部说话人标签分组。含两段及以上的有 ${num(s.multiple)} 组。按句间隔 75 毫秒估算，${num(s.ge58)} 组满 58 秒，其中 ${num(s.ge60)} 组满 60 秒。尚未核验声纹，未计入交付音色。</p>`;
  }
  const coverage=dataset.historical_coverage;
  if(coverage){
    return `<p>下表已按本批分片编号从旧批次提取处理记录。S00 覆盖 ${num(coverage.legacy_s00_shards)} / ${num(coverage.shard_pairs)} 个分片。</p>`;
  }
  const notes=dataset.rule_notes||[];
  const rows=[];
  const stages=recordedStages(dataset);
  for(const stage of stages){
    const texts=[...new Set(notes.filter(note=>note.stages.includes(stage.id))
      .map(note=>note.summary||note.actual).filter(Boolean))];
    if(!texts.length)continue;
    const text=texts.map((part,i)=>/[。！？]$/.test(part)?part:part+(i===texts.length-1?'。':'，')).join('');
    const title=batchStageNames[stage.id]||stage.title;
    rows.push(`<div><dt><button type="button" class="stage-open" data-stage-open="${esc(stage.id)}"><span>${esc(stepLabel(stage.id))}</span> ${esc(title)}</button></dt><dd>${esc(text)}</dd></div>`);
  }
  if(dataset.s10_pair_threshold!=null&&stages.some(stage=>stage.id==='s10')){
    rows.push(`<div><dt><button type="button" class="stage-open" data-stage-open="s10-pairs">S10 正式阈值 ${esc(dataset.s10_pair_threshold)}</button></dt><dd>试听同一原录音中刚过线和刚低于阈值的片段对。</dd></div>`);
  }
  const baseline=dataset.history_baseline;
  const prior=baseline?`<p>接续前已有 ${num(baseline.legacy_s01_processed)} 条 S01 判定。进度表按本批唯一输入统计，复用记录只计一次。</p>`:'';
  if(!rows.length)return prior||(stages.length?'<p>暂无规则调整。</p>':'');
  return prior+`<dl class="batch-note-list">${rows.join('')}</dl>`;
}
function ruleNotes(notes){
  return notes.map(note=>`<div class="rule-comparison"><strong>${note.stages.map(stepLabel).join(' / ')} · ${esc(note.kind||'本批调整')}</strong><dl><dt>原规则</dt><dd>${esc(note.baseline)}</dd><dt>本批</dt><dd>${esc(note.actual)}</dd></dl></div>`).join('');
}
let activeAudition=null;
function reviewDetails(stage){
  if(stage.final_asr_gate)return '';
  if(stage.mode==='evaluation'&&stage.status==='awaiting_review'){
    return '<h3>待入库判定</h3><p>本轮已完成单句可懂度评测。是否将整个音色入库，仍需人工结合汇总错误率和试听结果决定。</p>';
  }
  if(!stage.review_condition)return '';
  const planned=['pending','skipped'].includes(stage.status);
  const title=planned||stage.mode==='waived'?'标准流程的待复核条件':'待复核条件';
  let detail='';
  if(stage.pending_proposals){
    detail=`本批有 ${num(stage.pending_proposals)} 个新切片提案待复核。表格中的「筛除 / 待复核」只统计原候选，新切片单独计数。`;
  }else if(stage.review>0){
    detail=`本批有 ${num(stage.review)} 段待复核，补齐证据并通过复查后才能进入下一步。`;
  }
  const rows=(stage.review_reasons||[]).map(reason=>`<tr><th scope="row">${esc(reason.name)}</th><td>${num(reason.count)} 段</td><td>${reasonShare(reason.count,stage.review)}</td></tr>`).join('');
  return `<h3>${title}</h3><p>${esc(stage.review_condition)}</p>${detail?`<p>${detail}</p>`:''}${rows?`<table class="review-breakdown"><thead><tr><th scope="col">触发原因</th><th scope="col">片段数</th><th scope="col">占本轮待复核</th></tr></thead><tbody>${rows}</tbody></table>`:''}`;
}
const qualityMetricLabels={ovrl:'整体 OVRL',sig:'人声 SIG',bak:'背景 BAK'};
function auditionExample(item,ranking){
  if(!item)return '';
  const metric=item.metric||'ovrl';
  const facts=(item.metrics||[]).filter(([label])=>!ranking||label!==qualityMetricLabels[metric])
    .map(([label,value])=>`<dt>${esc(label)}</dt><dd>${esc(value)}</dd>`).join('');
  const position=ranking?`<div class="rank-position"><strong>${esc(qualityMetricLabels[metric])} ${esc((item.score??item.ovrl).toFixed(6))}</strong><span>第 ${num(item.rank)} 名 / 共 ${num(ranking.total)} 名</span></div>`:'';
  return `${position}<div class="sample-id">${esc(item.id)}</div>${item.speaker?`<div class="sample-speaker">说话人 / 音色　${esc(item.speaker)}</div>`:''}
    ${item.audio?`<audio controls preload="metadata" aria-label="试听 ${esc(item.id)}" src="${esc(item.audio)}"></audio>`:item.audio_unavailable_reason?`<p class="sample-note">${esc(item.audio_unavailable_reason)}</p>`:''}
    ${item.peer?`<div class="sample-speaker">同标签对照 · ${item.peer.cross_recording?'来自另一条源录音':'来自同一源录音的另一段'}</div>
      <div class="sample-id">${esc(item.peer.id)}</div>
      ${item.peer.audio?`<audio controls preload="metadata" aria-label="试听同标签对照 ${esc(item.peer.id)}" src="${esc(item.peer.audio)}"></audio>`:`<p class="sample-note">${esc(item.peer.audio_unavailable_reason||'暂无对照音频')}</p>`}`:''}
    ${item.note?`<p class="sample-note">${esc(item.note)}</p>`:''}
    ${item.draw_note?`<p class="sample-note">${esc(item.draw_note)}</p>`:''}
    ${item.reasons?.length?`<p class="sample-reasons">${item.reasons.map(esc).join('、')}</p>`:''}
    ${facts?`<dl class="measured-values">${facts}</dl>`:'<p class="sample-note">本条记录未保存数值测量。</p>'}`;
}
function sampleOptions(group){
  return group.items.map((_,i)=>`<option value="${i}">已载入 ${i+1} / ${group.items.length}</option>`).join('');
}
function metricCutoff(stage,metric){
  return Number(stage['min_'+metric]??(metric==='bak'?4:3.5)).toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:6,useGrouping:false});
}
function rankingControls(stage,group){
  const {rank}=group.items[0],total=group.ranking.total,metric=group.ranking.metric||'ovrl';
  return `<div class="rank-tools">
    <div class="sample-actions" role="group" aria-label="按分数从高到低试听">
      <button class="button" type="button" data-rank-action="prev" ${rank===1?'disabled':''}>上一条</button>
      <button class="button" type="button" data-rank-action="next" ${rank===total?'disabled':''}>下一条</button>
      <button class="button" type="button" data-rank-action="random" ${total<2?'disabled':''}>随机跳转</button>
    </div>
    <form class="rank-seek" aria-label="按分数定位">
      <label><span data-score-label>${esc(metric.toUpperCase())} ≤</span> <input type="number" name="score" step="any" required value="${esc(metricCutoff(stage,metric))}"></label>
      <button class="button" type="submit">定位</button>
      <button class="button" type="button" data-rank-action="last" hidden>听本组最低分</button>
    </form>
  </div>`;
}
function auditionGroups(stage,groups){
  const evaluation=stage.mode==='evaluation';
  const recuts=stage.id==='s5'&&stage.pending_proposals>0;
  const labels={passed:stage.id==='s12'?'已标注参考音频':stage.id==='s0'?'已核验录音':evaluation?'单句达标':'本轮通过',rejected:evaluation?'单句超标':'本轮未通过',review:recuts?'待复核重切提案':'待复核'};
  return Object.entries(groups).map(([key,group])=>{
    const unit=evaluation?'句':stage.id==='reference'?'组':recuts&&key==='review'?'个':stage.unit==='源录音'?'条源录音':'段';
    if(group.ranking?.order==='ovrl_desc'&&group.ranking.total>0&&group.items.length){
      const metrics=group.ranking.metrics||['ovrl'];
      const order=metrics.length>1
        ?`<label class="rank-order"><select data-rank-metric aria-label="${esc(labels[key])}的降序排序指标">${metrics.map(metric=>`<option value="${esc(metric)}" data-cutoff="${esc(metricCutoff(stage,metric))}" ${group.ranking.metric===metric?'selected':''}>${esc(qualityMetricLabels[metric])}</option>`).join('')}</select> 从高到低</label>`
        :'<span class="rank-order">OVRL 从高到低</span>';
      return `<section class="audition-group" data-outcome="${esc(key)}"><div class="outcome-header">
        <h3>${esc(labels[key])} <small>${num(group.count)} ${unit}</small></h3>${order}
      </div>${rankingControls(stage,group)}<span class="draw-status" role="status"></span>
      <div class="sample-body">${auditionExample(group.items[0],group.ranking)}</div></section>`;
    }
    const controls=group.count>1?`<div class="sample-actions"><button class="button random-sample" type="button" data-random-group="${esc(key)}" aria-label="随机换一条${esc(labels[key])}样例">随机换一条</button><select data-sample-group="${esc(key)}" aria-label="回听已载入的${esc(labels[key])}样例" ${group.items.length<2?'hidden':''}>${sampleOptions(group)}</select></div>`:'';
    return `<section class="audition-group" data-outcome="${esc(key)}"><div class="outcome-header"><h3>${esc(labels[key])} <small>${num(group.count)} ${unit}</small></h3>${controls}</div><span class="draw-status" role="status"></span>
      <div class="sample-body">${group.items.length?auditionExample(group.items[0]):`<p class="sample-note">${group.count?'该组暂无留存的试听样例。':`本轮没有${key==='passed'?'通过':key==='rejected'?'未通过':'待复核'}的${evaluation?'评测句':'样本'}。`}</p>`}</div></section>`;
  }).join('');
}
function trialListening(box,data,endpoint){
  const choices=data.examples.map((pair,i)=>`<option value="${i}">${esc(pair.label)} · ${pair.cross_min.toFixed(6)}</option>`).join('');
  box.innerHTML=`<div class="trial-tools"><p>同一原录音内共 ${num(data.pair_count)} 对，跨段最低分达到阈值的有 ${num(data.raw_pass_count)} 对。其中 ${num(data.eligible_pair_count)} 对同时满足片内条件。</p><label>选择片段对 <select aria-label="选择试听片段对">${choices}</select></label></div><section class="trial-comparison" aria-live="polite"></section>`;
  const select=box.querySelector('select');
  function show(){
    const pair=data.examples[Number(select.value)];
    const clips=pair.clips.map((clip,i)=>{
      const label=i===0?'片段 A':'片段 B';
      const score=clip.internal_min;
      const internal=score==null?'只有一个人声窗，无法作片内比较':`片内最低分 ${score.toFixed(6)} · ${score>=data.threshold?'达到阈值':'低于阈值'}`;
      return `<article class="audition-group"><h3>${label}</h3><p class="sample-id">${esc(clip.id)}</p>
        <audio controls preload="none" aria-label="试听${label}" src="${endpoint}/${esc(clip.wav_sha256)}.wav"></audio>
        <p>${esc(internal)}</p><p class="sample-note">原录音 ${esc(clip.start_s)}–${esc(clip.end_s)} 秒</p>${clip.text?'<p lang="es" class="trial-transcript">'+esc(clip.text)+'</p>':''}</article>`;
    }).join('');
    box.querySelector('.trial-comparison').innerHTML=`<div class="trial-pair-heading"><strong>跨段最低分 ${pair.cross_min.toFixed(6)}</strong><span>${pair.eligible_pair?'达到配对条件':'未达到配对条件'}</span></div><div class="trial-audio-pair">${clips}</div>`;
  }
  select.addEventListener('change',show);
  show();
}
function speechRateSummary(stage){
  const rows=[
    [`词速 ${stage.rate_limits.join('–')} 词/分钟`,stage.rate_counts.wpm_passed],
    [`音节速率 ${stage.syllable_limits.join('–')} 音节/秒`,stage.rate_counts.syllable_passed],
    ['两项同时达标，进入 S09',stage.passed]
  ];
  return `<section class="annotation-catalog" aria-labelledby="rate-counts-title"><h3 id="rate-counts-title">语速通过情况</h3>
    <p class="sample-note">共 ${num(stage.total)} 段。两项速率均按有效人声时长计算，音节数按转写的西语发音估计。</p>
    <table class="annotation-table" aria-labelledby="rate-counts-title"><thead><tr><th scope="col">判定条件</th><th scope="col">通过片段</th><th scope="col">通过率</th></tr></thead>
    <tbody>${rows.map(([label,count])=>`<tr><td>${esc(label)}</td><td>${num(count)} 段</td><td>${pct(stage.total?count/stage.total:null)}</td></tr>`).join('')}</tbody></table></section>`;
}
function showJapaneseCerComparison(parent,datasets){
  const batches=['genshin-ja','duplexchat-ja'].map(id=>datasets.find(batch=>batch.id===id));
  if(batches.some(batch=>!batch?.sentence_results_available))return;
  const groups=batches.map(batch=>batch.voices.filter(voice=>voice.retained&&voice.requested===50&&voice.scored===50
    &&Number.isSafeInteger(voice.errors)&&voice.errors>=0&&Number.isSafeInteger(voice.words)&&voice.words>0));
  if(groups.some(voices=>!voices.length))return;
  function results(basisPoints){
    return groups.map(voices=>{
      const count=voices.filter(voice=>voice.errors*10000<=basisPoints*voice.words).length;
      return `${num(count)} 个（${pct(count/voices.length)}）`;
    });
  }
  const presets=[100,150,200,250,300,350,400,450,500,600,700,800,1000,1200,1500];
  const section=document.createElement('section');
  section.className='annotation-catalog';
  section.innerHTML=`<h3 id="cer-comparison-title">CER 阈值试算</h3>
    <p class="sample-note">每个音色汇总 50 句，CER 等于或低于上限即计入。分母为各批已完整评测的参考音色数。</p>
    <label>自定义 CER 上限（%） <input type="number" min="0" step="0.01" placeholder="如 3.25"></label>
    <p class="sample-note" aria-live="polite" data-trial-result></p>
    <details open><summary>各档通过数与通过率</summary>
    <table class="annotation-table" aria-labelledby="cer-comparison-title"><thead><tr><th scope="col">CER 上限</th>
    ${batches.map((batch,i)=>`<th scope="col">${esc(batch.name)}（${num(groups[i].length)} 个）</th>`).join('')}</tr></thead>
    <tbody>${presets.map(bp=>`<tr><th scope="row">≤ ${bp/100}%</th>${results(bp).map(value=>`<td>${value}</td>`).join('')}</tr>`).join('')}</tbody></table></details>`;
  const input=section.querySelector('input');
  input.addEventListener('input',()=>{
    const bp=Math.round(input.valueAsNumber*100);
    const output=section.querySelector('[data-trial-result]');
    if(!input.validity.valid||!Number.isSafeInteger(bp)){
      output.textContent=input.validity.valid?'':'请输入非负百分数，最多两位小数。';
      return;
    }
    output.textContent=results(bp).map((value,i)=>`${batches[i].name}　${value}`).join('　·　');
  });
  parent.prepend(section);
}
function showQwenCatalog(box,dataset){
  const header=['审听序号','voice_id','性别','听感年龄（岁）','年龄段','音高感','音色特质','语速感','情绪','录音环境'];
  const rows=dataset.s12_catalog.rows;
  const voices=new Map(dataset.voices.map(v=>[v.id,v]));
  const body=rows.map(row=>{
    const v=voices.get(row.voice_id);
    const player=v?.audio_url?`<audio controls preload="none" aria-label="${esc(row['审听序号'])} 参考音频" src="${esc(v.audio_url)}"></audio>`:'';
    return `<tr><td><details><summary>${esc(row['审听序号'])}</summary><small>${esc(row.voice_id)}</small></details></td>
      <td>${player}</td>${header.slice(2).map(k=>`<td>${esc(row[k]||'待复核')}</td>`).join('')}</tr>`;
  }).join('');
  box.innerHTML=`<div class="annotation-catalog"><div class="section-heading compact">
    <h3>逐音色标注 · ${num(rows.length)}</h3><button type="button" class="button">下载 CSV</button></div>
    <div class="table-scroll"><table class="annotation-table qwen-catalog" aria-label="千问听感标注">
    <thead><tr>${['审听序号','参考音频','听感性别',...header.slice(3)].map(k=>`<th scope="col">${esc(k)}</th>`).join('')}</tr></thead>
    <tbody>${body}</tbody></table></div></div>`;
  box.querySelector('button').addEventListener('click',()=>download(({'duplexchat-ja':'DuplexChat','genshin-ja':'Genshin','ja-50000h':'ja_50000h'}[dataset.id]||'Common-Voice')+'-日语S12千问标注.csv',[header,...rows.map(row=>header.map(k=>row[k]))]));
  box.querySelectorAll('audio').forEach(audio=>audio.addEventListener('play',()=>{
    box.querySelectorAll('audio').forEach(other=>{if(other!==audio)other.pause();});
  }));
}
async function openAudition(button){
  const dataset=selectedDatasets()[0];
  if(!dataset)return;
  const stages=recordedStages(dataset);
  const paired=button.dataset.stageOpen==='s10-pairs'&&dataset.s10_pair_threshold!=null&&stages.some(stage=>stage.id==='s10');
  const stage=paired?{id:button.dataset.stageOpen,number:'S10',title:`正式阈值 ${dataset.s10_pair_threshold}`,
    chips:[`最低余弦 ≥ ${dataset.s10_pair_threshold}`,'同一原录音内配对','匿名声纹组']}:
    stages.find(item=>item.id===button.dataset.stageOpen);
  if(!stage)return;
  const dialog=$('#stage-dialog');
  const active={button,datasetId:dataset.id,stageId:stage.id,groups:{},controller:new AbortController()};
  activeAudition?.controller.abort();activeAudition=active;
  stopAudio();
  $('#audition-dataset').textContent=`${currentLanguage().name} · ${datasetLabel(dataset)}`;
  $('#audition-title').textContent=`${stage.number}　${stage.title}`;
  const planned=['pending','skipped','no_input'].includes(stage.status)||stage.actual_executed===false;
  const manifest=stage.mode==='manifest';
  const historical=stage.status==='historical_partial';
  $('#audition-criteria-title').textContent=historical?'历史处理记录':manifest?'清单核验结果':stage.trial?'试跑判定指标':dataset.s12_catalog&&stage.mode==='annotation'?'标注口径':planned?'标准流程指标':'本轮判定指标';
  const chips=[...(stage.mode==='waived'?stage.chips:(stage.recorded_criteria||stage.chips||[]))];
  if(stage.threshold!=null)chips.push(`本批余弦阈值 ${Number(stage.threshold).toFixed(6)}`);
  if(stage.mode==='evaluation'&&stage.clip_threshold!=null)chips.push(`试听诊断 · 单句 ${(stage.metric||errorMetric(state.language)).toUpperCase()} ≤${pct(stage.clip_threshold,0)}${hasStageListening(dataset)&&!planned?'，按句分组试听':''}`);
  $('#audition-criteria').innerHTML=chips.map(chip=>`<span>${esc(chip)}</span>`).join('');
  const summary=$('#audition-summary');
  const showNote=historical||manifest||stage.trial||stage.runtime_label||stage.feature_progress||stage.assembly_running||(stage.mode==='annotation'&&stage.note)||(dataset.private_review&&stage.note&&stage.requested_clips==null);
  summary.hidden=!showNote&&stage.requested_clips==null;
  summary.textContent=showNote?stage.note:summary.hidden?'':`计划 ${num(stage.requested_clips)} 句，已生成 ${num(stage.generated_clips)} 句，已评分 ${num(stage.scored_clips)} 句。`;
  if(dataset.id==='openslr-es'&&!planned){
    summary.hidden=false;
    summary.append(stage.id==='s11'?' 试听为 MiniMax 合成音频，参考录音来自 Google 等发布的 OpenSLR ':' 录音来自 Google 等发布的 OpenSLR ');
    for(const id of [61,71,72,73,74,75]){
      const source=document.createElement('a');
      source.href=`https://www.openslr.org/${id}/`;
      source.textContent=`SLR${id}`;
      summary.append(source,' ');
    }
    const license=document.createElement('a');
    license.href='https://creativecommons.org/licenses/by-sa/4.0/';
    license.textContent='CC BY-SA 4.0';
    summary.append('。原音及裁剪、响度调整或拼接后的样例按 ',license,' 共享。');
  }
  if(stage.id==='s11'&&dataset.sentence_results_available&&stage.evaluated!=null){
    summary.hidden=false;
    summary.textContent=`已评测 ${num(stage.evaluated)} / ${num(stage.total)} 个音色。`+summary.textContent;
  }
  if(stage.final_asr_gate){
    const gate=stage.final_asr_gate;summary.hidden=false;
    summary.textContent+=(summary.textContent?' ':'')+`已评完 ${num(gate.evaluated)} / ${num(gate.voices)} 组，${gateCounts(gate)}。`;
  }
  if(stage.mode==='annotation'&&dataset.s12_catalog)summary.textContent+=' '+stage.rules;
  if(!summary.hidden&&stage.scored_clips>0){
    const unit=stage.metric==='cer'?'字符':'词';
    summary.textContent+=` 汇总 ${errorMetric(state.language)} 为 ${pct(stage.corpus_error_rate,4)}（${num(stage.total_errors)} 处编辑 / ${num(stage.reference_units)} 个参考${unit}）。`;
  }
  const notes=(dataset.rule_notes||[]).filter(note=>note.stages.includes(stage.id));
  $('#audition-notes').innerHTML=stage.rate_counts?speechRateSummary(stage):notes.length?ruleNotes(notes):'';
  if(stage.id==='s11'&&['genshin-ja','duplexchat-ja'].includes(dataset.id)){
    showJapaneseCerComparison($('#audition-notes'),currentLanguage().datasets);
  }
  if(stage.id==='s10'&&dataset.s10_pair_threshold!=null){
    const link=document.createElement('button');
    link.type='button';link.className='button';
    link.textContent=`试听 ${dataset.s10_pair_threshold} 阈值两侧的片段对`;
    link.addEventListener('click',()=>openAudition($('#batch-notes [data-stage-open="s10-pairs"]')));
    $('#audition-notes').append(link);
  }
  if(stage.id==='s11'&&dataset.sentence_results_available&&dataset.voices.length&&stage.scored_clips>0){
    const link=document.createElement('button');
    link.type='button';link.className='button';link.textContent='按音色查看逐句结果';
    link.addEventListener('click',()=>{
      dialog.close();setLanguageTab('voices',true);
      $('#voice-rows [data-voice-sentences]')?.focus();
    });
    $('#audition-notes').append(link);
  }
  $('#audition-review').innerHTML=reviewDetails(stage);
  const box=$('#audition-groups');
  dialog.querySelector('.failure-reasons')?.remove();
  box.querySelectorAll('audio').forEach(audio=>audio.pause());
  box.innerHTML='';
  if(!dialog.open)dialog.showModal();
  if((manifest&&!dataset.public_stage_examples)||stage.feature_progress||stage.assembly_running||(stage.id==='reference'&&dataset.reference_summary_only))return;
  if(stage.status==='skipped'&&dataset.schedule_note){
    box.textContent=dataset.schedule_note;
    return;
  }
  if(stage.mode==='annotation'&&!dataset.public_stage_examples){
    if(hasFinalListening(dataset)){
      const link=document.createElement('button');
      link.type='button';link.className='button';link.textContent='最终音色试听';
      link.addEventListener('click',()=>{dialog.close();setLanguageTab('voices',true);$('#tab-voices').focus();});
      box.append(link);
      return;
    }
    if(dataset.s10_summary){box.textContent='本批仅展示标注统计。';return;}
    if(dataset.s12_backend==='qwen3_omni'){
      if(!dataset.s12_catalog){showReviewAccess(box,active);return;}
      showQwenCatalog(box,dataset);
      return;
    }
    if(dataset.s12_catalog){
      const header=['voice_id','性别','听感年龄（岁）','年龄段'];
      const rows=dataset.s12_catalog.rows.map(row=>`<tr>${header.map(key=>`<td>${esc(row[key])}</td>`).join('')}</tr>`).join('');
      const origin=state.data.mode==='live'?'.':window.location.origin;
      const download=`${origin}/api/s12/${encodeURIComponent(dataset.id)}/annotations.csv`;
      box.innerHTML=`<div class="annotation-catalog"><div class="section-heading compact"><h3>逐音色标注</h3><a class="text-link" href="${esc(download)}" download="性别与年龄.csv">下载 CSV</a></div>
        <table class="annotation-table" aria-label="性别与听感年龄"><thead><tr>${['音色 ID',...header.slice(1)].map(label=>`<th scope="col">${esc(label)}</th>`).join('')}</tr></thead><tbody>${rows}</tbody></table></div>`;
    }
    if(dataset.delivery){
      const link=document.createElement('button');link.type='button';link.className='button';link.textContent='查看最终交付';
      link.addEventListener('click',()=>{dialog.close();setLanguageTab('delivery',true);});
      box.prepend(link);
    }else if(!dataset.s12_catalog){box.textContent=stage.status==='no_input'?'本批没有进入标注的音色。':stage.processed?'标注完成后可按数据集导出。':'本批尚无标注明细。';}
    return;
  }
  if(['pending','skipped','no_input'].includes(stage.status)){
    box.textContent=stage.input_preparation||{pending:'本环节尚未运行，暂无判定或试听样例。',skipped:'本批次按约定跳过此环节，暂无判定或试听样例。',no_input:'没有时长达标的音色进入评测，本轮生成了 0 句音频。'}[stage.status];
    return;
  }
  if(stage.reasons?.length&&(!stage.review_reasons?.length||!dataset.private_review)){
    box.insertAdjacentHTML('afterend',renderFailureReasons([stage],'audition-reason-heading'));
  }
  if(historical||!hasStageListening(dataset))return;
  if(state.data.mode!=='live'){
    const local=location.protocol==='file:'||['localhost','127.0.0.1','[::1]'].includes(location.hostname);
    const origin=local?'http://127.0.0.1:8890':window.location.origin;
    const params=new URLSearchParams({dataset:dataset.id,tab:'progress',listen:stage.id});
    box.innerHTML=`<p><a href="${origin}/#languages/${encodeURIComponent(state.language)}?${esc(params.toString())}">在实时站试听本环节</a></p>`;
    return;
  }
  box.textContent='正在读取本环节的试听样例…';
  try{
    const endpoint=paired?`./api/${stage.id}/${encodeURIComponent(dataset.id)}`:`./api/stage-examples/${encodeURIComponent(dataset.id)}/${encodeURIComponent(stage.id)}`;
    const response=await fetch(endpoint,{signal:active.controller.signal});
    if(active!==activeAudition)return;
    if(response.status===401&&dataset.private_review){showReviewAccess(box,active);return;}
    if(!response.ok)throw Error('样例读取失败');
    const groups=await response.json();
    if(active!==activeAudition)return;
    if(paired){trialListening(box,groups,endpoint);return;}
    // S04 的公开评分记录带有原录音定位。弹窗统一通过项目会话试听。
    if(dataset.private_review&&stage.id==='s4'&&
        Object.values(groups).some(group=>group.items.some(item=>Object.hasOwn(item,'local_clip')))){
      showReviewAccess(box,active);
      return;
    }
    active.groups=groups;
    box.innerHTML=auditionGroups(stage,groups)||'<p>本环节暂无已记录的样例。</p>';
  }catch(error){
    if(active!==activeAudition||error.name==='AbortError')return;
    box.innerHTML='<p role="status">试听样例暂时无法加载。 <button type="button" class="button">重新加载</button></p>';
    box.querySelector('button').addEventListener('click',()=>openAudition(button));
  }
}
$('#dataset-progress').addEventListener('click',event=>{
  const button=event.target.closest('tr[data-stage-id]')?.querySelector('[data-stage-open]');
  if(button)openAudition(button);
});
for(const target of [$('#execution-order'),$('#batch-notes')])target.addEventListener('click',event=>{
  const button=event.target.closest('[data-stage-open]');if(button)openAudition(button);
});
$('#close-audition').addEventListener('click',()=>$('#stage-dialog').close());
$('#stage-dialog').addEventListener('click',event=>{if(event.target===event.currentTarget)event.currentTarget.close();});
$('#stage-dialog').addEventListener('close',()=>{
  if($('#stage-dialog').open)return;
  const active=activeAudition;activeAudition=null;active?.controller.abort();
  $$('#stage-dialog audio').forEach(audio=>audio.pause());
  $('#audition-groups').replaceChildren();
  $('#stage-dialog .failure-reasons')?.remove();
  if(active?.button.isConnected)active.button.focus({preventScroll:true});
});
$('#stage-dialog').addEventListener('play',event=>{
  $$('#stage-dialog audio').forEach(audio=>{if(audio!==event.target)audio.pause();});
},true);
function showSample(card,item,ranking){
  const body=card.querySelector('.sample-body');
  body.querySelector('audio')?.pause();
  body.innerHTML=auditionExample(item,ranking);
}
async function loadRankedSample(card,query,requestedMetric){
  const active=activeAudition,group=active?.groups[card.dataset.outcome];
  if(!group?.ranking||group.loading)return;
  const picker=card.querySelector('[data-rank-metric]');
  const currentMetric=group.ranking.metric||'ovrl',metric=requestedMetric||currentMetric;
  const params=new URLSearchParams(query);
  if(picker)params.set('metric',metric);
  else if('score' in query){params.delete('score');params.set('ovrl',query.score);}
  const status=card.querySelector('.draw-status');
  const seek=card.querySelector('.rank-seek');
  const last=card.querySelector('[data-rank-action="last"]');
  const buttons=card.querySelectorAll('.rank-tools button');
  group.loading=true;
  if(picker)picker.disabled=true;
  last.hidden=true;
  buttons.forEach(button=>{button.disabled=true;});
  card.setAttribute('aria-busy','true');
  status.classList.remove('draw-error');
  status.textContent='正在读取排名样例…';
  try{
    const path=[active.datasetId,active.stageId,card.dataset.outcome].map(encodeURIComponent).join('/');
    const response=await fetch(`./api/stage-ranked/${path}?${params}`,{signal:active.controller.signal});
    if(active!==activeAudition||!card.isConnected)return;
    if(response.status===401&&[commonVoiceJaId,'duplexchat-ja','genshin-ja','ja-50000h'].includes(active.datasetId)){
      showReviewAccess($('#audition-groups'),active);
      return;
    }
    if(response.status===401)throw Error(reviewAccessMessage);
    if(response.status===404&&'score' in query){
      last.hidden=false;
      throw Error(`本组没有 ${metric.toUpperCase()} ≤ ${query.score} 的片段。`);
    }
    if(!response.ok)throw Error('排名样例读取失败，请重试。');
    const item=await response.json();
    if(active!==activeAudition||!card.isConnected)return;
    if(active.datasetId===commonVoiceJaId&&Object.hasOwn(item,'local_clip')){
      showReviewAccess($('#audition-groups'),active);
      return;
    }
    group.items[0]=item;
    group.ranking.metric=item.metric||metric;
    group.ranking.total=item.total??group.ranking.total;
    if(picker&&metric!==currentMetric){
      seek.querySelector('[data-score-label]').textContent=metric.toUpperCase()+' ≤';
      seek.elements.score.value=picker.selectedOptions[0].dataset.cutoff;
    }
    showSample(card,item,group.ranking);
    status.textContent=`已切换到第 ${num(item.rank)} 名，${metric.toUpperCase()} ${(item.score??item.ovrl).toFixed(6)}。`;
  }catch(error){
    if(active===activeAudition&&error.name!=='AbortError'){
      status.classList.add('draw-error');
      status.textContent=error.message||'排名样例读取失败，请重试。';
    }
  }finally{
    group.loading=false;
    if(active===activeAudition){
      card.removeAttribute('aria-busy');
      if(picker){picker.value=group.ranking.metric||'ovrl';picker.disabled=false;}
      const rank=group.items[0].rank,total=group.ranking.total;
      buttons.forEach(button=>{
        button.disabled=(button.dataset.rankAction==='prev'&&rank===1)||
          (button.dataset.rankAction==='next'&&rank===total)||
          (button.dataset.rankAction==='random'&&total<2);
      });
    }
  }
}
$('#audition-groups').addEventListener('submit',event=>{
  const form=event.target.closest('.rank-seek');
  if(!form)return;
  event.preventDefault();
  const value=form.elements.score.valueAsNumber;
  if(Number.isFinite(value))loadRankedSample(form.closest('.audition-group'),{score:value});
});
$('#audition-groups').addEventListener('click',event=>{
  const button=event.target.closest('[data-rank-action]');
  if(!button||button.disabled||!activeAudition)return;
  const card=button.closest('.audition-group');
  const group=activeAudition.groups[card.dataset.outcome],rank=group.items[0].rank;
  let next=rank+1;
  if(button.dataset.rankAction==='prev')next=rank-1;
  if(button.dataset.rankAction==='last')next=group.ranking.total;
  if(button.dataset.rankAction==='random'){
    next=1+Math.floor(Math.random()*(group.ranking.total-1));
    if(next>=rank)next++;
  }
  loadRankedSample(card,{rank:next});
});
$('#audition-groups').addEventListener('change',event=>{
  const metric=event.target.closest('[data-rank-metric]');
  if(metric){
    loadRankedSample(metric.closest('.audition-group'),{rank:1},metric.value);
    return;
  }
  const select=event.target.closest('[data-sample-group]');if(!select||!activeAudition)return;
  showSample(select.closest('.audition-group'),activeAudition.groups[select.dataset.sampleGroup].items[Number(select.value)]);
});
$('#audition-groups').addEventListener('click',async event=>{
  const button=event.target.closest('[data-random-group]');
  const active=activeAudition;
  if(!button||button.disabled||!active)return;
  const tag=button.dataset.randomGroup,group=active.groups[tag];
  const card=button.closest('.audition-group'),select=card.querySelector('select'),status=card.querySelector('.draw-status');
  const query=new URLSearchParams();
  const current=group.items[Number(select.value)];
  if(current)query.set('current',current.id);
  for(const item of group.items)query.append('exclude',item.id);
  button.disabled=true;select.disabled=true;button.textContent='抽取中…';status.textContent='';
  try{
    const path=[active.datasetId,active.stageId,tag].map(encodeURIComponent).join('/');
    const response=await fetch(`./api/stage-random/${path}?${query}`,{signal:active.controller.signal});
    if(active!==activeAudition||!card.isConnected)return;
    if(response.status===401&&[commonVoiceJaId,'duplexchat-ja','genshin-ja','ja-50000h'].includes(active.datasetId)){
      showReviewAccess($('#audition-groups'),active);
      return;
    }
    if(!response.ok)throw Error(response.status===401?reviewAccessMessage:'暂时无法抽取，请再试一次。');
    const item=await response.json();
    if(active!==activeAudition||!card.isConnected)return;
    let index=group.items.findIndex(previous=>previous.id===item.id);
    if(index<0){
      if(group.items.length>=24)group.items.shift();
      group.items.push(item);
      index=group.items.length-1;
    }else{
      group.items[index]=item;
    }
    select.innerHTML=sampleOptions(group);select.value=String(index);select.hidden=group.items.length<2;
    showSample(card,item);
    status.classList.remove('draw-error');status.textContent=`已切换到 ${item.id}`;
  }catch(error){
    if(active===activeAudition&&error.name!=='AbortError'){
      status.classList.add('draw-error');status.textContent=error.message===reviewAccessMessage?reviewAccessMessage:'暂时无法抽取，请再试一次。';
    }
  }finally{
    if(active===activeAudition){button.disabled=false;select.disabled=false;button.textContent='随机换一条';}
  }
});
function renderFailureReasons(stages,headingId='reason-heading'){
  const groups=stages.filter(stage=>stage.reasons?.length).map(stage=>{
    const missed=stage.rejected+stage.review;
    const rows=stage.reasons.map((reason,index)=>`<tr>${index===0?`<th scope="rowgroup" rowspan="${stage.reasons.length}">${esc(stage.number)}<br>${esc(stage.title)}</th>`:''}<td>${esc(reason.name)}</td><td>${num(reason.count)}</td><td>${reasonShare(reason.count,missed)}</td><td>${reasonShare(reason.count,stage.total)}</td></tr>`).join('');
    return `<tbody data-reason-stage="${esc(stage.id)}">${rows}</tbody>`;
  });
  if(!groups.length){
    const measured=stages.filter(stage=>stage.total!=null&&!['evaluation','manifest'].includes(stage.mode));
    const countsOnly=measured.some(stage=>stage.formal_commit&&stage.rejected+stage.review>0);
    const message=countsOnly?'已提交的各项筛除原因待汇总。':measured.length?'已记录的筛选环节没有未通过样本。':'正式筛选后将在这里显示各项原因占比。';
    return `<section class="failure-reasons"><h2>未通过原因</h2><p>${message}</p></section>`;
  }
  return `<section class="failure-reasons" aria-labelledby="${headingId}"><div class="section-heading compact"><div><h2 id="${headingId}">未通过原因</h2><p>未通过数包含筛除和待复核。同一片段可命中多条规则。参考时长按说话人计数。</p></div></div><div class="dataset-card table-scroll"><table class="reason-table"><thead><tr><th scope="col">筛选环节</th><th scope="col">原因</th><th scope="col">命中数</th><th scope="col">占本步未通过</th><th scope="col">占本步全部</th></tr></thead>${groups.join('')}</table></div></section>`;
}
function renderExecutionOrder(dataset){
  const stages=recordedStages(dataset);
  const ordered=(dataset.execution_order||[]).map(id=>stages.find(stage=>stage.id===id)).filter(Boolean);
  const unknown=stages.some(s=>s.execution_position==null&&(s.processed>0||s.has_evaluation_output)&&s.actual_executed!==false);
  const steps=ordered.map((s,i)=>`<li><button type="button" data-stage-open="${esc(s.id)}" title="${esc(s.title)}" aria-label="实际第 ${i+1} 步，${esc(s.number)} ${esc(s.title)}" aria-haspopup="dialog" aria-controls="stage-dialog">${esc(s.number)}</button></li>`).join('');
  const note=unknown?'部分环节的顺序待核实':!steps?'暂无已执行环节':'';
  $('#execution-order').innerHTML=`<span class="order-label" id="execution-order-label">实际执行顺序</span>${steps?`<ol aria-labelledby="execution-order-label">${steps}</ol>`:''}${note?`<span class="order-empty">${note}</span>`:''}`;
}
function stageBackend(stage){
  if(stage.backend==='cpu+cuda')return `<span class="stage-unit">CPU + GPU</span><span class="stage-unit">GPU 已判定 ${num(stage.gpu_candidates)} 段</span>`;
  if(stage.physical_gpus?.length)return `<span class="stage-unit">GPU ${esc(stage.physical_gpus.join('、'))}</span>`;
  return stage.backend==='cpu'?'<span class="stage-unit">CPU</span>':'';
}
function renderDatasetProgress(){
  const active=selectedDatasets()[0];if(active)renderExecutionOrder(active);
  $('#dataset-progress').innerHTML=selectedDatasets().map(dataset=>{
    const stages=progressTableStages(dataset);
    if(!stages.length)return '<p class="muted">暂无处理记录。</p>';
    const sourceInput=state.language==='es'&&dataset.name==='YODAS3'?stages.find(stage=>stage.id==='s1')?.passed:null;
    return `<article class="dataset-card"><div class="table-scroll"><table class="stage-table"><thead><tr><th>筛选环节</th><th>输入</th><th>${stages.some(item=>item.id==='s12')?'保留 / 评测 / 标注':'保留 / 已评测'}</th><th>${stages.some(item=>item.id==='s12')?'留存率 / 完成率':'留存率 / 评测率'}</th><th>筛除 / 待复核</th><th>处理进度</th></tr></thead><tbody>${stages.map(stage=>{
      if(stage.placeholder)return `<tr data-stage-id="${esc(stage.id)}" class="stage-pending"><td><div class="stage-name"><span class="stage-code">${esc(stage.number)}</span><span>${esc(stage.title)}</span></div></td><td>—</td><td>—</td><td>—</td><td>—</td><td><span class="processing-status pending">${esc(stage.status_label)}</span></td></tr>`;
      const review=stage.status==='awaiting_review',rate=stage.rate;
      const historical=stage.status==='historical_partial';
      const distinctInput=stage.input_total!=null&&(stage.input_total!==stage.total||stage.input_unit!==stage.unit);
      const input=distinctInput
        ?`${num(stage.input_total)}<span class="stage-unit">${esc(stage.input_unit)}</span><span class="stage-unit">判定 ${num(stage.total)} ${esc(stage.unit)}</span>`
        :`${num(stage.total)}${stage.total!=null?`<span class="stage-unit">${esc(stage.unit)}</span>`:''}`;
      const status=stage.status_label||(review?'待复核':'已完成');
      const evaluatedLabel=stage.pending_asr_threshold?'<span class="stage-unit">已评测音色</span>':'';
      const historyLabel=stage.id==='s11'&&(stage.final_asr_gate||stage.pending_asr_threshold)?'已评测 · ':'';
      return `<tr data-stage-id="${esc(stage.id)}">
        <td><button type="button" class="stage-name stage-open" data-stage-open="${esc(stage.id)}" aria-haspopup="dialog" aria-controls="stage-dialog"><span class="stage-code">${esc(stage.number)}</span><span>${esc(stage.title)}${stage.reused?'<span class="stage-waived">复用既有结果</span>':''}${stage.mode==='waived'?'<span class="stage-waived">人工放行</span>':stage.mode==='evaluation'&&!stage.final_asr_gate?'<span class="stage-waived">仅评测</span>':''}</span></button></td>
        <td>${input}${stage.id==='s2'&&!distinctInput&&sourceInput!=null?`<span class="stage-unit">${stage.upstream_open?'上游已送入':'本步接收'} ${num(stage.source_total??sourceInput)} 条源录音</span>`:''}</td><td>${stage.final_asr_gate?`${num(stage.final_asr_gate.passed)}<span class="stage-unit">达标 · 已评完 ${num(stage.final_asr_gate.evaluated)} 组</span>`:num(stage.mode==='annotation'?stage.annotated:stage.mode==='evaluation'?stage.evaluated:stage.passed)}${evaluatedLabel}${stage.id==='s11'&&dataset.sentence_results_available?`<span class="stage-unit">已评分 ${num(stage.scored_clips)} 句 · CER ${pct(stage.corpus_error_rate,4)}</span>`:''}${stage.prior_retained!=null?`<span class="stage-unit">${historyLabel}原有 ${num(stage.prior_retained)} · 新增 ${num((stage.mode==='evaluation'?stage.evaluated:stage.passed)-stage.prior_retained)}</span>`:''}</td>
        <td><span class="retention-value">${screeningRate(rate)}</span><span class="stage-rate-caption">${rate==null?'暂无结论':esc(stage.rate_label||'留存率')}</span></td>
        <td>${stage.final_asr_gate?`<span>${num(stage.final_asr_gate.rejected)}<span class="stage-split">/</span>${num(stage.final_asr_gate.pending)}</span><span class="stage-unit">音色超限 / 待判</span>`:`<span>${num(stage.rejected)}<span class="stage-split">/</span>${num(stage.review)}</span>`}</td>
        <td><div class="stage-processing"><span class="processing-status ${historical||stage.status==='paused'?'pending':review||stage.status==='failed'||stage.status==='interrupted'?'review':'complete'}">${esc(status)}</span>${historical?`<span class="stage-unit">已处理 ${num(stage.processed)} 条 · 剩余 ${num(stage.total-stage.processed)} 条</span>`:''}${stageBackend(stage)}<div class="stage-indicator"><div class="stage-progress"><span data-width="${Number(stage.progress_rate??0)*100}"></span></div><span>${stage.progress_rate==null?'—':pct(stage.progress_rate,historical?2:0)}</span></div></div></td></tr>`;
    }).join('')}</tbody></table></div></article>${renderFailureReasons(stages)}`;
  }).join('');
  applyWidths($('#dataset-progress'));
}

function setLanguagesExpanded(expanded){
  $('#language-nav').hidden=!expanded;$('#language-toggle').setAttribute('aria-expanded',String(expanded));$('#language-toggle').setAttribute('aria-label',expanded?'收起语种列表':'展开语种列表');
}
function setMenu(open){
  $('#sidebar').classList.toggle('open',open);$('#menu-toggle').setAttribute('aria-expanded',String(open));$('#nav-backdrop').hidden=!open;
  const mobile=window.matchMedia('(max-width:760px)').matches;
  $('#sidebar').inert=mobile&&!open;$('main').inert=mobile&&open;document.body.style.overflow=mobile&&open?'hidden':'';
  if(open){$('#sidebar a.active, #sidebar a').focus();}else if(document.activeElement?.closest('#sidebar')&&window.matchMedia('(max-width:760px)').matches){$('#menu-toggle').focus();}
}
function route(scroll=true){
  if(!state.data)return;
  const changed=state.view!==location.hash;
  if(changed)for(const dialog of $$('dialog[open]'))dialog.close();
  const [path,query='']=(location.hash.slice(1)||'overview').split('?');
  const params=new URLSearchParams(query);
  const [view,code]=path.split('/');
  const isLanguage=view==='languages'&&state.data.languages.some(language=>language.code===code);
  const validView=['overview','pipeline','languages'].includes(view)?view:'overview';
  const page=isLanguage?'language':validView;
  if(isLanguage&&state.language!==code){state.language=code;state.batch='overview';state.query='';state.page=1;state.voiceFilter='retained';state.sort='duration-desc';state.tab='voices';}
  if(isLanguage){
    const requested=params.get('dataset')||params.get('batch');
    let batch=requested||currentLanguage().default_dataset;
    if(code==='es'&&batch==='yodas3-es'&&!currentLanguage().datasets.some(item=>item.id===batch)){
      batch='overview';
      params.delete('batch');params.delete('tab');params.delete('listen');params.set('dataset',batch);
      history.replaceState(null,'',`#${path}?${params}`);
    }
    if(code==='ja'&&['genshin-ja-ovrl35','genshin-ja-ovrl30'].includes(batch)){
      batch='genshin-ja';
      params.delete('batch');params.set('dataset',batch);
      history.replaceState(null,'',`#${path}?${params}`);
    }
    const dataset=currentLanguage().datasets.find(item=>item.id===batch);
    const nextBatch=dataset?.id||'overview';
    if(state.batch!==nextBatch){state.batch=nextBatch;state.page=1;state.voiceFilter=defaultVoiceFilter(dataset);if(dataset?.default_tab)state.tab=dataset.default_tab;}
    const tab=params.get('tab');
    if(dataset&&['voices','progress','delivery'].includes(tab))state.tab=tab;
    else if(!requested&&dataset?.default_tab)state.tab=dataset.default_tab;
  }
  if(!isLanguage)stopAudio();
  $$('.view').forEach(el=>{el.hidden=el.id!==`view-${page}`;});
  $$('.nav-link').forEach(link=>{const active=link.dataset.route===validView;link.classList.toggle('active',active);if(active&&!isLanguage)link.setAttribute('aria-current','page');else link.removeAttribute('aria-current');});
  $$('.language-link').forEach(link=>{const active=isLanguage&&link.dataset.language===code;link.classList.toggle('active',active);if(active)link.setAttribute('aria-current','page');else link.removeAttribute('aria-current');});
  if(isLanguage){renderLanguage();if(state.view!==location.hash)setLanguagesExpanded(true);}
  const title=isLanguage?`${currentLanguage().name}`:{overview:'总览',pipeline:'筛选流程与规则',languages:'语种情况'}[validView];
  $('#breadcrumb-current').textContent=isLanguage?`语种情况 / ${title}`:title;
  document.title=`${title} · Voice Bank`;
  state.view=location.hash;
  setMenu(false);
  if(scroll)window.scrollTo({top:0,behavior:'instant'});
  if(changed&&isLanguage&&state.data.mode==='live'){
    const stage=params.get('listen');
    const button=stage&&$$('#dataset-progress [data-stage-open], #batch-notes [data-stage-open]').find(el=>el.dataset.stageOpen===stage);
    if(button)openAudition(button);
  }
}
function download(name,rows){
  const csv='\uFEFF'+rows.map(row=>row.map(value=>'"'+String(value??'').replace(/"/g,'""')+'"').join(',')).join('\r\n');
  const url=URL.createObjectURL(new Blob([csv],{type:'text/csv;charset=utf-8;'})),link=document.createElement('a');
  link.href=url;link.download=name;document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
async function activateReview(token){
  if(!/^[a-f0-9]{64}$/.test(token||''))throw Error('请使用完整的项目审听链接。');
  let response;
  try{
    response=await fetch(`./api/stage-examples/${commonVoiceJaId}/s4`,{
      method:'GET',headers:{Authorization:`Bearer ${token}`},credentials:'same-origin',
      cache:'no-store',redirect:'error',signal:AbortSignal.timeout(30000)
    });
  }catch{throw Error('连接试听服务超时，请重试。');}
  if(response.status===401)throw Error('邀请无效，请使用项目提供的最新私有试听链接。');
  if(response.status!==204)throw Error('试听服务暂时无法开启会话，请重试。');
}
function showReviewAccess(box,active){
  box.querySelectorAll('audio').forEach(audio=>audio.pause());
  box.innerHTML=`<form class="audition-group review-access">
    <label>项目审听链接 <input type="password" name="invitation" required autocomplete="off" spellcheck="false"></label>
    <button type="submit" class="button">开启试听</button><p role="status" class="sample-note"></p></form>`;
  const form=box.querySelector('form'),input=form.elements.invitation,button=form.querySelector('button'),status=form.querySelector('[role="status"]');
  status.textContent=reviewLinkError;
  form.addEventListener('submit',async event=>{
    event.preventDefault();
    let token;
    try{
      const invitation=new URL(input.value.trim());
      token=new URLSearchParams(invitation.hash.split('?')[1]).get('review_key');
    }catch{ /* A pasted value must be an invitation URL. */ }
    button.disabled=true;status.textContent='正在开启试听…';
    try{
      await activateReview(token);
      reviewLinkError='';input.value='';
      const stillOpen=active.tab==='voices'
        ?state.batch===active.datasetId&&state.tab==='voices'&&box.contains(form)
        :active===activeAudition;
      if(!stillOpen)return;
      const params=new URLSearchParams({dataset:active.datasetId,tab:active.tab||'progress'});
      if(active.stageId)params.set('listen',active.stageId);
      history.replaceState(history.state,'',`#languages/ja?${params}`);
      location.reload();
    }catch(error){status.textContent=error.message;button.disabled=false;}
  });
}
async function redeemReviewLink(){
  const [path,query]=location.hash.split('?');
  const params=new URLSearchParams(query);
  if(!params.has('review_key'))return false;
  const token=params.get('review_key');
  params.delete('review_key');
  history.replaceState(history.state,'',path+(params.size?'?'+params:''));
  try{
    await activateReview(token);
    reviewLinkError='';
    return true;
  }catch(error){
    reviewLinkError=error.message;
    return false;
  }
}
async function load(){
  if(state.busy)return;state.busy=true;$('#refresh').disabled=true;
  try{
    const options={cache:'no-store',signal:AbortSignal.timeout(60000)};
    let response=await fetch('./api/snapshot',options);
    if(response.status===404||response.status===405)response=await fetch('./dashboard-data.json',options);
    if(!response.ok)throw Error('进度接口暂时不可用');
    const data=await response.json();
    if(data.schema_version!==2)throw Error('请更新网页数据');
    if(!Array.isArray(data.languages)||!Array.isArray(data.pipeline_rules)||!data.quota_summary)throw Error('请更新网页数据');
    applyJapaneseReruns(data);
    const signature=JSON.stringify([data.languages,data.pipeline_rules,data.quota_summary]),first=!state.data;state.data=data;
    if(signature!==state.signature){state.signature=signature;renderNavigation();renderOverview();renderRules();renderLanguages();route(first);}
    $('#loading').hidden=true;$('#connection').textContent=data.mode==='live'?'实时数据':'进度快照';$('#connection').classList.remove('is-error');$('#error').hidden=true;
    $('#updated').textContent=`更新于 ${new Date(data.generated_at).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hour12:false})}`;
  }catch(error){$('#error').hidden=false;$('#error').textContent=`进度读取失败，请刷新重试。${error.message||''}`;$('#connection').textContent='连接失败';$('#connection').classList.add('is-error');$('#loading').hidden=true;}
  finally{state.busy=false;$('#refresh').disabled=false;}
}
fillIcons();
$('#refresh').addEventListener('click',load);
$('#language-toggle').addEventListener('click',()=>setLanguagesExpanded($('#language-toggle').getAttribute('aria-expanded')!=='true'));
$('#menu-toggle').addEventListener('click',()=>setMenu(!$('#sidebar').classList.contains('open')));
$('#nav-backdrop').addEventListener('click',()=>setMenu(false));
window.matchMedia('(max-width:760px)').addEventListener('change',()=>{document.body.style.overflow='';$('main').inert=false;setMenu(false);});
if(window.matchMedia('(max-width:760px)').matches)$('#sidebar').inert=true;
window.addEventListener('hashchange',async()=>{
  if(await redeemReviewLink()){
    state.view='';
    await load();
  }
  route();
});
$('#sidebar').addEventListener('click',event=>{const link=event.target.closest('a');if(!link)return;if(link.hash===location.hash)setMenu(false);if(link.dataset.route==='languages')setLanguagesExpanded(true);});
document.addEventListener('keydown',event=>{if(event.key==='Escape'&&$('#sidebar').classList.contains('open')){setMenu(false);$('#menu-toggle').focus();}if(event.key==='Tab'&&$('#sidebar').classList.contains('open')&&window.matchMedia('(max-width:760px)').matches){const links=$$('#sidebar a, #sidebar button').filter(el=>el.getClientRects().length),first=links[0],last=links[links.length-1];if(event.shiftKey&&document.activeElement===first){event.preventDefault();last.focus();}else if(!event.shiftKey&&document.activeElement===last){event.preventDefault();first.focus();}}});
document.addEventListener('click',event=>{const row=event.target.closest('[data-language-row]');if(row&&!event.target.closest('a,button'))location.hash=`languages/${row.dataset.languageRow}`;});
$('#expand-all').addEventListener('click',()=>{state.allRules=!$$('.rule').every(rule=>rule.open);$$('.rule').forEach(rule=>rule.open=state.allRules);$('#expand-all').setAttribute('aria-expanded',String(state.allRules));$('#expand-all span:last-child').textContent=state.allRules?'收起全部':'展开全部';});
$$('[data-language-tab]').forEach(button=>{button.addEventListener('click',()=>setLanguageTab(button.dataset.languageTab,true));button.addEventListener('keydown',event=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(event.key)){event.preventDefault();const tabs=$$('[data-language-tab]:not([hidden])');const index=tabs.indexOf(button);const next=event.key==='Home'?0:event.key==='End'?tabs.length-1:(index+(event.key==='ArrowRight'?1:-1)+tabs.length)%tabs.length;const target=tabs[next];setLanguageTab(target.dataset.languageTab,true);target.focus();}});});
$('#show-progress').addEventListener('click',()=>setLanguageTab('progress',true));
$('#dataset-tabs').addEventListener('click',event=>{const button=event.target.closest('[data-dataset]');if(button)selectDataset(button.dataset.dataset);});
$('#dataset-tabs').addEventListener('keydown',event=>{if(!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return;const buttons=$$('#dataset-tabs button'),index=buttons.indexOf(event.target);if(index<0)return;event.preventDefault();const next=event.key==='Home'?0:event.key==='End'?buttons.length-1:(index+(event.key==='ArrowRight'?1:-1)+buttons.length)%buttons.length;selectDataset(buttons[next].dataset.dataset);$('#dataset-tabs [aria-selected="true"]').focus();});
$('#language-dataset-cards').addEventListener('click',event=>{const button=event.target.closest('[data-open-dataset]');if(button)selectDataset(button.dataset.openDataset);});
$$('#voice-filters button').forEach(button=>button.addEventListener('click',()=>{state.voiceFilter=button.dataset.filter;state.page=1;renderVoiceFilters();renderVoices();}));
$('#search').addEventListener('input',event=>{state.query=event.target.value;state.page=1;renderVoices();});
$('#sort').addEventListener('change',event=>{state.sort=event.target.value;state.page=1;renderVoices();});
$('#previous').addEventListener('click',()=>{state.page--;renderVoices();});$('#next').addEventListener('click',()=>{state.page++;renderVoices();});
$('#export-voices').addEventListener('click',()=>{
  const dataset=selectedDatasets()[0],annotated=Boolean(dataset?.s12_catalog),compare=Boolean(dataset?.s12_comparison);
  const omni=dataset?.s12_backend==='qwen3_omni'&&annotated;
  const model=compare?'Wav2Vec2 ':omni?'Qwen3-Omni ':'';
  const columns=['说话人','音色ID','数据批次',model+'性别',...(annotated?[model+'听感年龄（岁）',model+'年龄段']:[]),'参考时长秒','时长筛选','汇总错误率','编辑数','参考单位数','已评测句数'];
  const voices=voiceRows();
  const batchName=dataset?datasetLabel(dataset,dataset.subset):'';
  const rows=voices.map(voice=>[voice.speaker,voice.id,batchName,
    ...(annotated?[voice.annotation?.['性别'],voice.annotation?.['听感年龄（岁）'],voice.annotation?.['年龄段']]:[voice.gender]),
    voice.duration,voiceDurationLabel(voice),voice.wer==null?'':pct(voice.wer,6),voice.errors,voice.words,voice.scored]);
  if(isJaCerBatch(dataset)){
    const limit=dataset.final_asr_gate?.max_error_rate;
    columns.push('整音色 CER 判定','每音色 50 句汇总 CER 上限');
    voices.forEach((voice,i)=>rows[i].push(cerLabel[voice.asr_decision]||'',limit==null?'待定':limitPercent(limit)));
  }else if(dataset?.final_asr_gate){
    columns.push('整音色 ASR 判定');
    voices.forEach((voice,i)=>rows[i].push(asrLabel[voice.asr_decision]||''));
  }
  if(omni){
    const fields=['审听序号','音色特质',...acousticFields.map(([,name])=>name)];
    columns.push(...fields);
    voices.forEach(({annotation},i)=>rows[i].push(...fields.map(k=>annotation?.[k])));
  }
  if(compare){
    columns.push('交付编号','Qwen3-Omni 性别','Qwen3-Omni 听感年龄（岁）','Qwen3-Omni 年龄段','Qwen3-Omni 音色特质',...acousticFields.map(([,name])=>'Qwen3-Omni '+name));
    voices.forEach(({qwen},i)=>rows[i].push(qwen?.public_id,qwen?.gender,qwen?.age_years,qwen?.age_band,qwen?.timbre,...acousticFields.map(([key])=>qwen?.[key])));
  }
  download(`${currentLanguage().code}_${state.batch}_音色候选.csv`,[columns,...rows]);
});
$('#export-stages').addEventListener('click',()=>{
  const language=currentLanguage(),rows=[];
  const headers=['数据集','阶段','名称','计数单位','输入','保留','已评测','筛除','待复核','比率名称','留存或评测率','处理状态','处理进度','实际执行顺序'];
  const datasets=selectedDatasets();
  const stages=datasets.flatMap(recordedStages);
  const withAnnotations=stages.some(stage=>stage.id==='s12');
  if(withAnnotations)headers.splice(7,0,'已标注');
  const withInputs=stages.some(stage=>stage.input_total!=null);
  if(withInputs){headers[4]='判定基数';headers.push('实际输入','输入单位','复用结果');}
  const withHistory=stages.some(stage=>stage.status==='historical_partial');
  if(withHistory)headers.push('历史已处理','剩余待处理');
  const withGate=datasets.some(dataset=>dataset.final_asr_gate);
  if(withGate)headers.push('整音色门槛','达标音色','超限音色','待判音色');
  for(const dataset of datasets){
    const batchName=datasetLabel(dataset,dataset.subset);
    for(const stage of recordedStages(dataset)){
      const row=[batchName,stage.number,stage.title,stage.unit,stage.total,stage.passed,stage.evaluated,stage.rejected,stage.review,stage.rate_label,pct(stage.rate,6),stage.status_label,pct(stage.progress_rate,6),stage.execution_position];
      if(withAnnotations)row.splice(7,0,stage.annotated);
      if(withInputs)row.push(stage.input_total??stage.total,stage.input_unit??stage.unit,stage.reused?'是':'');
      if(withHistory){
        if(stage.status==='historical_partial')row.push(stage.processed,stage.total-stage.processed);
        else row.push(null,null);
      }
      if(withGate){
        const g=stage.final_asr_gate;row.push(...(g?[gateRule(g),g.passed,g.rejected,g.pending]:['','','','']));
      }
      rows.push(row);
    }
  }
  download(`${language.code}_${state.batch}_筛选进度.csv`,[headers,...rows]);
});
redeemReviewLink().then(load);
setInterval(()=>{if(state.data?.mode==='live'&&!document.hidden)load();},30000);
