'use strict';
const repo = 'https://github.com/LIshuaiDong333/paper-replay-lab/blob/main/';
const pages = {
  'variant-audit': {
    folder: 'reasoning-eval', script: 'variant_audit.py', data: 'audit-results.json', venue: '本项目原创扩展 · DynaMath',
    title: '只能抽查三个变体，先测哪一个？',
    intro: '一道母题只要有一个变体答错，就能暴露不稳定性。在给新模型做检查时，其他模型过去犯过的错能否帮我们更快找到反例？',
    method: '按发表顺序、跨题排序、同题同行排序三种策略逐个读取判分，首次失败即停止。跨题排序只从其他模型、其他四折母题学习；同题排序还使用其他模型在当前母题上的历史判分。',
    scope: '被测模型的答案只用于计分。成本按新读取的目标模型判分次数计算；同题策略假定其余 13 个模型的历史记录已存在。一次未找到失败仍可能漏掉不稳定母题。',
    url: 'https://github.com/DynaMath/DynaMath/tree/598c3c3d732422d29580e9ecf8f2a7928a068fdd',
    heading: '抽查预算与漏检', control: '目标模型', render: audit
  },
  mvp: {
    folder: 'gui-grounding', script: 'replay.py', venue: 'CVPR 2026 · MVP',
    title: '多视角能点得更准吗？',
    intro: '同一条指令，模型先看整张软件截图，再看局部裁剪。MVP 把各个视角的点击预测映射回原图，寻找相互支持的位置。',
    method: '读取作者发布的候选坐标和覆盖分数，以 14 像素阈值独立分组。比较同一条记录上的全图预测和融合预测，最终点落入目标框即记为命中。',
    scope: '这里重放 Qwen3-VL-8B-Instruct 的 ScreenSpot-Pro 发布记录。包含重复行和未给出坐标的记录；样本是任务记录。截图推理与注意力裁剪属于上游步骤。',
    url: 'https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_MVP_Multiple_View_Prediction_Improves_GUI_Grounding_CVPR_2026_paper.html',
    heading: '全图与融合的命中率', control: '软件领域', render: mvp
  },
  dynamath: {
    folder: 'reasoning-eval', script: 'replay.py', venue: 'ICLR 2025 · DynaMath',
    title: '同一道题换种问法，还能答对吗？',
    intro: '一道母题有十种变体。平均正确率衡量答对了多少条，十次全对率则要求同一母题的每种变体都答对。',
    method: '从作者发布的模型判分矩阵，先按母题统计正确变体数，再重算平均正确率、十次全对率和两者之比。拖动下方滑块查看随机抽取 k 个变体时全部正确的概率。',
    scope: '输入为已发布的逐变体判分。这里复核聚合口径，未重新向模型提问。表格保留论文显示精度与独立重算的数值。',
    url: 'https://proceedings.iclr.cc/paper_files/paper/2025/hash/78b248ea6f627431bba5029d92be8a3d-Abstract-Conference.html',
    heading: '模型鲁棒性', control: '评测模型', render: dyna
  },
  differential: {
    folder: 'differential-attention', script: 'reproduce.py', venue: 'ICLR 2025 · Differential Transformer',
    title: '两张注意力图相减，会消掉什么？',
    intro: '一张 softmax 注意力图的每行和为 1；两张图以门值 λ 相减后，每行和为 1 − λ。若每个值向量都增加 c，聚合结果会增加 (1 − λ)c。',
    method: '独立实现一层完整差分注意力，在 CPU 上逐项对照作者代码。另用标量检索任务训练两个分支，对相同的已训练参数做消融，并向所有槽位施加相同偏移。',
    scope: '偏移数据来自四个种子的受控实验。第一分支沿用同一训练结果。误差针对标量监督目标，未测量预训练语言模型的准确率或 GPU 性能。',
    url: 'https://openreview.net/forum?id=OvoCm1gGhN',
    heading: '公共偏移消融', control: '给全部槽位增加', render: dif
  },
  superbpe: {
    folder: 'superbpe', script: 'reproduce.py', venue: 'COLM 2025 · SuperBPE',
    title: '把几个词合在一起，文本会短多少？',
    intro: 'BPE 的候选合并通常被词间空格隔开。SuperBPE 先学词内片段，再放开空格边界，让常见的跨词片段也能成为一个 token。',
    method: '把相同原文分别交给作者发布的两个 20 万词表分词器，逐文档统计 token 数。合计节省率按总 token 数计算，因此较长文档权重更大。',
    scope: '本试验使用三部英文小说和三篇 Python 教程。结果描述这六篇文本的分词长度，未测量模型训练成本、任务分数或推理时延。',
    url: 'https://proceedings.colm.cc/paper_files/paper/2025/hash/e3bf2f0f10774c474de22a12cb060e2c-Abstract-Conference.html',
    heading: '同一原文的 token 数', control: '文档或分组', render: bpe
  }
};
const $ = id => document.getElementById(id);
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
const pct = n => n.toFixed(2) + '%';
const fmt = n => n.toLocaleString('en-US');
const out = $('results');
const note = s => el('p', s, 'note');
function metrics(pairs) {
  const grid = el('div', undefined, 'metrics');
  for (const [key,val] of pairs) {
    const d = el('div', undefined, 'metric');
    d.append(el('span',key),el('strong',val)); grid.append(d);
  }
  return grid;
}
function bars(rows, limit, format) {
  const graph = el('div', undefined, 'graph');
  for (const [key,v] of rows) {
    const row = el('div', undefined, 'graphrow');
    const track = el('div', undefined, 'track');
    track.setAttribute('aria-hidden','true');
    const fill = el('div', undefined, 'fill'); fill.style.width = Math.min(100,100*v/limit)+'%';
    track.append(fill); row.append(el('span',key),track,el('output',format(v))); graph.append(row);
  }
  return graph;
}
function table(headers, rows) {
  const t=el('table',undefined,'tbl'), head=t.createTHead().insertRow(), body=t.createTBody();
  for (const h of headers) {const th=el('th',h); th.scope='col'; head.append(th);}
  for (const cells of rows) {
    const row=body.insertRow();
    cells.forEach((v,i)=>{const cell=el(i===0?'th':'td',String(v));if(!i)cell.scope='row';row.append(cell);});
  }
  return t;
}
function configure(entries, selected, render) {
  const control=$('control');
  control.replaceChildren(...entries.map(([value,text])=>new Option(text,value)));
  control.value=selected;control.disabled=false;
  control.onchange=()=>render(control.value);render(control.value);
}
function mvp(data) {
  const names={Dev:'开发工具',CAD:'计算机辅助设计',Creative:'创意软件',Scientific:'科学软件',Office:'办公软件',OS:'操作系统'};
  configure([['all','全部领域'],...Object.keys(data.by_group).map(k=>[k,names[k]||k])], 'all', key=>{
    const r=key==='all'?data.overall:data.by_group[key];
    const full=100*r.full_image_hits/r.total, fused=100*r.mvp_hits/r.total;
    const pp=fused-full;
    out.replaceChildren(metrics([['任务记录',fmt(r.total)],['命中率变化',(pp>=0?'+':'')+pp.toFixed(2)+' pp']]),
      bars([['仅全图',full],['多视角融合',fused]],100,pct),
      table(['逐条比较','记录数'],[['全图和融合均命中',fmt(r.full_image_hits-r.lost)],['全图错 → 融合对',fmt(r.rescued)],['全图对 → 融合错',fmt(r.lost)],['均未命中',fmt(r.total-r.full_image_hits-r.rescued)]]),
      note('全图命中 '+fmt(r.full_image_hits)+' 条，融合命中 '+fmt(r.mvp_hits)+' 条。pp 表示百分点。'));
    if(key==='all') out.append(note('论文表 1 报告 '+data.paper_table_percent['Qwen3-VL-8B-Instruct'].toFixed(1)+'% 与 '+data.paper_table_percent.with_MVP.toFixed(1)+'%。发布记录的逐行汇总与论文表存在小幅差异。'));
  });
}
function dyna(data) {
  configure(data.models.map(m=>[m.model,m.model]), data.models[0].model, key=>{
    const m=data.models.find(row=>row.model===key), r=m.recomputed_pct;
    const heading=el('h4','同一母题随机抽取多少个变体？','results-heading');
    const range=el('input');range.type='range';range.min='1';range.max=String(m.all_k_pct.length);range.value='5';range.id='count';
    const label=el('label',undefined,'example-label');label.htmlFor='count';
    const refresh=()=>{label.textContent='抽取 '+range.value+' 个，全部答对的概率为 '+pct(m.all_k_pct[Number(range.value)-1]);};
    range.oninput=refresh;refresh();
    out.replaceChildren(metrics([['平均正确率',pct(r.average)],['十次全对率',pct(r.all_ten)]]),
      table(['指标','本次重算','论文表格'],[['平均正确率',pct(r.average),m.paper_pct.average.toFixed(1)+'%'],['十次全对率',pct(r.all_ten),m.paper_pct.all_ten.toFixed(1)+'%'],['全对率 / 平均正确率',pct(r.robustness),m.paper_pct.robustness.toFixed(1)+'%']]),
      heading,label,range,note(fmt(m.seeds)+' 道母题，'+fmt(m.verdicts)+' 条判分。'+fmt(m.perfect_seeds)+' 道母题的十个变体全部正确。'));
  });
}
function audit(data) {
  const labels = {published:'发表顺序', cold:'跨题排序', peer:'同题同行排序'};
  configure([['all','全部模型'],...data.models.map(m=>[m.model,m.model])], 'all', key=>{
    const models = key==='all' ? data.models : data.models.filter(m=>m.model===key);
    const fragile = models.reduce((n,m)=>n+m.fragile,0);
    const range = el('input'); range.type='range'; range.id='audit-cap';
    range.min=1; range.max=10; range.value=3;
    const label = el('label'); label.htmlFor=range.id;
    const score = el('div'); score.setAttribute('aria-live','polite');
    const update = ()=>{
      const k=Number(range.value);
      label.textContent='每个模型、每道母题最多抽查 '+k+' 个变体';
      const rows=Object.entries(labels).map(([id,name])=>{
        const values=models.map(m=>m.methods[id][k-1]);
        const detected=values.reduce((n,v)=>n+v.detected,0);
        return [name,fmt(detected),fmt(fragile-detected),fmt(values.reduce((n,v)=>n+v.probes,0))];
      });
      score.replaceChildren(table(['顺序','检出','漏检','目标判分次数'],rows),
        note('对照十个完整判分，共有 '+fmt(fragile)+' 个模型与母题的组合至少错过一次。抽查达到上限就停止。'));
    };
    range.oninput=update; update();
    out.replaceChildren(label,range,score);
    if (models.length===1) {
      const examples=Object.entries(models[0].examples);
      if (examples.length) {
        out.append(el('h4','同题排序何时更快，何时更慢？','results-heading'));
        for (const [kind,e] of examples) {
          const item=el('details',undefined,'audit-example');
          item.append(el('summary',e.question+' · '+(kind==='earlier'?'提早':'推迟')+'发现失败'),
            note('首次发现失败的检查序号：发表顺序 '+e.first.published+'，同题排序 '+e.first.peer+'。'),
            note('同题顺序（变体编号）：'+e.order.join(' → ')),
            table(['变体','同行答错数 / 13','目标模型'],e.order.map(v=>[v,e.peer_failures[v-1],e.target_passed[v-1]?'正确':'错误'])));
          out.append(item);
        }
      }
    }
  });
}
function dif(data) {
  const means=data.retrieval.mean_by_condition, offsets=[...new Set(means.map(r=>r.offset))];
  configure(offsets.map(i=>[String(i),i>0?'+'+i:String(i)]),'4',key=>{
    const rows=means.filter(r=>r.offset===Number(key));
    const v=rows.find(r=>r.operator==='differential'), w=rows.find(r=>r.operator==='first_branch');
    const sign=n=>(n>0?'+':'')+n.toFixed(4);
    out.replaceChildren(metrics([['仅第一分支 · 输出变化',sign(w.mean_output_shift)],['开启差分 · 输出变化',sign(v.mean_output_shift)]]),
      table(['模型干预','均方误差'],[['仅保留第一分支',w.mse.toFixed(5)],['保留差分分支',v.mse.toFixed(5)]]),
      el('h4','完整注意力层的数值对照','results-heading'),
      table(['张量','最大绝对误差'],[['输出',data.parity.max_output_abs.toExponential(2)],['输入梯度',data.parity.max_input_grad_abs.toExponential(2)],['参数梯度',data.parity.max_parameter_grad_abs.toExponential(2)]]),
      note(data.parity.cases+' 组测试，比较完整前向与反向传播。上表的偏移实验单独运行。'));
  });
}
function bpe(data) {
  const docs=data.documents, groups=[...new Set(docs.map(r=>r.group))];
  const names={fiction:'英文小说',tutorial:'Python 教程'};
  configure([['all','全部六篇'],...groups.map(x=>['g:'+x,names[x]||x]),...docs.map(d=>['d:'+d.document,d.document])], 'all', key=>{
    const subset=docs.filter(d=>key==='all'||key==='g:'+d.group||key==='d:'+d.document);
    const total=(model,field)=>subset.reduce((n,d)=>n+d[model][field],0);
    const a=total('bpe','tokens'), b=total('superbpe','tokens');
    const example=data.examples[(key==='g:tutorial'||subset[0].group==='tutorial')?1:0];
    const tokens=(parts,cls)=>{
      const box=el('div',undefined,'tokens '+cls);
      parts.forEach(t=>box.append(el('code',t.replaceAll(' ','␣'))));return box;
    };
    out.replaceChildren(metrics([['token 减少比例',pct(100*(a-b)/a)],['计入的文档',String(subset.length)]]),
      bars([['BPE',a],['SuperBPE',b]],Math.max(a,b),fmt),
      note('SuperBPE 输出中有 '+fmt(total('superbpe','cross_word_tokens'))+' 个跨词 token。'),
      el('h4','分词器如何切同一句话','results-heading'),note('独立的短句示例，␣ 表示空格。'),
      el('span','BPE','example-label'),tokens(example.bpe,''),
      el('span','SuperBPE','example-label'),tokens(example.superbpe,'alt'));
  });
}
const cache=new Map();let version=0;let current='';
async function openPaper() {
  const hash=location.hash.slice(1), key=Object.hasOwn(pages,hash)?hash:'mvp';
  if(key===current)return;
  current=key;const token=++version, p=pages[key];
  document.title=p.venue+' · Paper Replay Lab';
  document.querySelectorAll('nav a').forEach(a=>{if(a.hash==='#'+key)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});
  for(const [id,value] of Object.entries({venue:p.venue,question:p.title,intro:p.intro,method:p.method,scope:p.scope,'exp-title':p.heading,'control-label':p.control}))$(id).textContent=value;
  const dataUrl='./'+p.folder+'/'+(p.data || 'results.json');
  const links=[[key==='variant-audit'?'判分数据来源 ↗':'会议论文 ↗',p.url],['中文复现讲解',repo+p.folder+'/README.md'],['运行代码',repo+p.folder+'/'+p.script],['原始结果 JSON',dataUrl]];
  $('links').replaceChildren(...links.map(([text,url])=>{const a=el('a',text);a.href=url;return a;}));
  $('reading').setAttribute('aria-busy','true');$('control').disabled=true;$('control').replaceChildren();$('control').onchange=null;
  out.replaceChildren(note('正在加载复现结果…'));
  try {
    if(!cache.has(key)) {
      const resp=await fetch(dataUrl);if(!resp.ok)throw Error('HTTP '+resp.status);
      cache.set(key,await resp.json());
    }
    if(token===version)p.render(cache.get(key));
  } catch(err) {
    if(token===version){
      const message=el('p','未能读取这篇论文的结果数据，请检查网络后重试。','error');
      const retry=el('button','重新加载');retry.onclick=()=>{current='';openPaper();};
      out.replaceChildren(message,retry);
    }
  } finally {if(token===version)$('reading').setAttribute('aria-busy','false');}
}
document.querySelector('.skip').addEventListener('click',e=>{e.preventDefault();$('reading').focus();});
window.addEventListener('hashchange',openPaper);
openPaper();
