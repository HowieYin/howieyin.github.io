(()=>{
  'use strict';
  const $=s=>document.querySelector(s);
  const m=window.ShardMath;
  const levels=[
    {d:384,h:32,p:22.05,f:4.62,a:80.39,e:103.2},
    {d:480,h:40,p:34.20,f:7.08,a:81.48,e:134.4},
    {d:576,h:48,p:49.00,f:10.06,a:82.25,e:164.3},
    {d:672,h:56,p:66.46,f:13.56,a:82.61,e:218.5},
    {d:768,h:64,p:86.57,f:17.59,a:83.03,e:225.2}
  ];
  const theme=$('#theme-toggle');
  try{document.documentElement.classList.toggle('light',localStorage.getItem('paper-theme')==='light');}catch{}
  function themeLabel(){theme.textContent=document.documentElement.classList.contains('light')?'Dark mode':'Light mode';}
  themeLabel();theme.addEventListener('click',()=>{document.documentElement.classList.toggle('light');themeLabel();try{localStorage.setItem('paper-theme',document.documentElement.classList.contains('light')?'light':'dark');}catch{}});
  const contents=$('#contents');
  contents.open=innerWidth>800;
  const headings=[...document.querySelectorAll('.reading h2,.reading h3')];
  function markSection(){
    const current=headings.filter(h=>h.getBoundingClientRect().top<=145).at(-1)||headings[0];
    document.querySelectorAll('.toc a').forEach(a=>a.classList.toggle('active',a.hash==='#'+current.id));
  }
  let scheduled=false;
  addEventListener('scroll',()=>{if(!scheduled){scheduled=true;requestAnimationFrame(()=>{markSection();scheduled=false;});}},{passive:true});
  markSection();
  document.querySelectorAll('.toc a').forEach(a=>a.addEventListener('click',()=>{if(innerWidth<=800) contents.open=false;}));
  const modal=$('#image-modal'),modalImage=$('#modal-image');
  document.querySelectorAll('figure.original img,figure.generated img').forEach(img=>{
    img.tabIndex=0;img.setAttribute('role','button');img.setAttribute('aria-label','放大：'+img.alt);
    const open=()=>{modalImage.src=img.src;modalImage.alt=img.alt;$('#modal-caption').textContent=img.closest('figure').querySelector('figcaption').textContent;$('#modal-download').href=img.src;modal.showModal();};
    img.addEventListener('click',open);img.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();open();}});
  });
  $('#modal-close').addEventListener('click',()=>modal.close());
  modal.addEventListener('click',e=>{if(e.target===modal) modal.close();});
  document.querySelectorAll('.copy-button').forEach(b=>b.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(b.closest('.code-frame').querySelector('pre').textContent);b.textContent='Copied';}catch{b.textContent='Select code to copy';}}));
  function heads(){
    const l=levels[Number($('#head-level').value)],ratio=l.h/64;
    $('#heads-view').innerHTML=Array.from({length:12},(_,i)=>`<div class="head-cell"><span>Head ${i+1}</span><div class="head-channel">${Array.from({length:8},(_,c)=>`<i class="${c<ratio*8?'kept':'omitted'}"></i>`).join('')}</div><small>${l.h} / 64 dims</small></div>`).join('');
    $('#heads-output').textContent=`L${$('#head-level').value} · D=${l.d} · H=12 · h=${l.h}\nQKV tensor [3,12,${l.h},${l.d}] → matrix [${3*l.d},${l.d}]\n12 个头全部保留，选取各头的前 ${l.h} 个通道。每格示意 8 维。`;
    const indices=m.headIndices(4,4,2);
    $('#toy-indices').textContent=`手算例 H=4,h=4→2：${indices.join(', ')}`;
  }
  $('#head-level').addEventListener('input',heads);heads();
  const baselines={original:485.3,scala:316.7,independent:304.9};
  function budget(){
    const i=Number($('#budget-level').value),l=levels[i],ref=$('#energy-reference').value;
    $('#budget-output').textContent=`L${i} · D=${l.d} · Top-1 ${l.a.toFixed(2)}%（相对满宽 ${(l.a-83.03).toFixed(2)} pp）\n${l.p.toFixed(2)}M 参数 · ${l.f.toFixed(2)} GFLOPs · FP32 裸权重 ${(l.p*4).toFixed(2)} MB\n作者报告稳态能量 ${l.e.toFixed(1)} mJ；相对所选基准 ${baselines[ref]} mJ 节约 ${m.energySaving(l.e,baselines[ref]).toFixed(2)}%。`;
    $('#budget-bars').innerHTML=[['GFLOPs',l.f,17.59,'GFLOPs'],['裸权重',l.p*4,86.57*4,'MB'],['稳态能量',l.e,485.3,'mJ']].map(([name,v,max,unit])=>`<div><span>${name} ${v.toFixed(2)} ${unit}</span><i style="width:${100*v/max}%"></i></div>`).join('');
    $('#budget-footnote').textContent=ref==='original'?'基准是 Original 满宽；论文 65.1% 是五档等权平均。当前显示单档结果。':'基准是所选方法的五档平均，不是相同档位对照；不能据此隔离结构收益。';
  }
  $('#budget-level').addEventListener('input',budget);$('#energy-reference').addEventListener('change',budget);budget();
  function delta(){
    const from=Number($('#delta-from').value),to=Number($('#delta-to').value),path=m.steps(from,to);
    $('#delta-track').innerHTML=[from,...path].map((i,n)=>`<span class="${n===path.length?'current':''}">L${i}<small>D=${levels[i].d}</small></span>`).join('');
    const size=path.reduce((sum,l)=>sum+(to>from?[0,50.3,61.3,72.3,83.3][l]:0),0);
    $('#delta-output').textContent=path.length===0?'目标档与当前档相同：不读取 delta，不更改参数。':`L${from} → L${to}：${path.length} 个相邻 ${to>from?'up':'down'} chunks\n${to>from?`文档给出的新增权重块合计约 ${size.toFixed(1)} MB；还需反序列化、分配与复制。`:'读取目标尺寸元数据后缩小 view；旧 storage 可能仍存活。'}\n相邻切换报告均值：up 32.8 ms / down 6.9 ms；不将其线性外推为多跳实测时延。`;
    $('#delta-grid').innerHTML=Array.from({length:9},(_,i)=>`<i class="${i%3===2||Math.floor(i/3)===2?'added':'base'}">${i%3===2||Math.floor(i/3)===2?'+':'base'}</i>`).join('');
    $('#delta-example').textContent=`2×2 → 3×3：新增 ${m.deltaCells(2,2,3,3)} 个坐标 = 底部左侧 2 + 完整右列 3。`;
  }
  $('#delta-from').addEventListener('change',delta);$('#delta-to').addEventListener('change',delta);
  $('#delta-swap').addEventListener('click',()=>{const v=$('#delta-from').value;$('#delta-from').value=$('#delta-to').value;$('#delta-to').value=v;delta();});delta();
})();
