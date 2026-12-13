'use strict';
// Кодирование текста детекторами — версия 27 (база с 2026-12-13): версия 26 + ссылки вместо близких узлов (повторяющийся
// кусок, у которого не меньше 80 % букв на своих местах совпадает с более частым узлом слоя, узлом не становится).
// Страница — только рисунок и поле ввода. Символы и их биты, окна позиции и их наборы букв, какие буквы окна показывать,
// память (обучение — потоковое, проходами) и поиск без таблицы считает сервер на Kotlin (text_detectors/kotlin, команда
// serve; запросы — Server.kt). Устройство и замеры — docs/DETECTORS_ENCODING.md.
const el=id=>document.getElementById(id);
const layerInput=el('layers'),autoLayers=el('auto-layers'),pruneInput=el('prune'),fileInput=el('file');
const input=el('input'),matrix=el('matrix'),positions=el('positions'),viewport=el('viewport'),aligned=el('aligned');
const glyph=c=>({' ':'␣','\n':'↵','\r':'␍','\t':'⇥'})[c]??c;
const svgNS='http://www.w3.org/2000/svg';
function svg(tag,attrs,parent){
  const node=document.createElementNS(svgNS,tag);
  for(const [k,v] of Object.entries(attrs))node.setAttribute(k,v);
  parent.append(node);
  return node;
}
function control(text,style){
  const b=document.createElement('button');b.type='button';b.className=style;b.textContent=text;return b;
}
const number=x=>x.toLocaleString('ru-RU');
const BITS=256;

// ===================================================================== поле ввода и данные сервера
// Поле ввода по символам (кодовым точкам) — для строки текста и курсора; места символов в строке поля (UTF-16).
let chars=[],n=0,offsets=new Int32Array(1);
function setChars(value){
  chars=Array.from(value);n=chars.length;offsets=new Int32Array(n+1);
  for(let i=0;i<n;i++)offsets[i+1]=offsets[i]+chars[i].length;
}
function boundaryAt(offset){
  let lo=0,hi=n;
  while(lo<hi){const m=(lo+hi+1)>>1;if(offsets[m]<=offset)lo=m;else hi=m-1;}
  return lo;
}
// От сервера: версия текста, символы, бит каждого символа, ширины и имена слоёв, состояние памяти, данные позиции.
let version=0,symbols=[],bits=[],bitSymbols=new Map(),widths=[1],groups=['L1','C1','R1'];
let mem={state:'none',stage:'',stats:null},view=null,viewReq=0,postReq=0,statusTimer=0,postTimer=0;
const pruneK=()=>{const v=Math.floor(Number(pruneInput.value));return Number.isFinite(v)&&v>=2?v:2;};
const layerSpec=()=>autoLayers.checked?'auto':layerInput.value.trim().split(/[\s,;]+/).filter(Boolean).join(' ');
// Текст — на сервер (там же — обучение в фоне); normalise — текст из файла: сервер вернёт его строчными, пробелы подряд — один.
async function sendText(value,normalise=false){
  const req=++postReq;
  clearTimeout(statusTimer);
  mem={state:'building',stage:'текст на сервер',stats:null};view=null;memoryInfo();drawGraph();
  let d;
  try{
    const r=await fetch('/api/text?k='+pruneK()+'&widths='+encodeURIComponent(layerSpec())+(normalise?'&normalise=1':''),
      {method:'POST',body:value,headers:{'Content-Type':'text/plain; charset=utf-8'}});
    d=await r.json();
  }catch(e){mem={state:'error',stage:'сервер не отвечает',stats:null};memoryInfo();return;}
  if(req!==postReq)return;  // пока ждали, текст снова сменился
  if(d.error){el('layer-error').textContent=d.error;mem={state:'error',stage:d.error,stats:null};memoryInfo();return;}
  el('layer-error').textContent='';
  version=d.version;symbols=d.symbols;bits=d.bits;widths=d.widths;groups=d.groups;
  bitSymbols=new Map();bits.forEach((b,c)=>{if(!bitSymbols.has(b))bitSymbols.set(b,symbols[c]);});
  if(autoLayers.checked)layerInput.value=widths.join(' ');
  if(d.text!=null){input.value=d.text;setChars(d.text);selected=Math.max(0,Math.min(selected,n-1));}
  layout();update();pollStatus();
}
async function pollStatus(){
  clearTimeout(statusTimer);
  const v=version;
  let d;
  try{d=await (await fetch('/api/status?version='+v)).json();}catch(e){statusTimer=setTimeout(pollStatus,1000);return;}
  if(v!==version||d.state==='stale')return;
  mem={state:d.state,stage:d.stage,stats:d.stats};memoryInfo();
  if(d.state==='building')statusTimer=setTimeout(pollStatus,300);
  else requestView();
}
// Данные выбранной позиции: окна (места, наборы букв, повторы), сколько окон зажгли каждый символ, ответ памяти.
async function requestView(){
  if(!n||!version)return;
  const req=++viewReq,v=version,pos=selected;
  let d;
  try{d=await (await fetch('/api/view?version='+v+'&pos='+pos+'&half='+half)).json();}catch(e){return;}
  if(req!==viewReq||v!==version||d.state==='stale')return;
  view=d;lastWindowKey='';drawView();
}
function memoryInfo(){
  const head='символов <b>'+number(n)+'</b> · ';
  if(mem.state==='building'){el('memory-info').innerHTML=head+'память строится (сервер): '+mem.stage;return;}
  if(mem.state==='error'){el('memory-info').innerHTML=head+'ошибка: '+mem.stage;return;}
  const m=mem.stats;
  if(!m){el('memory-info').innerHTML=head;return;}
  const merged=(m.perTier||[]).reduce((s,x)=>s+(x.merged||0),0);
  el('memory-info').innerHTML=head+'память: кусков <b>'+number(m.nodes)+'</b> (встречено разных '+number(m.candidates)+', забыто '
    +number(m.forgotten)+', ссылок на близкие '+number(merged)+') · букв '+number(m.letterNodes)+' · ссылок на части <b>'+number(m.links)
    +'</b> · самый длинный кусок <b>'+number(m.reach)+'</b> символов (слоёв с кусками '+(m.maxTier+1)+')'
    +(m.sets?' · наборы окон от '+number(m.setsFrom)+': узлов <b>'+number(m.sets.nodes)+'</b>, переходов '+number(m.sets.transitions):'');
}

// ===================================================================== раскладка и строка текста
// Выбранная позиция всегда в средней клетке, текст сдвигается под ней; рисуются только видимые клетки.
const track=40;
let gutter=52,width=0,half=1,selected=0,active=-1,pendingFrame=0,lastWindowKey='';
const cellX=column=>gutter+(column+.5)*track;
function layout(){
  gutter=Math.max(52,34+18*String(widths.at(-1)).length);
  half=Math.max(1,Math.floor((viewport.clientWidth-gutter-track)/(2*track)));
  const span=2*half+1;
  width=Math.max(viewport.clientWidth,gutter+track*span);
  aligned.style.width=width+'px';
  aligned.style.setProperty('--track',track+'px');
  aligned.style.setProperty('--gutter',gutter+'px');
  aligned.style.setProperty('--letter-count',String(span));
  aligned.style.setProperty('--axis-x',cellX(half)+'px');
  lastWindowKey='';
}
function select(i){selected=i;active=-1;update();}
// Текст сменился: строка текста — сразу, на сервер — после паузы в наборе (длинный текст — дольше).
function rebuild(followCaret=false){
  setChars(input.value);
  if(followCaret)selected=boundaryAt(input.selectionStart)-1;
  selected=Math.max(0,Math.min(selected,n-1));active=-1;
  view=null;layout();update();
  clearTimeout(postTimer);
  postTimer=setTimeout(()=>sendText(input.value),n>50000?600:150);
}
function drawText(){
  positions.replaceChildren();
  const label=document.createElement('div');label.className='position-rail';
  label.textContent='Текст';label.setAttribute('aria-hidden','true');positions.append(label);
  if(!n){
    const empty=control('Введите текст…','input-empty');
    empty.onclick=()=>input.focus({preventScroll:true});positions.append(empty);
    return;
  }
  for(let k=selected-half;k<=selected+half;k++){
    const cell=document.createElement('div');cell.className='position-cell';cell.dataset.k=k;
    if(k>=0&&k<n){
      const c=chars[k],b=control(glyph(c),'pos');
      b.dataset.i=k;
      b.setAttribute('aria-label','Позиция '+(k+1)+' · '+glyph(c));
      b.setAttribute('aria-pressed',String(k===selected));
      b.title='Щелчок ставит букву в середину.';
      b.onclick=e=>{
        const box=b.getBoundingClientRect();
        const boundary=e.detail&&e.clientX<box.left+box.width/2?k:k+1;
        select(k);
        input.focus({preventScroll:true});
        input.setSelectionRange(offsets[boundary],offsets[boundary]);
        showCaret();
      };
      cell.append(b);
      if(k===selected)cell.classList.add('selected');
    }
    positions.append(cell);
  }
}
function showCaret(){
  const start=input.selectionStart,end=input.selectionEnd;
  positions.querySelectorAll('.pos').forEach(b=>{
    const i=Number(b.dataset.i);
    b.classList.toggle('caret-before',start===end&&i===0&&start===0);
    b.classList.toggle('caret-after',start===end&&offsets[i+1]===start);
    b.classList.toggle('text-selected',start<offsets[i+1]&&end>offsets[i]);
  });
}

// ===================================================================== детекторы над текстом
// Окна позиции — с сервера: место, ширина, наборы букв с числом повторов, повторы, которые не показываются.
const letterList=w=>w.letters.map((c,i)=>glyph(symbols[c])+(w.counts[i]>1?'×'+w.counts[i]:'')).join(', ');
function drawMatrix(windows){
  const key=version+'/'+selected+'/'+half+'/'+widths.join(' ')+'/'+windows.length;
  if(key===lastWindowKey)return;
  lastWindowKey=key;
  matrix.replaceChildren();
  if(!n||!windows.length)return;
  const p=selected,lo=p-half,hi=p+half+1;  // видимые позиции [lo, hi)
  for(let level=widths.length-1;level>=0;level--){
    const band=document.createElement('div');
    band.className='family-band';band.dataset.width=widths[level];
    matrix.append(band);
    for(let side=0;side<3;side++){
      const j=side*widths.length+level,w=windows[j],name=w.name,row=document.createElement('div');
      row.className='family-row';row.dataset.family=name;row.dataset.side='LCR'[side];
      const label=document.createElement('div');
      label.className='family-label';label.textContent=name;
      label.style.marginLeft=side*(String(widths[level]).length+1.5)+'ch';
      row.append(label);band.append(row);
      const from=Math.max(w.start,lo),to=Math.min(w.end,hi);
      const gridColumn=(from-lo+2)+' / '+(to-lo+2);
      if(!w.live){
        const line=document.createElement('span');
        line.className='det-off';line.style.gridColumn=gridColumn;line.style.gridRow='1';
        const reason=name+' повторяет '+w.duplicateOf+' · то же окно, новых букв нет';
        row.classList.add('skipped');row.title=reason;row.setAttribute('aria-label',reason);
        row.append(line);
        continue;
      }
      const hidden=new Set(w.hidden);
      const b=control('','det');
      if(w.start<lo)b.classList.add('cut-left');
      if(w.end>hi)b.classList.add('cut-right');
      b.dataset.layer=j;
      b.style.gridColumn=gridColumn;b.style.gridRow='1';
      b.style.gridTemplateColumns='repeat('+(to-from)+',minmax(0,1fr))';
      b.title=name+' · '+letterList(w)+' · ширина '+w.width;
      b.setAttribute('aria-label','Позиция '+(p+1)+' · '+b.title);
      for(let k=from;k<to;k++){
        const token=document.createElement('span');
        token.style.gridColumn=String(k-from+1);token.style.gridRow='1';
        token.textContent=glyph(chars[k]);
        if(k===p)token.className='origin';
        else if(hidden.has(k))token.className='repeat';
        b.append(token);
      }
      b.onclick=()=>{active=active===j?-1:j;markActive();};
      row.append(b);
    }
  }
}
function markActive(){for(const b of matrix.querySelectorAll('.det'))b.setAttribute('aria-pressed',String(Number(b.dataset.layer)===active));}
function update(){
  drawText();
  el('detail').textContent=n?'Позиция '+(selected+1)+' · '+glyph(chars[selected]):'Введите текст.';
  showCaret();
  if(view&&view.pos===selected&&view.version===version)drawView();
  else{drawGraph();if(mem.state==='ready')requestView();}
}
function drawView(){
  drawMatrix(view?view.windows:[]);
  markActive();
  drawBits(view?view.lit:[]);
  drawGraph();
}

// ===================================================================== полосы «Биты» и «Гаусс»
const PER_DETECTOR=4,LINE=2,LABEL_ROW=13,LABEL_WIDTH=7;
const stripSize=()=>Math.max(BITS,viewport.clientWidth-gutter-8);  // не меньше пикселя на бит
// Строки подписей: подпись, которой не хватает места рядом с соседней, уходит в следующую строку.
function labelRows(items,width){
  const ends=[];
  for(const item of [...items].sort((a,b)=>a.x-b.x)){
    let row=0;
    while(row<ends.length&&ends[row]>item.x-width/2-1)row++;
    ends[row]=item.x+width/2;
    item.row=row;
  }
  return ends.length;
}
function drawBits(lit){
  const strip=el('bits'),body=PER_DETECTOR*groups.length,size=stripSize(),scale=size/BITS;
  strip.replaceChildren();
  const bars=lit.map(([c,count])=>{const bit=bits[c];return {c:symbols[c],count,bit,x:Math.floor(bit*scale)};}).sort((a,b)=>a.x-b.x);
  bars.forEach((bar,k)=>{
    bar.width=Math.max(1,Math.min(LINE,k+1<bars.length?bars[k+1].x-bar.x-1:LINE));
    bar.centre=bar.x+bar.width/2;
  });
  const rows=labelRows(bars.map(bar=>Object.assign(bar,{x0:bar.x,x:bar.centre})),LABEL_WIDTH);
  bars.forEach(bar=>{bar.x=bar.x0;});
  const top=LABEL_ROW*Math.max(1,rows),height=top+body;
  strip.setAttribute('width',size);strip.setAttribute('height',height);
  svg('rect',{class:'off',y:top,width:size,height:body},strip);
  for(const bar of bars){
    const title=glyph(bar.c)+' · бит '+bar.bit+' · детекторов '+bar.count;
    const cell=svg('rect',{class:'on',x:bar.x,y:top,width:bar.width,height:PER_DETECTOR*bar.count},strip);
    svg('title',{},cell).textContent=title;
    const letter=svg('text',{class:'letter',x:bar.centre,y:top-3-bar.row*LABEL_ROW,'text-anchor':'middle'},strip);
    letter.textContent=glyph(bar.c);
    svg('title',{},letter).textContent=title;
  }
  drawGauss(bars,size,body);
}
// Те же линии колоколом вниз: самая высокая посередине под курсором, следующие по убыванию высоты поочерёдно слева и
// справа (при равной высоте — сначала меньший номер бита).
const GAUSS_STEP=LABEL_WIDTH+3;
function drawGauss(bars,size,body){
  const strip=el('gauss'),top=LABEL_ROW,height=top+body;
  strip.replaceChildren();
  strip.setAttribute('width',size);strip.setAttribute('height',height);
  svg('rect',{class:'off',y:top,width:size,height:body},strip);
  const centre=(half+.5)*track;
  [...bars].sort((a,b)=>b.count-a.count||a.bit-b.bit).forEach((bar,k)=>{
    const x=Math.round(centre+(k%2?-1:1)*Math.ceil(k/2)*GAUSS_STEP);
    const title=glyph(bar.c)+' · бит '+bar.bit+' · детекторов '+bar.count;
    const cell=svg('rect',{class:'on',x:x-LINE/2,y:top,width:LINE,height:PER_DETECTOR*bar.count},strip);
    svg('title',{},cell).textContent=title;
    const letter=svg('text',{class:'letter',x,y:top-3,'text-anchor':'middle'},strip);
    letter.textContent=glyph(bar.c);
    svg('title',{},letter).textContent=title;
  });
}

// ===================================================================== граф: узлы, зажжённые на позиции
// Ответ памяти — с сервера (куски и наборы широких окон в одном виде; узлы наборов — с номерами от 2^29). Зажжённые узлы —
// найденные точно или по близости не ниже TAU_VIEW; вес — сколько окон позиции нашли узел.
// Граф обновляется на месте, без перестройки: у каждого элемента — ключ (узел — номер, связь — её концы, бит — номер, вес —
// символ); при новом ответе у оставшихся элементов меняются только изменившиеся свойства, новые добавляются, пропавшие
// убираются. Пока ответа на новую позицию нет, прежний граф остаётся (бледнее) — без мигания.
const GRAPH={codeY:24,detTop:66,rowStep:30,row:11},TAU_VIEW=0.8;
const detectorName=members=>{const all=members.join(' ');return all.length<=9?all:members[0]+'…';};
const G={init:false};
const mk=(tag,cls)=>{const e=document.createElementNS(svgNS,tag);if(cls)e.setAttribute('class',cls);return e;};
const mkText=cls=>{const e=mk('text',cls);e._tn=document.createTextNode('');e.append(e._tn);return e;};
const setLabel=(e,text)=>{if(e._tn.data!==text)e._tn.data=text;};
function setAttrs(e,attrs){for(const k in attrs){const v=String(attrs[k]);if(e.getAttribute(k)!==v)e.setAttribute(k,v);}}
function setTitle(e,text){
  let t=e._title;
  if(!t){t=document.createElementNS(svgNS,'title');e.prepend(t);e._title=t;}
  if(t.textContent!==text)t.textContent=text;
}
// Элементы по ключам: есть — обновить, нет — создать, лишние — убрать.
function keyed(parent,store,items,keyOf,make,update){
  const seen=new Set();
  for(const item of items){
    const k=keyOf(item);
    let e=store.get(k);
    if(!e){e=make(item);parent.append(e);store.set(k,e);}
    update(e,item);seen.add(k);
  }
  for(const [k,e] of store)if(!seen.has(k)){e.remove();store.delete(k);}
}
function graphInit(){
  const graph=el('graph');
  graph.replaceChildren();
  for(const name of ['static','edges','labels','nodes','bits','status'])G[name]=svg('g',{},graph);
  G.stores={};
  for(const name of ['code','chain','det','times','weight','node','bit','letter'])G.stores[name]=new Map();
  G.statusText=mkText('tier');G.status.append(G.statusText);
  G.codeBox=null;G.staticKey='';G.shown=false;G.init=true;
}
function clearDynamic(){
  for(const name of ['code','chain','det','times','weight','node']){
    const store=G.stores[name];
    for(const e of store.values())e.remove();
    store.clear();
  }
}
function drawGraph(){
  if(!G.init)graphInit();
  const graph=el('graph');
  const answer=view&&view.version===version&&view.pos===selected?view.answer:null;
  const size=stripSize(),scale=size/BITS,full=gutter+size;
  const bitX=b=>gutter+Math.floor(b*scale)+LINE/2;
  const levels=widths.length,bitY=GRAPH.detTop+(levels-1)*GRAPH.rowStep+90;
  const rowY=level=>GRAPH.detTop+(levels-1-level)*GRAPH.rowStep;  // широкие — сверху
  const codeX=cellX(half);
  // Что ждём (ответ ещё не пришёл): подпись рядом с «код».
  setAttrs(G.statusText,{x:codeX+26,y:GRAPH.codeY+4});
  setLabel(G.statusText,n&&!answer?(mem.state==='ready'||mem.state==='none'?'…':'память строится'):'');
  if(n&&!answer&&G.shown){graph.classList.add('stale');return;}  // прежний граф остаётся до ответа
  graph.classList.remove('stale');
  // Рамка: подписи ярусов и слоёв — перерисовываются, только если сменились размеры или слои.
  const letters=[...bitSymbols].map(([bit,c])=>({bit,c,x:bitX(bit)}));
  const letterRows=labelRows(letters,LABEL_WIDTH);
  setAttrs(graph,{width:full,height:bitY+16+letterRows*GRAPH.row});
  const staticKey=size+'|'+gutter+'|'+widths.join(' ');
  if(staticKey!==G.staticKey){
    G.staticKey=staticKey;
    G.static.replaceChildren();
    svg('text',{x:6,y:GRAPH.codeY+4,class:'tier'},G.static).textContent='Код';
    svg('text',{x:6,y:rowY(levels-1)+4,class:'tier'},G.static).textContent='Детекторы';
    svg('text',{x:6,y:bitY+4,class:'tier'},G.static).textContent='Биты';
    for(const [level,w] of widths.entries())svg('text',{x:gutter-8,y:rowY(level)+3,'text-anchor':'end',class:'layer'},G.static).textContent=w;
  }
  let lit=new Map();
  if(n&&answer){
    const info=new Map(answer.nodes.map(x=>[x.id,x]));
    const fired=new Map();
    let exactCount=0,fuzzyCount=0,unknownCount=0;
    [0,1,2].forEach(side=>{
      view.windows.filter(w=>w.live&&w.side===side).forEach((w,k)=>{
        const r=answer.results[side][k];
        if(!r||r.id<0||!info.has(r.id)||(!r.exact&&r.cos<TAU_VIEW)){unknownCount++;return;}
        if(r.exact)exactCount++;else fuzzyCount++;
        let f=fired.get(r.id);
        if(!f)fired.set(r.id,f={count:0,members:[],sides:new Set(),exact:false,cos:0});
        f.count++;f.members.push(w.name);f.sides.add('LCR'[side]);
        if(r.exact)f.exact=true;else f.cos=Math.max(f.cos,r.cos);
      });
    });
    el('search-info').textContent='поиск без таблицы: окон '+(exactCount+fuzzyCount+unknownCount)+' · точно '+exactCount
      +' · по близости '+fuzzyCount+' · незнакомых '+unknownCount+' · проверок '+number(answer.checks);
    const sidesOf=mask=>new Set(['L','C','R'].filter((c,k)=>mask&(1<<k)));
    const centre=codeX,spread=Math.min(320,(full-gutter)/3.2),sideX={L:centre-spread,C:centre,R:centre+spread};
    const shownNodes=new Map();
    for(const x of answer.nodes){
      const f=fired.get(x.id);
      shownNodes.set(x.id,{...x,fired:!!f,fuzzy:!!f&&!f.exact,cos:f?f.cos:0,sides:f?f.sides:sidesOf(x.sides),members:f?f.members:null});
    }
    const lettersText=list=>list.map(c=>glyph(symbols[c])).join(' ');
    const chunkText=node=>node.set?'набор {'+node.letters.map(c=>glyph(symbols[c])).join(' ')+'}'
      :'«'+node.chunk.map(c=>glyph(symbols[c])).join('')+(node.length>node.chunk.length?'…':'')+'»';
    const partsText=node=>node.length===1?'буква':node.parts.map(p=>shownNodes.has(p)?chunkText(shownNodes.get(p)):'#'+p).join(' · ');
    const ownLetters=node=>node.own?node.own:node.letters.length===1?node.letters:[];
    const spots=new Map();
    for(const node of shownNodes.values()){
      node.y=rowY(node.level);
      node.base=[...node.sides].reduce((sum,c)=>sum+sideX[c],0)/node.sides.size;
      const spot=node.y+':'+Math.round(node.base),list=spots.get(spot)||[];
      list.push(node);spots.set(spot,list);
    }
    for(const list of spots.values())list.forEach((node,k)=>{node.x=node.base+(k-(list.length-1)/2)*44;});
    const curve=(x1,y1,x2,y2)=>{const mid=(y1+y2)/2;return 'M'+x1+' '+y1+' C'+x1+' '+mid+' '+x2+' '+mid+' '+x2+' '+y2;};
    const sideMark=node=>node.sides.size===1?[...node.sides][0]:'';
    // Код → зажжённые узлы.
    keyed(G.edges,G.stores.code,[...fired],([id])=>id,()=>mk('path'),(e,[id,f])=>{
      const node=shownNodes.get(id);
      setAttrs(e,{d:curve(codeX,GRAPH.codeY+9,node.x,node.y-9),class:'code-edge'+(f.exact?'':' fuzzy'),'stroke-width':0.6+0.4*f.count});
      setTitle(e,'код → '+f.members.join(' ')+' · вес '+f.count+(f.exact?'':' · найден по близости '+f.cos.toFixed(2)));
    });
    keyed(G.labels,G.stores.times,[...fired].filter(([,f])=>f.count>1),([id])=>id,()=>mkText('times'),(e,[id,f])=>{
      const node=shownNodes.get(id);
      setAttrs(e,{x:node.x,y:node.y-13,'text-anchor':'middle'});setLabel(e,'×'+f.count);
    });
    // Части узлов и буквы узлов → биты.
    const chains=[],dets=[];
    for(const node of shownNodes.values()){
      for(const p of node.parts)if(p>=0&&shownNodes.has(p))chains.push([node,shownNodes.get(p)]);
      for(const c of ownLetters(node))dets.push([node,c]);
    }
    keyed(G.edges,G.stores.chain,chains,([a,b])=>a.id+'>'+b.id,()=>mk('path'),(e,[node,to])=>{
      setAttrs(e,{d:curve(node.x,node.y+8,to.x,to.y-8),class:'chain','data-side':sideMark(node),'stroke-width':1.2});
      setTitle(e,'часть узла: '+lettersText(to.letters));
    });
    keyed(G.edges,G.stores.det,dets,([node,c])=>node.id+':'+c,()=>mk('path'),(e,[node,c])=>{
      const bit=bits[c];
      setAttrs(e,{d:curve(node.x,node.y+8,bitX(bit),bitY-4),class:'det-edge','data-side':sideMark(node)});
      setTitle(e,(node.set?'новая буква ':'буква ')+glyph(symbols[c])+' → бит '+bit);
    });
    // Вес бита — сколько оставшихся детекторов позиции его зажгли.
    for(const [id,f] of fired)for(const c of shownNodes.get(id).letters)lit.set(c,(lit.get(c)||0)+f.count);
    const weights=[...lit].map(([c,weight])=>({c,weight,x:bitX(bits[c])}));
    labelRows(weights,LABEL_WIDTH+2);
    keyed(G.labels,G.stores.weight,weights,w=>w.c,()=>mkText('weight'),(e,w)=>{
      setAttrs(e,{x:w.x,y:bitY-9-w.row*GRAPH.row,'text-anchor':'middle'});setLabel(e,String(w.weight));
    });
    // Узлы.
    keyed(G.nodes,G.stores.node,[...shownNodes.values()],x=>x.id,()=>{
      const g=mk('g');g._rect=mk('rect','det-box');g._label=mkText('det-label');g.append(g._rect,g._label);return g;
    },(g,node)=>{
      const name=(node.members?detectorName(node.members):[...node.sides].join('')+' ·'+node.length)+(node.fuzzy?' ≈'+node.cos.toFixed(2):'');
      const boxWidth=Math.max(22,name.length*6+8);
      setAttrs(g,{'data-side':sideMark(node),class:node.fired?(node.fuzzy?'fuzzy':''):'ghost'});
      setTitle(g,(node.members?node.members.join(' '):'не зажжён на позиции')+' · зажжён на '+number(node.used)
        +' местах текста · кусок '+chunkText(node)+' · части: '+partsText(node));
      setAttrs(g._rect,{x:node.x-boxWidth/2,y:node.y-8,width:boxWidth,height:16,rx:8});
      setAttrs(g._label,{x:node.x,y:node.y+4,'text-anchor':'middle'});setLabel(g._label,name);
    });
    G.shown=true;
  }else{
    clearDynamic();
    G.shown=false;
    if(!n)el('search-info').textContent='';
  }
  // «Код» позиции.
  if(n){
    if(!G.codeBox){
      G.codeBox=mk('g');G.codeBox._rect=mk('rect','code-box');G.codeBox._label=mkText('node-label');
      G.codeBox.append(G.codeBox._rect,G.codeBox._label);G.nodes.append(G.codeBox);
    }
    setTitle(G.codeBox,'код позиции '+(selected+1)+' «'+glyph(chars[selected])+'» — не хранится: это узлы, зажжённые на позиции');
    setAttrs(G.codeBox._rect,{x:codeX-18,y:GRAPH.codeY-8,width:36,height:16,rx:3});
    setAttrs(G.codeBox._label,{x:codeX,y:GRAPH.codeY+4,'text-anchor':'middle'});setLabel(G.codeBox._label,'код');
  }else if(G.codeBox){G.codeBox.remove();G.codeBox=null;}
  // Узлы-биты: все BITS; биты символов — крупнее, биты зажжённых узлов — тёмные; под ними — символы.
  const litBits=new Set([...lit.keys()].map(c=>bits[c]));
  keyed(G.bits,G.stores.bit,Array.from({length:BITS},(_,b)=>b),b=>b,()=>mk('circle'),(e,bit)=>{
    const used=bitSymbols.has(bit);
    setAttrs(e,{cx:bitX(bit),cy:bitY,r:used?3:1.2,class:'bit'+(used?' used':'')+(litBits.has(bit)?' lit':'')});
    setTitle(e,'бит '+bit+(used?' · '+glyph(bitSymbols.get(bit)):''));
  });
  keyed(G.bits,G.stores.letter,letters,l=>l.bit,()=>mkText('letter'),(e,l)=>{
    setAttrs(e,{x:l.x,y:bitY+16+l.row*GRAPH.row,'text-anchor':'middle'});setLabel(e,glyph(l.c));
  });
}

// ===================================================================== управление
positions.addEventListener('click',event=>{
  const cell=event.target.closest('.position-cell');
  if(!cell||event.target.closest('.pos')||!n)return;
  const k=Number(cell.dataset.k);
  const boundary=k<0?0:k>=n?n:event.clientX>cell.getBoundingClientRect().left+track/2?k+1:k;
  select(Math.max(0,Math.min(n-1,k)));
  input.focus({preventScroll:true});
  input.setSelectionRange(offsets[boundary],offsets[boundary]);
  showCaret();
});
input.addEventListener('input',()=>{
  if(!pendingFrame)pendingFrame=requestAnimationFrame(()=>{pendingFrame=0;rebuild(true);});
});
input.addEventListener('click',showCaret);
input.addEventListener('select',showCaret);
input.addEventListener('focus',showCaret);
input.addEventListener('keydown',event=>{
  if(!['ArrowLeft','ArrowRight'].includes(event.key)||event.ctrlKey||event.metaKey||event.altKey||event.isComposing)return;
  if(offsets[n]!==input.value.length)return;
  event.preventDefault();
  const start=input.selectionStart,end=input.selectionEnd,backward=input.selectionDirection==='backward';
  const moveLeft=event.key==='ArrowLeft';
  const edge=boundaryAt(backward?start:end);
  const next=offsets[Math.max(0,Math.min(n,edge+(moveLeft?-1:1)))];
  const target=(!event.shiftKey&&start!==end)?(moveLeft?start:end):next;
  if(event.shiftKey){
    const anchor=backward?end:start;
    input.setSelectionRange(Math.min(anchor,target),Math.max(anchor,target),target<anchor?'backward':'forward');
  }else input.setSelectionRange(target,target);
  if(n){selected=Math.max(0,Math.min(n-1,boundaryAt(target)-1));active=-1;update();}
});
// Слои: «Авто» — ширины выбирает сервер по длине текста; вручную — нечётные через пробел (сервер проверит и ответит).
let manualLayers='1 3 5 9 17';
autoLayers.addEventListener('change',()=>{
  layerInput.readOnly=autoLayers.checked;
  if(autoLayers.checked){layerInput.setAttribute('aria-invalid','false');el('layer-error').textContent='';}
  else layerInput.value=manualLayers;
  sendText(input.value);
});
let layerTimer=0;
layerInput.addEventListener('input',()=>{
  if(autoLayers.checked)return;
  manualLayers=layerInput.value;
  clearTimeout(layerTimer);
  layerTimer=setTimeout(()=>sendText(input.value),300);
});
// Порог k: целое от 2; пересчёт — после паузы в наборе.
let pruneTimer=0;
pruneInput.addEventListener('input',()=>{
  const ok=/^\s*\d+\s*$/.test(pruneInput.value)&&Number(pruneInput.value)>=2;
  pruneInput.setAttribute('aria-invalid',String(!ok));
  clearTimeout(pruneTimer);
  if(ok&&n)pruneTimer=setTimeout(()=>sendText(input.value),300);
});
// Текст из файла: сервер приводит его к строчным буквам, пробелы и переводы строк подряд — один пробел.
fileInput.addEventListener('change',()=>{
  const file=fileInput.files[0];
  if(!file)return;
  el('memory-info').textContent='читаю '+file.name+'…';
  const reader=new FileReader();
  reader.onload=()=>{selected=0;fileInput.value='';sendText(reader.result,true);};
  reader.readAsText(file,'utf-8');
});
// Текст по умолчанию — рассказ «Часовщик с Липовой улицы» (texts/rasskaz.txt): он уже в поле, приведённый, как текст из
// файла. Другой текст — кнопкой «текст из файла» (например, data/text/browser/warandpeace.txt).
setChars(input.value);
layout();update();sendText(input.value);
let lastWidth=viewport.clientWidth,lastHeight=window.innerHeight;
function resize(){
  if(lastWidth===viewport.clientWidth&&lastHeight===window.innerHeight)return;
  lastWidth=viewport.clientWidth;lastHeight=window.innerHeight;
  layout();
  view=null;update();
}
new ResizeObserver(resize).observe(viewport);
window.addEventListener('resize',resize);
