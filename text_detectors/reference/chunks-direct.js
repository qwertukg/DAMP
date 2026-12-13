function workerMain(){
  'use strict';
  // Прямой код памяти кусков версии 25 — эталон для сверки быстрого кода страницы 26 (tools/detectors_encoding_check.js,
  // раздел «куски = прямой код»). Тот же, что поток страницы 25 (сверено побитно), только TAU, NEAR и keepClasses приходят
  // в сообщении build, а dump отдаёт классы окон обучения. Устройство — docs/DETECTORS_ENCODING.md, «Объединение похожих
  // кусков — версия 25».
  //
  // Как в версии 24: узел слоя t — по порядку окна L слоя t − 1 (слой 0 — буквы), при «Авто» две части: L9(i) = L5(i − 4) ·
  // L5(i); узел хранит части и длину; used — сколько раз встречен (каждое место один раз); чистка k; память по слоям снизу
  // вверх; окно, обрезанное краем текста, — не детектор.
  // Новое: у каждого окна L — класс, узел, которым его видит следующий слой. Окно, чьи части (их классы) дают оставшийся
  // узел, — этот узел; иначе — ближайший узел своего слоя: кандидаты — узлы с той же первой или той же последней частью
  // (самые частые первыми, не больше NEAR с каждой стороны), близость — доля букв на своих местах, часть с тем же классом —
  // целиком совпавшая; не ниже TAU — класс окна, иначе класса нет. Следующий слой считает пары классов, а не точные куски:
  // похожие куски (опечатка, другое окончание) дают ту же пару, она повторяется — узел появляется и на средних слоях.
  // Поиск без таблицы повторяет обучение на куске текста вокруг позиции: классы окон L снизу вверх по тем же правилам.
  function hash32(key){
    let v=2166136261;
    for(const ch of key)v=Math.imul(v^ch.codePointAt(0),16777619)>>>0;
    v=Math.imul(v^(v>>>16),0x7FEB352D)>>>0;
    v=Math.imul(v^(v>>>15),0x846CA68B)>>>0;
    return (v^(v>>>16))>>>0;
  }
  const mix=(a,b)=>{let h=(Math.imul(a,0x9E3779B1)^Math.imul(b,0x85EBCA77))>>>0;return (h^(h>>>15))>>>0;};
  let TAU=0.8,NEAR=64;const BUDGET=200000,LOAD=0.7,TWO32=4294967296;
  let text=null,n=0,A=0,L=0,wL=null,sizeL=null,version=0,k=2;
  // Узлы: 0 … A − 1 — буквы (номер узла = номер символа), дальше — куски: длина, сколько раз встречен, слой (−1 — буква),
  // части в общем пуле (начало, число).
  let N=0,cap=0,len=null,used=null,tier=null,pOff=null,pCnt=null,pool=null,poolLen=0;
  // Целые по первой части (строка упорядочена по второй части, длине и остальным частям) и по последней части.
  let firstOff=null,firstAdj=null,lastOff=null,lastAdj=null;
  let reach=1,maxTier=-1,perTier=[],candidatesTotal=0,keptRows=null,keepClasses=false;  // keptRows — классы окон обучения (для тестов)

  function allocate(c){
    const grow=(old,Type)=>{const x=new Type(c);if(old)x.set(old.subarray(0,Math.min(old.length,c)));return x;};
    len=grow(len,Int32Array);used=grow(used,Int32Array);tier=grow(tier,Int8Array);pOff=grow(pOff,Int32Array);pCnt=grow(pCnt,Uint16Array);cap=c;
  }
  function poolPut(src,m){
    if(poolLen+m>pool.length){const p=new Int32Array(Math.max(pool.length*2,poolLen+m));p.set(pool.subarray(0,poolLen));pool=p;}
    const o=poolLen;for(let j=0;j<m;j++)pool[o+j]=src[j];poolLen+=m;return o;
  }
  // ---------------------------------------------------------------- общее для обучения и поиска
  // Классы окон: rows[0] — буквы, rows[t + 1] — классы окон L слоя t по месту их конца (обучение — весь текст, поиск — кусок
  // вокруг позиции); txt — символы того же текста.
  // Классы частей окна [s, e) слоя t: окна L слоя t − 1 (у слоя 0 — буквы) → buf; −1 — класса нет.
  function partsOf(rows,t,s,e,buf){
    const sz=t===0?1:sizeL[t-1],row=rows[t];
    let m=0;
    for(let p=s+sz-1;;p=Math.min(p+sz,e-1)){
      const id=row[p];
      if(id<0)return -1;
      buf[m++]=id;
      if(p>=e-1)break;
    }
    return m;
  }
  // Близость узла x к куску [s, e): доля букв на своих местах; часть, чей класс в тексте — та же часть узла, совпала
  // целиком. Не меньше need — иначе 0 (дальше не считается). simCount — число шагов (не больше BUDGET на поиск).
  let simCount=0;
  function simTo(x,s,e,need,rows,txt){
    if(++simCount>BUDGET)return 0;
    if(x<A)return txt[s]===x?1:0;
    const tx=tier[x],ln=e-s;
    if(ln===sizeL[tx]&&rows[tx+1][e-1]===x)return 1;
    const sz=tx===0?1:sizeL[tx-1],pc=pCnt[x],total=pc*sz;
    let score=0;
    for(let j=0;j<pc;j++){
      const st=s+Math.min(j*sz,ln-sz),needHere=(need*total-score-(pc-j-1)*sz)/sz;
      const v=simTo(pool[pOff[x]+j],st,st+sz,needHere,rows,txt);
      if(v<needHere-1e-12)return 0;
      score+=v*sz;
    }
    return score/total;
  }
  // Ближайший узел длины ln к куску [s, e) слоя t → near = [узел или −1, близость, проверок].
  const near=[-1,0,0];
  let stampArr=new Int32Array(0),stampNow=0;
  function nearest(t,s,e,ln,rows,txt){
    const sz=t===0?1:sizeL[t-1],a=rows[t][s+sz-1],b=rows[t][e-1];
    if(stampArr.length<N)stampArr=new Int32Array(Math.max(N,stampArr.length*2));
    stampNow++;simCount=0;
    let best=-1,bestSim=0,checks=0;
    for(let side=0;side<2;side++){
      const key=side===0?a:b;
      if(key<0)continue;
      const off=side===0?nfOff:nlOff,adj=side===0?nfAdj:nlAdj;
      for(let i=off[key],c=0;i<off[key+1]&&c<NEAR;i++,c++){
        const x=adj[i];
        if(len[x]!==ln||stampArr[x]===stampNow)continue;
        stampArr[x]=stampNow;checks++;
        const v=simTo(x,s,e,bestSim>TAU?bestSim:TAU,rows,txt);
        if(v>bestSim){bestSim=v;best=x;}
      }
    }
    near[0]=bestSim>=TAU?best:-1;near[1]=bestSim;near[2]=checks+simCount;
    return near;
  }
  // ---------------------------------------------------------------- обучение по слоям
  function build(){
    pool=new Int32Array(1<<16);poolLen=0;len=used=tier=pOff=pCnt=null;
    allocate(Math.max(4096,2*A));
    for(let c=0;c<A;c++){len[c]=1;used[c]=0;tier[c]=-1;pOff[c]=0;pCnt[c]=0;}
    N=A;
    for(let i=0;i<n;i++)used[text[i]]++;
    const letterRow=new Int32Array(n);
    for(let i=0;i<n;i++)letterRow[i]=used[text[i]]>=k?text[i]:-1;
    const rows=[letterRow];  // rows[t + 1][p] — класс окна L слоя t, кончающегося в p
    perTier=[];maxTier=-1;reach=1;candidatesTotal=0;
    let pbuf=new Int32Array(64);
    for(let t=0;t<L;t++){
      postMessage({type:'progress',version,stage:'слой '+(t+1)+': счёт',done:t/L});
      const sz=t===0?1:sizeL[t-1],lenL=sizeL[t],lenC=wL[t];
      if(Math.ceil(lenL/sz)+1>pbuf.length)pbuf=new Int32Array(Math.ceil(lenL/sz)+8);
      // Кандидаты слоя: длина, части (пул кандидатов), сколько раз встречен; таблица открытой адресации с отпечатком.
      let cc=0,ccap=1<<16,cLen=new Int32Array(ccap),cOff=new Int32Array(ccap),cN=new Uint16Array(ccap),cCnt=new Int32Array(ccap);
      let cPool=new Int32Array(1<<17),cPoolLen=0;
      let tcap=1<<17,tscale=tcap/TWO32,tId=new Int32Array(tcap).fill(-1),tFp=new Uint16Array(tcap);
      let hA=0,hFp=0;
      const hashOf=(ln,src,o,m)=>{let a=mix(ln,0x2545F491),b=mix(ln^0x5BD1E995,0x27D4EB2F);for(let j=0;j<m;j++){a=mix(a,src[o+j]);b=mix(b^0x68E31DA4,src[o+j]);}hA=a>>>0;hFp=b&0xFFFF;};
      function rehash(){
        tcap*=2;tscale=tcap/TWO32;tId=new Int32Array(tcap).fill(-1);tFp=new Uint16Array(tcap);
        for(let x=0;x<cc;x++){hashOf(cLen[x],cPool,cOff[x],cN[x]);let h=(hA*tscale)|0;while(tId[h]>=0)if(++h===tcap)h=0;tId[h]=x;tFp[h]=hFp;}
      }
      function candidate(s,e){
        const m=partsOf(rows,t,s,e,pbuf);
        if(m<0)return -1;
        const ln=e-s;
        hashOf(ln,pbuf,0,m);
        const fp=hFp;
        let h=(hA*tscale)|0;
        for(;;){
          const x=tId[h];
          if(x<0)break;
          if(tFp[h]===fp&&cLen[x]===ln&&cN[x]===m){
            let same=true;
            for(let j=0,o=cOff[x];j<m;j++)if(cPool[o+j]!==pbuf[j]){same=false;break;}
            if(same)return x;
          }
          if(++h===tcap)h=0;
        }
        if(cc===ccap){
          ccap*=2;
          const g=(old,Type)=>{const y=new Type(ccap);y.set(old);return y;};
          cLen=g(cLen,Int32Array);cOff=g(cOff,Int32Array);cN=g(cN,Uint16Array);cCnt=g(cCnt,Int32Array);
        }
        if(cPoolLen+m>cPool.length){const y=new Int32Array(cPool.length*2+m);y.set(cPool.subarray(0,cPoolLen));cPool=y;}
        const x=cc++;
        cLen[x]=ln;cOff[x]=cPoolLen;cN[x]=m;cCnt[x]=0;
        for(let j=0;j<m;j++)cPool[cPoolLen++]=pbuf[j];
        tId[h]=x;tFp[h]=fp;
        if(cc>LOAD*tcap)rehash();
        return x;
      }
      const candL=new Int32Array(n).fill(-1);
      for(let p=lenL-1;p<n;p++){const x=candidate(p-lenL+1,p+1);if(x>=0){cCnt[x]++;candL[p]=x;}}
      if(lenC>=2){
        const h=(lenC-1)>>1;
        for(let c=h;c+h<n;c++){const x=candidate(c-h,c+h+1);if(x>=0)cCnt[x]++;}
      }
      tId=tFp=null;
      const keptId=new Int32Array(cc).fill(-1);
      const tierStart=N;
      let keptL=0,keptC=0;
      for(let x=0;x<cc;x++){
        if(cCnt[x]<k)continue;
        if(N===cap)allocate(cap*2);
        const id=N++;
        len[id]=cLen[x];used[id]=cCnt[x];tier[id]=t;pCnt[id]=cN[x];pOff[id]=poolPut(cPool.subarray(cOff[x],cOff[x]+cN[x]),cN[x]);
        keptId[x]=id;
        if(cLen[x]===lenL)keptL++;else keptC++;
      }
      candidatesTotal+=cc;
      if(keptL+keptC>0){maxTier=t;reach=Math.max(reach,keptL?lenL:0,keptC?lenC:0);}
      const stats={t,width:wL[t],candidates:cc,keptL,keptC,exactL:0,nearL:0,noneL:0};
      perTier.push(stats);
      if(!keptL)break;  // нет окон L — частей для следующего слоя нет
      // Классы окон L слоя: оставшийся узел своих частей или ближайший узел слоя. Кандидаты — узлы этого слоя (только они —
      // целые у частей слоя ниже), поэтому индекс строится по ним одним.
      nearIndexes(tierStart);
      const cur=new Int32Array(n).fill(-1);
      rows.push(cur);
      for(let p=lenL-1;p<n;p++){
        if((p&65535)===0)postMessage({type:'progress',version,stage:'слой '+(t+1)+': классы',done:(t+p/n)/L});
        const x=candL[p];
        if(x>=0&&keptId[x]>=0){cur[p]=keptId[x];stats.exactL++;continue;}
        const r=nearest(t,p-lenL+1,p+1,lenL,rows,text);
        cur[p]=r[0];
        if(r[0]>=0)stats.nearL++;else stats.noneL++;
      }
      stats.noneL+=Math.min(n,lenL-1);  // окна у начала текста обрезаны — не детекторы
    }
    len=len.slice(0,N);used=used.slice(0,N);tier=tier.slice(0,N);pOff=pOff.slice(0,N);pCnt=pCnt.slice(0,N);pool=pool.slice(0,poolLen);cap=N;
    nearIndexes(A);exactIndex();
    keptRows=keepClasses?rows:null;
  }
  // Целые по первой части и по последней части — самые частые первыми (кандидаты ближайшего).
  let nfOff=new Int32Array(1),nfAdj=new Int32Array(0),nlOff=new Int32Array(1),nlAdj=new Int32Array(0);
  // Узлы from … N − 1 (при обучении — узлы нового слоя, в конце — все).
  function nearIndexes(from){
    nfOff=new Int32Array(N+1);nlOff=new Int32Array(N+1);
    for(let x=from;x<N;x++){nfOff[pool[pOff[x]]+1]++;nlOff[pool[pOff[x]+pCnt[x]-1]+1]++;}
    for(let x=0;x<N;x++){nfOff[x+1]+=nfOff[x];nlOff[x+1]+=nlOff[x];}
    nfAdj=new Int32Array(nfOff[N]);nlAdj=new Int32Array(nlOff[N]);
    const f1=nfOff.slice(0,N),f2=nlOff.slice(0,N);
    for(let x=from;x<N;x++){nfAdj[f1[pool[pOff[x]]]++]=x;nlAdj[f2[pool[pOff[x]+pCnt[x]-1]]++]=x;}
    const byUse=(a,b)=>used[b]-used[a]||a-b;
    for(let x=0;x<N;x++){
      if(nfOff[x+1]-nfOff[x]>1)nfAdj.subarray(nfOff[x],nfOff[x+1]).sort(byUse);
      if(nlOff[x+1]-nlOff[x]>1)nlAdj.subarray(nlOff[x],nlOff[x+1]).sort(byUse);
    }
  }
  // Целые по первой части, упорядоченные по второй части, длине и остальным частям (точный поиск узла по частям).
  const second=x=>pool[pOff[x]+1];
  function byRest(a,b){
    const d=second(a)-second(b);if(d)return d;
    if(len[a]!==len[b])return len[a]-len[b];
    if(pCnt[a]!==pCnt[b])return pCnt[a]-pCnt[b];
    for(let j=2;j<pCnt[a];j++){const e=pool[pOff[a]+j]-pool[pOff[b]+j];if(e)return e;}
    return 0;
  }
  function exactIndex(){
    firstOff=nfOff;firstAdj=nfAdj.slice();  // смещения те же, что у индекса ближайших (он построен по всем узлам)
    for(let x=0;x<N;x++)if(firstOff[x+1]-firstOff[x]>1)firstAdj.subarray(firstOff[x],firstOff[x+1]).sort(byRest);
  }
  // Узел куска длины ln из частей q[0 … m) — двоичным поиском в целых первой части; −1 — нет.
  function find(q,m,ln){
    const f=q[0];
    if(f<0||f>=N||m<2)return -1;
    let lo=firstOff[f],hi=firstOff[f+1];
    while(lo<hi){const mid=(lo+hi)>>1;if(second(firstAdj[mid])<q[1])lo=mid+1;else hi=mid;}
    for(let e=lo;e<firstOff[f+1];e++){
      const x=firstAdj[e];
      if(second(x)!==q[1])break;
      if(len[x]!==ln||pCnt[x]!==m)continue;
      let same=true;
      for(let j=2;j<m;j++)if(pool[pOff[x]+j]!==q[j]){same=false;break;}
      if(same)return x;
    }
    return -1;
  }
  function tierOfLen(ln){let u=-1;for(let x=0;x<L&&sizeL[x]<ln;x++)u=x;return u+1;}
  // ---------------------------------------------------------------- поиск
  // query {version, req, ctx (номера символов куска текста, −1 — символ не из обучения), offset (место ctx в тексте),
  // sides: по сторонам окна [начало, конец) снизу вверх} → answer. Классы окон L куска — как при обучении (снизу вверх:
  // узел частей или ближайший); окно позиции — его класс (точно — по частям, иначе по близости); окно C — так же.
  function query(msg){
    const ctx=msg.ctx,m=ctx.length,off=msg.offset;
    const letters=new Int32Array(m);
    for(let q=0;q<m;q++){const c=ctx[q];letters[q]=c>=0&&c<A&&used[c]>=k?c:-1;}
    const rows=[letters],sims=[];
    const buf=new Int32Array(4096);
    let checksTotal=0;
    for(let t=0;t<=maxTier;t++){
      const ln=sizeL[t],row=new Int32Array(m).fill(-1),sim=new Float32Array(m);
      rows.push(row);sims.push(sim);
      for(let q=ln-1;q<m;q++){
        const c=partsOf(rows,t,q-ln+1,q+1,buf);
        const id=c>=0?find(buf,c,ln):-1;
        if(id>=0){row[q]=id;sim[q]=1;checksTotal++;continue;}
        const r=nearest(t,q-ln+1,q+1,ln,rows,ctx);
        row[q]=r[0];sim[q]=r[1];checksTotal+=r[2];
      }
    }
    const results=msg.sides.map(list=>list.map(([s0,e0])=>{
      const s=s0-off,e=e0-off,ln=e0-s0;
      if(s<0||e>m||ln>reach)return {id:-1,cos:0,exact:false,checks:0};
      if(ln===1){const id=letters[s];return id>=0?{id,cos:1,exact:true,checks:1}:{id:-1,cos:0,exact:false,checks:1};}
      const t=tierOfLen(ln);
      if(t>maxTier)return {id:-1,cos:0,exact:false,checks:0};
      if(ln===sizeL[t]){const id=rows[t+1][e-1],v=sims[t][e-1];return {id,cos:v,exact:id>=0&&v===1,checks:1};}
      const c=partsOf(rows,t,s,e,buf);
      const id=c>=0?find(buf,c,ln):-1;
      if(id>=0)return {id,cos:1,exact:true,checks:1};
      const r=nearest(t,s,e,ln,rows,ctx);
      checksTotal+=r[2];
      return {id:r[0],cos:r[1],exact:false,checks:r[2]};
    }));
    // Для рисунка: найденные узлы и их части (один шаг вниз).
    const shown=new Map(),lettersMemo=new Map();
    const lettersOf=x=>{
      if(x<A)return [x];
      let v=lettersMemo.get(x);if(v)return v;
      const set=new Set();for(let j=0;j<pCnt[x];j++)for(const c of lettersOf(pool[pOff[x]+j]))set.add(c);
      v=[...set].sort((a,b)=>a-b);lettersMemo.set(x,v);return v;
    };
    const info=x=>({id:x,used:used[x],kept:true,level:Math.max(0,tier[x]),sides:x<A?2:(len[x]===sizeL[tier[x]]?5:2),
      letters:lettersOf(x),parts:x<A?[]:Array.from(pool.subarray(pOff[x],pOff[x]+pCnt[x])),chunk:textOf(x,80),length:len[x]});
    for(const list of results)for(const r of list)if(r.id>=0&&(r.exact||r.cos>=TAU)&&!shown.has(r.id))shown.set(r.id,info(r.id));
    for(const x of [...shown.values()])for(const p of x.parts)if(!shown.has(p))shown.set(p,info(p));
    postMessage({type:'answer',version,req:msg.req,results,nodes:[...shown.values()],checks:checksTotal});
  }
  // Кусок узла по буквам (первые limit): часть j начинается в min(j · длина части, длина − длина части).
  function textOf(x,limit){
    const out=[];
    (function fill(y,base){
      if(base>=limit)return;
      if(y<A){out[base]=y;return;}
      const sz=tier[y]===0?1:sizeL[tier[y]-1];
      for(let j=0;j<pCnt[y];j++)fill(pool[pOff[y]+j],base+Math.min(j*sz,len[y]-sz));
    })(x,0);
    return out.slice(0,Math.min(limit,len[x]));
  }
  // ---------------------------------------------------------------- сообщения
  // build {version, k, text, symbols, ranges} → progress…, built; query → answer; dump → dump (для тестов).
  onmessage=({data:msg})=>{
    if(msg.type==='build'){
      version=msg.version;k=msg.k;text=msg.text;n=text.length;A=msg.symbols.length;
      L=msg.ranges.length/3;wL=Int32Array.from({length:L},(_,u)=>-msg.ranges[u][0]);sizeL=Int32Array.from(wL,w=>w+1);
      if(msg.tau!==undefined)TAU=msg.tau;
      if(msg.near!==undefined)NEAR=msg.near;
      keepClasses=!!msg.keepClasses;
      build();
      text=null;
      let links=0,partLetters=0,nodes=0,letterNodes=0;
      for(let x=0;x<N;x++){
        if(x<A){if(used[x]>=k)letterNodes++;continue;}
        nodes++;links+=pCnt[x];if(tier[x]===0)partLetters+=pCnt[x];
      }
      postMessage({type:'built',version,k,nodes,letterNodes,candidates:candidatesTotal,forgotten:candidatesTotal-nodes,links,partLetters,
        reach,maxTier,perTier,learned:false});
    }else if(msg.type==='query'){
      query(msg);
    }else if(msg.type==='dump'){
      postMessage({type:'dump',N,A,k,len,used,tier,pOff,pCnt,pool,reach,maxTier,classes:keptRows});
    }
  };
}
