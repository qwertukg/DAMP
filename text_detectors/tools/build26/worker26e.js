function workerMain(){
  'use strict';
  // Фоновый поток (версия 25, быстрая и компактная сборка: результат побитно тот же): память — куски текста с порядком, похожие куски объединяются по слоям. Устройство —
  // docs/DETECTORS_ENCODING.md, «Объединение похожих кусков (версия 25)».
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
  let TAU=0.75,NEAR=32;const BUDGET=200000,LOAD=0.7,TWO32=4294967296;  // TAU и NEAR — по умолчанию; build принимает tau и near
  let text=null,n=0,A=0,L=0,wL=null,sizeL=null,version=0,k=2;
  // Части куска лежат в P с шагом S (наибольшее число частей куска): P[S·x + j]. Число частей — из слоя и признака C
  // (M — у кусков L, MC — у кусков C: окно длины ln делится на части размера sz, последняя прижата к концу; у лестницы
  // «Авто» везде две части, S = 2 — быстрый путь). Длина и слой — из одного байта T: слой, плюс 64 у «средних» (C) окон.
  // Смещение в пуле и число частей собираются при dump.
  // Узлы: 0 … A − 1 — буквы (номер узла = номер символа), дальше — куски.
  let N=0,cap=0,used=null,T=null,P=null;
  // Размеры по слоям: CS — размер части, LENC — длина куска C, O1 — сдвиг второй части в куске L.
  let CS=null,LENC=null,O1=null,M=null,MC=null,S=2,fast=true;
  // Целые по первой части и по последней части (самые частые первыми): элемент — узел * 2 + 1 у C-кусков. Смещения — от nfLo.
  let nfLo=0,nfSpan=0,nlLo=0,nlSpan=0,nfOff=new Int32Array(1),nfAdj=new Int32Array(0),nlOff=new Int32Array(1),nlAdj=new Int32Array(0);
  let firstAdj=null;
  let reach=1,maxTier=-1,perTier=[],candidatesTotal=0,keptRows=null,keepClasses=false;  // keptRows — классы окон обучения (для тестов)

  function allocate(c){
    const grow=(old,Type,m)=>{const x=new Type(c*m);if(old)x.set(old.subarray(0,Math.min(old.length,c*m)));return x;};
    used=grow(used,Int32Array,1);T=grow(T,Int8Array,1);P=grow(P,Int32Array,S);cap=c;
  }
  const lenOf=x=>x<A?1:(T[x]>=64?LENC[T[x]-64]:sizeL[T[x]]);
  const tierOf=x=>x<A?-1:(T[x]&63);
  const mOf=x=>T[x]>=64?MC[T[x]-64]:M[T[x]];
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
  // Верхний узел — слоя t, куски C и L; части (классы окон L ниже) — innerSim.
  let simCount=0,R=null,TX=null;
  function innerSim(x,s,need){
    if(++simCount>BUDGET)return 0;
    if(x<A)return TX[s]===x?1:0;
    const tx=T[x];
    if(R[tx+1][s+sizeL[tx]-1]===x)return 1;
    const sz=CS[tx],total=2*sz;
    const nh0=(need*total-sz)/sz;
    const v0=innerSim(P[2*x],s,nh0);
    if(v0<nh0-1e-12)return 0;
    const score=v0*sz;
    const nh1=(need*total-score)/sz;
    const v1=innerSim(P[2*x+1],s+O1[tx],nh1);
    if(v1<nh1-1e-12)return 0;
    return (score+v1*sz)/total;
  }
  // Общий случай (у куска m частей): те же вычисления, части — P[S·x + j].
  function innerSimG(x,s,need){
    if(++simCount>BUDGET)return 0;
    if(x<A)return TX[s]===x?1:0;
    const tx=T[x];
    const ln=sizeL[tx];
    if(R[tx+1][s+ln-1]===x)return 1;
    const sz=CS[tx],m=M[tx],total=m*sz;
    let score=0;
    for(let j=0;j<m;j++){
      const nh=(need*total-score-(m-j-1)*sz)/sz;
      const v=innerSimG(P[S*x+j],s+Math.min(j*sz,ln-sz),nh);
      if(v<nh-1e-12)return 0;
      score+=v*sz;
    }
    return score/total;
  }
  function topSimG(x,isC,t,s,e,need){
    if(++simCount>BUDGET)return 0;
    if(isC===0&&R[t+1][e-1]===x)return 1;
    const sz=CS[t],m=isC?MC[t]:M[t],total=m*sz,ln=e-s;
    let score=0;
    for(let j=0;j<m;j++){
      const nh=(need*total-score-(m-j-1)*sz)/sz;
      const v=innerSimG(P[S*x+j],s+Math.min(j*sz,ln-sz),nh);
      if(v<nh-1e-12)return 0;
      score+=v*sz;
    }
    return score/total;
  }
  function topSim(x,isC,t,s,e,need){
    if(++simCount>BUDGET)return 0;
    if(isC===0&&R[t+1][e-1]===x)return 1;
    const sz=CS[t],total=2*sz,ln=e-s;
    const nh0=(need*total-sz)/sz;
    const v0=innerSim(P[2*x],s,nh0);
    if(v0<nh0-1e-12)return 0;
    const score=v0*sz;
    const nh1=(need*total-score)/sz;
    const v1=innerSim(P[2*x+1],s+Math.min(sz,ln-sz),nh1);
    if(v1<nh1-1e-12)return 0;
    return (score+v1*sz)/total;
  }
  // Ближайший узел длины ln к куску [s, e) слоя t → near = [узел или −1, близость, проверок].
  const near=[-1,0,0];let vis=new Int32Array(NEAR);
  function nearest(t,s,e,ln,rows,txt){
    const sz=CS[t],a=rows[t][s+sz-1],b=rows[t][e-1];
    R=rows;TX=txt;simCount=0;
    const want=ln===sizeL[t]?0:(ln===LENC[t]?1:-1);
    let best=-1,bestSim=0,checks=0,nv=0;
    if(want>=0){
      for(let side=0;side<2;side++){
        const key=side===0?a:b;
        if(key<0)continue;
        const kk=key-(side===0?nfLo:nlLo);
        if(kk<0||kk>=(side===0?nfSpan:nlSpan))continue;
        const off=side===0?nfOff:nlOff,adj=side===0?nfAdj:nlAdj;
        const i1=Math.min(off[kk+1],off[kk]+NEAR);
        for(let i=off[kk];i<i1;i++){
          const ev=adj[i];
          if((ev&1)!==want)continue;
          const x=ev>>1;
          if(side===0)vis[nv++]=x;
          else if(P[S*x]===a){let d=false;for(let q=0;q<nv;q++)if(vis[q]===x){d=true;break;}if(d)continue;}
          checks++;
          const v=fast?topSim(x,want,t,s,e,bestSim>TAU?bestSim:TAU):topSimG(x,want,t,s,e,bestSim>TAU?bestSim:TAU);
          if(v>bestSim){bestSim=v;best=x;}
        }
      }
    }
    near[0]=bestSim>=TAU?best:-1;near[1]=bestSim;near[2]=checks+simCount;
    return near;
  }
  // ---------------------------------------------------------------- обучение по слоям
  function build(){
    CS=new Int32Array(L);LENC=new Int32Array(L);O1=new Int32Array(L);M=new Int32Array(L);MC=new Int32Array(L);S=2;
    for(let t=0;t<L;t++){
      const sz=t===0?1:sizeL[t-1],lenC=wL[t];
      CS[t]=sz;LENC[t]=lenC>=2?2*((lenC-1)>>1)+1:-2;O1[t]=Math.min(sz,sizeL[t]-sz);
      if(!(sizeL[t]>sz)||(lenC>=2&&!(LENC[t]>sz)))throw new Error('слой '+t+': окно не шире части');
      M[t]=Math.ceil(sizeL[t]/sz);MC[t]=lenC>=2?Math.ceil(LENC[t]/sz):0;
      S=Math.max(S,M[t],MC[t]);
    }
    fast=S===2;
    used=T=P=null;
    allocate(Math.max(4096,2*A));
    for(let c=0;c<A;c++){used[c]=0;T[c]=-1;}
    N=A;
    for(let i=0;i<n;i++)used[text[i]]++;
    const letterRow=new Int32Array(n);
    for(let i=0;i<n;i++)letterRow[i]=used[text[i]]>=k?text[i]:-1;
    const rows=[letterRow];  // rows[t + 1][p] — класс окна L слоя t, кончающегося в p
    perTier=[];maxTier=-1;reach=1;candidatesTotal=0;
    // Кандидаты слоя (общие для слоёв): части, счёт * 2 + 1 у C-кусков; таблица открытой адресации с отпечатком.
    let ccap=1<<16,c0=new Int32Array(ccap),c1=new Int32Array(ccap),cInfo=new Int32Array(ccap);
    let tId=new Int32Array(1<<17),tFp=new Uint16Array(1<<17);
    let cP=fast?null:new Int32Array(ccap*S);const pbuf=new Int32Array(S);
    const candL=new Int32Array(n);
    for(let t=0;t<L;t++){
      postMessage({type:'progress',version,stage:'слой '+(t+1)+': счёт',done:t/L});
      const sz=CS[t],lenL=sizeL[t],lenC=wL[t],row=rows[t];
      let cc=0,tcap=1<<17,tscale=tcap/TWO32,hA=0,hFp=0;
      tId.fill(-1,0,tcap);
      const hashOf=(p0,p1,f)=>{
        let a=Math.imul(p0,0x9E3779B1)^Math.imul(p1|(f<<30),0x85EBCA77);
        a^=a>>>15;a=Math.imul(a,0x2C1B3C6D);a^=a>>>12;a=Math.imul(a,0x297A2D39);a^=a>>>15;
        hA=a>>>0;hFp=a&0xFFFF;
      };
      function rehash(){
        tcap*=2;tscale=tcap/TWO32;
        if(tId.length<tcap){tId=new Int32Array(tcap);tFp=new Uint16Array(tcap);}
        tId.fill(-1,0,tcap);
        for(let x=0;x<cc;x++){hashOf(c0[x],c1[x],cInfo[x]&1);let h=(hA*tscale)|0;while(tId[h]>=0)if(++h===tcap)h=0;tId[h]=x;tFp[h]=hFp;}
      }
      function candidate(p0,p1,f){
        hashOf(p0,p1,f);
        const fp=hFp;
        let h=(hA*tscale)|0;
        for(;;){
          const x=tId[h];
          if(x<0)break;
          if(tFp[h]===fp&&c0[x]===p0&&c1[x]===p1&&(cInfo[x]&1)===f)return x;
          if(++h===tcap)h=0;
        }
        if(cc===ccap){
          ccap*=2;
          const g=(old,Type)=>{const y=new Type(ccap);y.set(old);return y;};
          c0=g(c0,Int32Array);c1=g(c1,Int32Array);cInfo=g(cInfo,Int32Array);
        }
        const x=cc++;
        c0[x]=p0;c1[x]=p1;cInfo[x]=f;
        tId[h]=x;tFp[h]=fp;
        if(cc>LOAD*tcap)rehash();
        return x;
      }
      const mL=M[t],mC=MC[t];
      // Общий случай: кандидат — m частей (cP), счёт * 2 + 1 у C-кусков.
      const hashG=(m,f)=>{
        let a=Math.imul(m,0x9E3779B1)^(f<<30);
        for(let j=0;j<m;j++){a=Math.imul(a^pbuf[j],0x85EBCA77);a^=a>>>13;}
        a^=a>>>15;a=Math.imul(a,0x2C1B3C6D);a^=a>>>12;a=Math.imul(a,0x297A2D39);a^=a>>>15;
        hA=a>>>0;hFp=a&0xFFFF;
      };
      function rehashG(){
        tcap*=2;tscale=tcap/TWO32;
        if(tId.length<tcap){tId=new Int32Array(tcap);tFp=new Uint16Array(tcap);}
        tId.fill(-1,0,tcap);
        for(let x=0;x<cc;x++){
          const f=cInfo[x]&1,m=f?mC:mL;
          for(let j=0;j<m;j++)pbuf[j]=cP[x*S+j];
          hashG(m,f);let h=(hA*tscale)|0;while(tId[h]>=0)if(++h===tcap)h=0;tId[h]=x;tFp[h]=hFp;
        }
      }
      function candidateG(m,f){
        hashG(m,f);
        const fp=hFp;
        let h=(hA*tscale)|0;
        for(;;){
          const x=tId[h];
          if(x<0)break;
          if(tFp[h]===fp&&(cInfo[x]&1)===f){
            let same=true;
            for(let j=0,o=x*S;j<m;j++)if(cP[o+j]!==pbuf[j]){same=false;break;}
            if(same)return x;
          }
          if(++h===tcap)h=0;
        }
        if(cc===ccap){
          ccap*=2;
          const y=new Int32Array(ccap*S);y.set(cP);cP=y;
          const z=new Int32Array(ccap);z.set(cInfo);cInfo=z;
        }
        const x=cc++;
        for(let j=0;j<m;j++)cP[x*S+j]=pbuf[j];
        cInfo[x]=f;
        tId[h]=x;tFp[h]=fp;
        if(cc>LOAD*tcap)rehashG();
        return x;
      }
      // Части окна [s, e) слоя t в pbuf (классы окон слоя ниже); false — у какой-то нет класса.
      const gather=(s0,e0,m)=>{
        for(let j=0;j<m-1;j++){const id=row[s0+sz-1+j*sz];if(id<0)return false;pbuf[j]=id;}
        const id=row[e0-1];if(id<0)return false;pbuf[m-1]=id;return true;
      };
      candL.fill(-1);
      if(!fast){
        for(let p=lenL-1;p<n;p++){
          if(!gather(p-lenL+1,p+1,mL))continue;
          const x=candidateG(mL,0);cInfo[x]+=2;candL[p]=x;
        }
        if(lenC>=2){
          const h=(lenC-1)>>1;
          for(let c=h;c+h<n;c++){
            if(!gather(c-h,c+h+1,mC))continue;
            const x=candidateG(mC,1);cInfo[x]+=2;
          }
        }
      }else{
      for(let p=lenL-1;p<n;p++){
        const p0=row[p-lenL+sz],p1=row[p];
        if(p0<0||p1<0)continue;
        const x=candidate(p0,p1,0);cInfo[x]+=2;candL[p]=x;
      }
      if(lenC>=2){
        const h=(lenC-1)>>1;
        for(let c=h;c+h<n;c++){
          const p0=row[c-h+sz-1],p1=row[c+h];
          if(p0<0||p1<0)continue;
          const x=candidate(p0,p1,1);cInfo[x]+=2;
        }
      }
      }
      if(tId.length>(1<<17)){tId=new Int32Array(1<<17);tFp=new Uint16Array(1<<17);}
      const keptId=new Int32Array(cc).fill(-1);
      const tierStart=N;
      let keptL=0,keptC=0;
      for(let x=0;x<cc;x++){
        const cn=cInfo[x]>>1,f=cInfo[x]&1;
        if(cn<k)continue;
        if(N===cap)allocate(cap*2);
        const id=N++;
        used[id]=cn;T[id]=t+(f<<6);
        if(fast){P[2*id]=c0[x];P[2*id+1]=c1[x];}else for(let j=0,m=f?mC:mL;j<m;j++)P[S*id+j]=cP[x*S+j];
        keptId[x]=id;
        if(f===0)keptL++;else keptC++;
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
    used=used.slice(0,N);T=T.slice(0,N);P=P.slice(0,S*N);cap=N;
    nearIndexes(A);exactIndex();
    keptRows=keepClasses?rows:null;R=null;TX=null;
  }
  // Целые по первой и по последней части — самые частые первыми (кандидаты ближайшего). Узлы from … N − 1 (при обучении —
  // узлы нового слоя, в конце — все).
  function nearIndexes(from){
    let l1=2147483647,h1=-1,l2=2147483647,h2=-1;
    for(let x=from;x<N;x++){
      const a=P[S*x],b=P[S*x+mOf(x)-1];
      if(a<l1)l1=a;if(a>h1)h1=a;if(b<l2)l2=b;if(b>h2)h2=b;
    }
    if(h1<0){l1=0;l2=0;}
    nfLo=l1;nfSpan=h1-l1+1;nlLo=l2;nlSpan=h2-l2+1;
    nfOff=new Int32Array(nfSpan+1);nlOff=new Int32Array(nlSpan+1);
    for(let x=from;x<N;x++){nfOff[P[S*x]-l1+1]++;nlOff[P[S*x+mOf(x)-1]-l2+1]++;}
    for(let x=0;x<nfSpan;x++)nfOff[x+1]+=nfOff[x];
    for(let x=0;x<nlSpan;x++)nlOff[x+1]+=nlOff[x];
    nfAdj=new Int32Array(nfOff[nfSpan]);nlAdj=new Int32Array(nlOff[nlSpan]);
    const f1=nfOff.slice(0,nfSpan),f2=nlOff.slice(0,nlSpan);
    for(let x=from;x<N;x++){const ev=x*2+(T[x]>>6);nfAdj[f1[P[S*x]-l1]++]=ev;nlAdj[f2[P[S*x+mOf(x)-1]-l2]++]=ev;}
    const byUse=(a,b)=>used[b>>1]-used[a>>1]||(a>>1)-(b>>1);
    for(let x=0;x<nfSpan;x++)if(nfOff[x+1]-nfOff[x]>1)nfAdj.subarray(nfOff[x],nfOff[x+1]).sort(byUse);
    for(let x=0;x<nlSpan;x++)if(nlOff[x+1]-nlOff[x]>1)nlAdj.subarray(nlOff[x],nlOff[x+1]).sort(byUse);
  }
  // Целые по первой части, упорядоченные по второй части и длине (точный поиск узла по частям).
  function byRest(a,b){
    const d=P[S*a+1]-P[S*b+1];if(d)return d;
    return lenOf(a)-lenOf(b);
  }
  function exactIndex(){
    firstAdj=new Int32Array(nfAdj.length);
    for(let i=0;i<firstAdj.length;i++)firstAdj[i]=nfAdj[i]>>1;  // смещения те же, что у индекса ближайших (он построен по всем узлам)
    for(let x=0;x<nfSpan;x++)if(nfOff[x+1]-nfOff[x]>1)firstAdj.subarray(nfOff[x],nfOff[x+1]).sort(byRest);
  }
  // Узел куска длины ln из частей q[0 … m) — двоичным поиском в целых первой части; −1 — нет.
  function find(q,m,ln){
    const f=q[0]-nfLo;
    if(q[0]<0||f<0||f>=nfSpan||m<2||m>S)return -1;
    let lo=nfOff[f],hi=nfOff[f+1];
    while(lo<hi){const mid=(lo+hi)>>1;if(P[S*firstAdj[mid]+1]<q[1])lo=mid+1;else hi=mid;}
    for(let e=lo;e<nfOff[f+1];e++){
      const x=firstAdj[e];
      if(P[S*x+1]!==q[1])break;
      if(lenOf(x)===ln&&mOf(x)===m){
        let same=true;
        for(let j=2;j<m;j++)if(P[S*x+j]!==q[j]){same=false;break;}
        if(same)return x;
      }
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
      const set=new Set();for(let j=0,m=mOf(x);j<m;j++)for(const c of lettersOf(P[S*x+j]))set.add(c);
      v=[...set].sort((a,b)=>a-b);lettersMemo.set(x,v);return v;
    };
    const info=x=>({id:x,used:used[x],kept:true,level:Math.max(0,tierOf(x)),sides:x<A?2:(T[x]<64?5:2),
      letters:lettersOf(x),parts:x<A?[]:Array.from(P.subarray(S*x,S*x+mOf(x))),chunk:textOf(x,80),length:lenOf(x)});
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
      const sz=CS[T[y]&63],ly=lenOf(y);
      for(let j=0,m=mOf(y);j<m;j++)fill(P[S*y+j],base+Math.min(j*sz,ly-sz));
    })(x,0);
    return out.slice(0,Math.min(limit,lenOf(x)));
  }
  // ---------------------------------------------------------------- сообщения
  // build {version, k, text, symbols, ranges} → progress…, built; query → answer; dump → dump (для тестов).
  onmessage=({data:msg})=>{
    if(msg.type==='build'){
      version=msg.version;k=msg.k;text=msg.text;n=text.length;A=msg.symbols.length;
      L=msg.ranges.length/3;wL=Int32Array.from({length:L},(_,u)=>-msg.ranges[u][0]);sizeL=Int32Array.from(wL,w=>w+1);
      TAU=msg.tau!==undefined?msg.tau:0.75;NEAR=msg.near!==undefined?msg.near:32;vis=new Int32Array(Math.max(1,NEAR));
      build();
      text=null;
      let links=0,partLetters=0,nodes=0,letterNodes=0;
      for(let x=0;x<N;x++){
        if(x<A){if(used[x]>=k)letterNodes++;continue;}
        nodes++;links+=mOf(x);if((T[x]&63)===0)partLetters+=mOf(x);
      }
      postMessage({type:'built',version,k,nodes,letterNodes,candidates:candidatesTotal,forgotten:candidatesTotal-nodes,links,partLetters,
        reach,maxTier,perTier,learned:false});
    }else if(msg.type==='query'){
      query(msg);
    }else if(msg.type==='dump'){
      const len=new Int32Array(N),tier=new Int8Array(N),pOff=new Int32Array(N),pCnt=new Uint16Array(N);
      let tot=0;
      for(let x=0;x<N;x++){len[x]=lenOf(x);tier[x]=tierOf(x);if(x>=A){const m=mOf(x);pOff[x]=tot;pCnt[x]=m;tot+=m;}}
      const pool=new Int32Array(tot);
      for(let x=A;x<N;x++)for(let j=0;j<pCnt[x];j++)pool[pOff[x]+j]=P[S*x+j];
      postMessage({type:'dump',N,A,k,len,used,tier,pOff,pCnt,pool,reach,maxTier});
    }
  };
}
