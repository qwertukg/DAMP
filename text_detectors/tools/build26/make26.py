"""Как собрана версия 26 страницы кодирования (история; дальше страница правится сама): две памяти в одном потоке —
куски текста v25 (точная позиция; быстрый компактный код worker26e.js, побитно тот же, что прямой код
reference/chunks-direct.js) и наборы букв v20 только для широких окон (район). Главный поток — от страницы 25, поток
наборов — от страницы 20 (обе в text_detectors/reference).

    python make26.py <выходной.html> [ширина наборов, 1025] [вес наборов, 0.5]

Выход обязателен, чтобы случайно не перезаписать базовую страницу text_detectors/detectors-encoding-26.html."""
import sys
from pathlib import Path

S = Path(__file__).resolve().parent
if len(sys.argv) < 2:
    sys.exit(__doc__)
OUT = sys.argv[1]
SETS_FROM = int(sys.argv[2]) if len(sys.argv) > 2 else 1025
SETS_WEIGHT = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
REF = S.parents[1] / "reference"


def body(src, start, end):
    a = src.index(start)
    b = src.index(end, a)
    return src[a:b]


def swap(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old[:90])
    return text.replace(old, new)


# ---------------------------------------------------------------- куски (v25)
# Поток кусков — WORKER (по умолчанию worker26c.js): его тело и его же обработчик сообщений, превращённый в методы.
import os
w25 = (S / os.environ.get("WORKER", "worker26e.js")).read_text(encoding="utf-8")
chunks = body(w25, "  function hash32(key){", "  // ---------------------------------------------------------------- сообщения")
chunks = swap(chunks, "    postMessage({type:'answer',version,req:msg.req,results,nodes:[...shown.values()],checks:checksTotal});",
              "    return {results,nodes:[...shown.values()],checks:checksTotal};")
handler = body(w25, "    if(msg.type==='build'){", "    }else if(msg.type==='query'){")[len("    if(msg.type==='build'){"):]
handler = swap(handler, "      build();", "      keepClasses=!!msg.keepClasses;\n      build();")
handler = swap(handler, "      postMessage({type:'built',version,", "      return {")
handler = swap(handler, "reach,maxTier,perTier,learned:false});", "reach,maxTier,perTier};")
dump = body(w25, "    }else if(msg.type==='dump'){", "\n    }\n  };")[len("    }else if(msg.type==='dump'){"):]
dump = swap(dump, "postMessage({type:'dump',", "return {")
dump = swap(dump, "reach,maxTier});", "reach,maxTier,classes:keptRows};")
indent = lambda t: "\n".join("  " + x if x.strip() else x for x in t.split("\n"))
handler, dump = indent(handler), indent(dump)
chunks = "  // ==================================================================== память кусков (как версия 25)\n" \
    "  function chunksMemory(){\n" + chunks + "    return {\n      build(msg){" + handler.rstrip() + "\n      },\n      query,\n      dump(){" \
    + dump.rstrip() + "\n      }\n    };\n  }\n"

# ---------------------------------------------------------------- наборы (v20)
p20 = (REF / "detectors-encoding-20.html").read_text(encoding="utf-8")
w20 = body(p20, "function workerMain(){", "const workerUrl=")
sets = body(w20, "  function hash32(key){", "  // ---------------------------------------------------------------- сообщения")
sets = swap(sets, "    postMessage({type:'built',version,k,nodes,forgotten:N-nodes,letters,links,total:N,transitions,entries:entryAdj.length,learned});",
            "    return {k,nodes,forgotten:N-nodes,letters,links,total:N,transitions,entries:entryAdj.length,learned};")
sets = swap(sets, "    postMessage({type:'answer',version,req:msg.req,results,nodes:[...shown.values()],checks:checksTotal});",
            "    return {results,nodes:[...shown.values()],checks:checksTotal};")
# Только широкие окна: узлов и переходов в десятки раз меньше, чем у версии 20 на всех слоях, — начальные размеры малые
# (таблицы растут; номера узлов — по первому появлению, результат от размеров не зависит).
sets = swap(sets, "    allocate(Math.max(4096,2*n));  // узлов — около двух на символ текста",
            "    allocate(1<<16);  // только широкие окна — узлов немного, массивы растут")
sets = swap(sets, "    tableInit(Math.max(1<<16,Math.ceil(2*n/LOAD)));", "    tableInit(1<<17);")
sets = swap(sets, "    pairInit(Math.max(1<<16,Math.ceil(10*n/PAIR_LOAD)));  // переходов — около десяти на символ текста",
            "    pairInit(1<<18);  // только широкие окна — переходов немного, множество растёт")
sets = swap(sets, "    pairInit(Math.max(1<<16,Math.ceil(10*n/PAIR_LOAD)));", "    pairInit(1<<18);")
sets = "  // ==================================================================== память наборов широких окон (как версия 20)\n" \
    "  function setsMemory(){\n" + sets + """    return {
      build(msg){
        version=msg.version;k=msg.k;text=msg.text;n=text.length;A=msg.symbols.length;W=Math.max(1,Math.ceil(A/32));
        keyA=Uint32Array.from(msg.symbols,c=>hash32('a/'+c));keyB=Uint32Array.from(msg.symbols,c=>hash32('b/'+c));
        L=msg.ranges.length/3;rangeL=Int32Array.from(msg.ranges,r=>r[0]);rangeR=Int32Array.from(msg.ranges,r=>r[1]);
        learned=k<=2&&!msg.twoPasses;
        if(learned)learn();else twoPasses();
        return prune();
      },
      query,
      dump(){
        const entries=[];
        for(let c=0;c<A;c++)entries.push(Array.from(entryAdj.subarray(entryOff[c],entryOff[c+1])));
        const kept=[];
        if(learned){for(let z=0;z<N;z++)if(used[z]>=k)bridgedUppers(z,ALL_SIDES,u=>{kept.push(u,z);});}
        else for(let d=0;d<N;d++)for(let e=upOff[d];e<upOff[d+1];e++)kept.push(upAdj[e]&ID_MASK,d);
        return {N,W,k,learned,masks,size,used,level,sides,start1,upOff,upAdj,lowerOf,entries,kept};
      }
    };
  }
"""

worker = ("""function workerMain(){
  'use strict';
  // Фоновый поток (версия 26): две памяти. Устройство — docs/DETECTORS_ENCODING.md, «Две памяти — версия 26».
  //   Куски (как версия 25): узел — кусок текста с порядком из двух кусков поуже, похожие куски объединяются по слоям; окна
  //   всех слоёв; узнают точное место.
  //   Наборы (как версия 20): узел — набор букв окна; только окна шире SETS_FROM; набор широкого окна почти не меняется от
  //   опечатки и у разных мест книги разный — узнают район.
  //   Код места для сравнения мест — узлы обеих памятей; узлы наборов — с весом SETS_WEIGHT (подсказка района не должна
  //   перевешивать точное место).
  const SETS_FROM=__SETS_FROM__,SETS_WEIGHT=__SETS_WEIGHT__;
""" + chunks + sets + """  // ==================================================================== сообщения
  // build {version, k, text, symbols, ranges, tau?, keepClasses? (для тестов)} → progress…, built {куски…, sets: числа
  // наборов, setsFrom, setsWeight};
  // query {version, req, ctx, offset, sides (места окон), c0, setSides (наборы букв окон шире SETS_FROM)} → answer
  // {results, nodes — куски; sets: {results, nodes} — наборы}; dump → dump (куски; sets — наборы).
  const chunks=chunksMemory(),sets=setsMemory();
  let version=0,haveSets=false;
  onmessage=({data:msg})=>{
    if(msg.type==='build'){
      version=msg.version;
      const L=msg.ranges.length/3,wide=[];
      for(let side=0;side<3;side++)for(let lv=0;lv<L;lv++)if(-msg.ranges[lv][0]>=SETS_FROM)wide.push(msg.ranges[side*L+lv]);
      const a=chunks.build(msg);
      haveSets=wide.length>0;
      const b=haveSets?sets.build({...msg,ranges:wide}):null;
      postMessage({type:'built',version,...a,sets:b,setsFrom:SETS_FROM,setsWeight:SETS_WEIGHT,learned:false});
    }else if(msg.type==='query'){
      const a=chunks.query(msg);
      const b=haveSets&&msg.setSides?sets.query({c0:msg.c0,sides:msg.setSides}):null;
      postMessage({type:'answer',version,req:msg.req,...a,checks:a.checks+(b?b.checks:0),sets:b});
    }else if(msg.type==='dump'){
      postMessage({type:'dump',...chunks.dump(),sets:haveSets?sets.dump():null});
    }
  };
}
""").replace("__SETS_FROM__", str(SETS_FROM)).replace("__SETS_WEIGHT__", repr(SETS_WEIGHT))

# ---------------------------------------------------------------- страница: от версии 25
s = (REF / "detectors-encoding-25.html").read_text(encoding="utf-8")
a = s.index("function workerMain(){")
b = s.index("const workerUrl=")
s = s[:a] + worker + s[b:]
s = swap(s, """// Кодирование текста детекторами (версия 25: от версии 24 — похожие куски объединяются: окно, не ставшее узлом, видится
// следующему слою как ближайший узел своего слоя; поиск повторяет обучение).""",
         """// Кодирование текста детекторами (версия 26: куски текста версии 25 — точное место — и наборы букв версии 20 только для
// широких окон — район; код места — узлы обеих памятей).""")
s = swap(s, """  const lo=Math.max(0,selected-reach-1),hi=Math.min(n,selected+reach+2);
  worker.postMessage({type:'query',version:mem.version,req:++queryReq,ctx:text.slice(lo,hi),offset:lo,sides});""",
         """  const lo=Math.max(0,selected-reach-1),hi=Math.min(n,selected+reach+2);
  // Наборам — наборы букв окон шире порога наборов (как в версии 20).
  const from=mem.stats.setsFrom;
  const setSides=[0,1,2].map(side=>windows.filter(w=>w.live&&w.side===side&&widths[w.level]>=from).map(w=>w.letters));
  worker.postMessage({type:'query',version:mem.version,req:++queryReq,ctx:text.slice(lo,hi),offset:lo,sides,c0:text[selected],setSides});""")
s = swap(s, """    else if(msg.type==='answer'&&msg.req===queryReq){answer=msg;drawGraph();}""",
         """    else if(msg.type==='answer'&&msg.req===queryReq){answer=mergeAnswer(msg);drawGraph();}""")
s = swap(s, """// Построить память заново (текст или слои изменились): прежний расчёт обрывается.""",
         """// Ответ двух памятей — в один: у окна шире порога наборов — узел набора (номер со сдвигом SET_ID), у остальных — узел
// куска; узлы наборов — с частью «нижний» и новыми буквами (как связи версии 20).
const SET_ID=1<<29;
function mergeAnswer(msg){
  if(!msg.sets)return msg;
  const windows=windowsAt(selected),from=mem.stats.setsFrom;
  const results=[0,1,2].map(side=>{
    let k=0;
    return windows.filter(w=>w.live&&w.side===side).map((w,idx)=>{
      if(widths[w.level]<from)return msg.results[side][idx];
      const r=msg.sets.results[side][k++];
      return r&&r.id>=0?{...r,id:SET_ID+r.id}:r;
    });
  });
  const setNodes=msg.sets.nodes.map(x=>({...x,id:SET_ID+x.id,parts:x.lower>=0?[SET_ID+x.lower]:[],chunk:null,length:x.letters.length,set:true}));
  const byId=new Map(setNodes.map(x=>[x.id,x]));
  for(const x of setNodes){const d=x.parts.length?byId.get(x.parts[0]):null,base=new Set(d?d.letters:[]);x.own=x.letters.filter(c=>!base.has(c));}
  return {...msg,results,nodes:[...msg.nodes,...setNodes]};
}
// Построить память заново (текст или слои изменились): прежний расчёт обрывается.""")
s = swap(s, """    +number(m.reach)+'</b> символов (слоёв с кусками '+(m.maxTier+1)+')';""",
         """    +number(m.reach)+'</b> символов (слоёв с кусками '+(m.maxTier+1)+')'
    +(m.sets?' · наборы окон от '+number(m.setsFrom)+': узлов <b>'+number(m.sets.nodes)+'</b>, переходов '+number(m.sets.transitions):'');""")
s = swap(s, """    const chunkText=node=>'«'+node.chunk.map(c=>glyph(symbols[c])).join('')+(node.length>node.chunk.length?'…':'')+'»';""",
         """    const chunkText=node=>node.set?'набор {'+node.letters.map(c=>glyph(symbols[c])).join(' ')+'}'
      :'«'+node.chunk.map(c=>glyph(symbols[c])).join('')+(node.length>node.chunk.length?'…':'')+'»';""")
s = swap(s, """    const ownLetters=node=>node.letters.length===1?node.letters:node.parts.filter(p=>p<0).map(p=>-1-p);""",
         """    const ownLetters=node=>node.own?node.own:node.letters.length===1?node.letters:[];""")
s = swap(s, """        svg('title',{},link).textContent='буква '+glyph(symbols[c])+' → бит '+bit;""",
         """        svg('title',{},link).textContent=(node.set?'новая буква ':'буква ')+glyph(symbols[c])+' → бит '+bit;""")
Path(OUT).write_text(s, encoding="utf-8", newline="\n")
print("ok", OUT, SETS_FROM, SETS_WEIGHT)
