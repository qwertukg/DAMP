"""Граф страницы 27 обновляется на месте, без мигания: проверка в Chrome через сервер.

    python tools/page27/graph_check.py <адрес сервера> [<снимок.png>]

Что проверяется: при сдвиге позиции узлы графа, оставшиеся в ответе, — те же элементы (не созданы заново); граф ни разу
не пустеет, пока идёт ответ (наблюдатель изменений DOM, 30 сдвигов подряд, как при удержании стрелки); после ответа —
узлов на рисунке столько же, сколько в ответе сервера, связей «код → узел» — сколько зажжённых узлов; ошибок нет.
"""
import json
import sys

from playwright.sync_api import sync_playwright

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
base = sys.argv[1]
shot = sys.argv[2] if len(sys.argv) > 2 else None
result = {}
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=CHROME)
    page = browser.new_page(viewport={"width": 1400, "height": 1700})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base + "/")
    page.wait_for_function("n > 5000 && mem.state==='ready' && view && view.answer", timeout=180000)
    i = page.evaluate("chars.join('').indexOf('колёса', 4000) + 2")  # буква в слове «колёса» рассказа по умолчанию
    page.evaluate(f"select({i})")
    page.wait_for_function(f"view && view.pos === {i} && view.answer", timeout=20000)
    # Метки на элементах узлов, наблюдатель: сколько узлов было на рисунке в худший момент.
    page.evaluate("""() => {
      window.__marked = new Map();
      for (const [id, e] of G.stores.node) { e.__mark = id; window.__marked.set(id, e); }
      window.__minNodes = Infinity; window.__mutations = 0;
      const nodes = G.nodes;
      window.__observer = new MutationObserver(list => {
        window.__mutations += list.length;
        window.__minNodes = Math.min(window.__minNodes, nodes.querySelectorAll('g[data-side], g.ghost, g.fuzzy').length);
      });
      window.__observer.observe(el('graph'), {childList: true, subtree: true});
    }""")
    page.evaluate(f"select({i + 1})")
    page.wait_for_function(f"view && view.pos === {i + 1} && view.answer", timeout=20000)
    reuse = page.evaluate("""() => {
      let kept = 0, same = 0;
      for (const [id, e] of G.stores.node) if (window.__marked.has(id)) { kept++; if (e === window.__marked.get(id) && e.isConnected) same++; }
      return {kept, same, before: window.__marked.size, after: G.stores.node.size};
    }""")
    result["узлы, оставшиеся в ответе"] = reuse
    # 30 сдвигов подряд, как при удержании стрелки: граф не должен пустеть.
    for k in range(30):
        page.evaluate(f"select({i + 2 + k})")
        page.wait_for_timeout(15)
    page.wait_for_function(f"view && view.pos === {i + 31} && view.answer", timeout=20000)
    page.wait_for_timeout(100)
    result["меньше всего узлов на рисунке за время сдвигов"] = page.evaluate("window.__minNodes")
    result["изменений DOM"] = page.evaluate("window.__mutations")
    check = page.evaluate("""() => {
      const answer = view.answer, info = new Map(answer.nodes.map(x => [x.id, x]));
      let fired = new Set();
      [0, 1, 2].forEach(side => view.windows.filter(w => w.live && w.side === side).forEach((w, k) => {
        const r = answer.results[side][k];
        if (r && r.id >= 0 && info.has(r.id) && (r.exact || r.cos >= TAU_VIEW)) fired.add(r.id);
      }));
      return {nodesInAnswer: answer.nodes.length, nodesDrawn: G.stores.node.size, firedInAnswer: fired.size, codeEdges: G.stores.code.size,
              stale: el('graph').classList.contains('stale')};
    }""")
    result["после ответа"] = check
    result["ошибки страницы"] = errors
    if shot:
        page.locator("#graph").screenshot(path=shot)
    browser.close()
print(json.dumps(result, ensure_ascii=False, indent=1))
ok = (reuse["same"] == reuse["kept"] and result["меньше всего узлов на рисунке за время сдвигов"] > 0
      and check["nodesInAnswer"] == check["nodesDrawn"] and check["firedInAnswer"] == check["codeEdges"] and not check["stale"] and not errors)
print("ГРАФ ОБНОВЛЯЕТСЯ НА МЕСТЕ" if ok else "ЕСТЬ ЗАМЕЧАНИЯ")
sys.exit(0 if ok else 1)
