"""Страница в Chrome: открытие с обучением на «Войне и мире», ответ на одну позицию (буква в слове «французск…»), ошибки
страницы, снимки всей страницы и графа.

    python tools/chrome_check.py <страница.html> <снимок-страницы.png> [<снимок-графа.png>]

Нужны playwright и Chrome (C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe); книгу страница берёт сама.
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
page_path, shot = Path(sys.argv[1]).resolve(), sys.argv[2]
graph_shot = sys.argv[3] if len(sys.argv) > 3 else None
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=CHROME)
    page = browser.new_page(viewport={"width": 1400, "height": 1700})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    t0 = time.time()
    page.goto(page_path.as_uri())
    page.wait_for_function("mem.state==='ready' && n > 1000000", timeout=180000)
    print("открытие и обучение", round(time.time() - t0, 1), "с")
    print(page.inner_text("#memory-info") if page.query_selector("#memory-info") else "")
    i = page.evaluate("(() => { const t = Array.from({length: n}, (_, k) => symbols[text[k]]).slice(100000, 100400).join('');"
                      " return 100000 + t.indexOf('французск') + 4; })()")
    t1 = time.time()
    page.evaluate(f"select({i})")
    page.wait_for_function("answer && answer.req === queryReq", timeout=20000)
    print("ответ", round((time.time() - t1) * 1000), "мс · позиция", i, "буква", page.evaluate("symbols[text[selected]]"))
    print(page.inner_text("#search-info"))
    print("узлов на рисунке", page.evaluate("answer.nodes.length"))
    page.screenshot(path=shot, full_page=True)
    if graph_shot:
        page.locator("#graph").screenshot(path=graph_shot)
    print("ошибки страницы:", errors or "нет")
    browser.close()
