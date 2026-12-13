"""Страница 27 в Chrome через сервер на Kotlin: открытие с рассказом по умолчанию до готовой памяти, ответ на одну позицию
(буква в слове «колёса»), ошибки страницы, снимки страницы и графа.

    python tools/page27/chrome_check.py <адрес сервера> <снимок-страницы.png> [<снимок-графа.png>]

Сервер — java -jar kotlin/build/libs/text-detectors.jar serve --port …; нужны playwright и Chrome.
"""
import sys
import time

from playwright.sync_api import sync_playwright

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
base, shot = sys.argv[1], sys.argv[2]
graph_shot = sys.argv[3] if len(sys.argv) > 3 else None
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=CHROME)
    page = browser.new_page(viewport={"width": 1400, "height": 1700})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    t0 = time.time()
    page.goto(base + "/")
    page.wait_for_function("n > 5000 && mem.state==='ready' && view && view.answer", timeout=180000)
    print("открытие, рассказ и память", round(time.time() - t0, 1), "с")
    print(page.inner_text("#memory-info"))
    i = page.evaluate("chars.join('').indexOf('колёса', 4000) + 2")  # буква в слове «колёса» рассказа по умолчанию
    t1 = time.time()
    page.evaluate(f"select({i})")
    page.wait_for_function(f"view && view.pos === {i} && view.answer", timeout=20000)
    print("ответ", round((time.time() - t1) * 1000), "мс · позиция", i, "буква", page.evaluate("chars[selected]"))
    print(page.inner_text("#search-info"))
    print("узлов на рисунке", page.evaluate("view.answer.nodes.length"))
    page.screenshot(path=shot, full_page=True)
    if graph_shot:
        page.locator("#graph").screenshot(path=graph_shot)
    print("ошибки страницы:", errors or "нет")
    browser.close()
