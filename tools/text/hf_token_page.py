"""Токен Hugging Face для страницы графа (client/browser-graph): страница с диска не может прочесть .env, поэтому токен
переписывается из .env (HF_TOKEN=…) в соседний с ней client/browser-graph/hf-token.local.js — git его не видит
(.gitignore). Страница добавляет токен к запросам сервиса просмотра датасетов (заголовок Authorization): так читаются и
закрытые датасеты, к которым у учётной записи есть доступ. Предел частоты запросов токен не поднимает (замер
2026-12-06: с токеном 31 запрос подряд, без — 37–41). Запуск: .venv/Scripts/python.exe tools/text/hf_token_page.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / ".env"
TARGET = ROOT / "client" / "browser-graph" / "hf-token.local.js"


def main() -> None:
    token = ""
    if ENV.exists():
        for line in ENV.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                token = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not token:
        if TARGET.exists():
            TARGET.unlink()
        print("в .env нет HF_TOKEN — страница работает без входа")
        return
    lines = ["// Создан tools/text/hf_token_page.py из .env; в git не попадает.", f"window.DAMP_HF_TOKEN = {json.dumps(token)};", ""]
    TARGET.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"токен записан в {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
