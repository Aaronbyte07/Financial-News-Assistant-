"""Drive the running app with a headless browser and save screenshots.
Used by .github/workflows/screenshots.yml."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = 300_000  # first run downloads FinBERT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "screenshots")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    articles = {a["id"]: a for a in json.loads((ROOT / "eval" / "articles.json").read_text())["articles"]}
    article = articles["earnings_guidance"]

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1500}, device_scale_factor=1.5)
        page.goto(args.url, wait_until="networkidle")
        page.get_by_text("Financial News Intelligence Assistant").first.wait_for(timeout=60_000)
        page.get_by_label("Article text").fill(f"{article['title']}\n\n{article['text']}")
        page.get_by_role("button", name="Analyse article").click()
        page.get_by_text("Verified facts").first.wait_for(timeout=TIMEOUT)
        page.wait_for_timeout(2000)
        page.screenshot(path=str(args.out / "analysis_summary.png"))

        page.get_by_role("tab", name="Reported facts").click()
        page.wait_for_timeout(800)
        page.screenshot(path=str(args.out / "reported_facts.png"))

        page.get_by_role("tab", name="FinBERT tone").click()
        page.wait_for_timeout(800)
        page.screenshot(path=str(args.out / "finbert_tone.png"))

        # Prompt-injection example
        inj = articles["injection"]
        page.get_by_label("Article text").fill(f"{inj['title']}\n\n{inj['text']}")
        page.get_by_role("button", name="Analyse article").click()
        page.wait_for_timeout(1500)
        page.get_by_text("Instruction-like text was found").first.wait_for(timeout=TIMEOUT)
        page.get_by_role("tab", name="Checks").click()
        page.wait_for_timeout(1500)
        page.screenshot(path=str(args.out / "injection_checks.png"))
        browser.close()
    print(f"Saved screenshots to {args.out}")


if __name__ == "__main__":
    main()
