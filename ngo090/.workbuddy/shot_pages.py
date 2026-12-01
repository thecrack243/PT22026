# Full-page screenshots of the running app (port 8510) via Playwright + installed Chrome.
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("docs/assets")
OUT.mkdir(parents=True, exist_ok=True)

PAGES = [
    ("replay",  "shot_replay.png",  "Historical replay"),
    ("testing", "shot_testing.png", "Transaction testing"),
    ("audit",   "shot_audit.png",   "Audit"),
]

BASE = "http://localhost:8510/?page="


def settle(page, ms=9000):
    """Wait until Streamlit finished rendering this page (no spinners, content present)."""
    page.wait_for_selector('[data-testid="stApp"]', timeout=30000)
    page.wait_for_timeout(4000)                      # first paint + engine load
    # wait out any stStatus/stSpinner widgets
    deadline = ms
    for _ in range(12):
        spinners = page.locator('[data-testid="stStatusWidget"], [data-testid="stSpinner"]')
        if spinners.count() == 0:
            break
        page.wait_for_timeout(1500)
        deadline -= 1500
    page.wait_for_timeout(2500)                      # charts/animation settle


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True,
                                args=["--disable-gpu", "--hide-scrollbars"])
    ctx = browser.new_context(viewport={"width": 1600, "height": 1000},
                              device_scale_factor=1.5)
    for slug, fname, label in PAGES:
        page = ctx.new_page()
        page.goto(BASE + slug, wait_until="domcontentloaded")
        settle(page)
        page.screenshot(path=str(OUT / fname), full_page=True)
        print("saved", fname)
        page.close()
    browser.close()
print("done")
