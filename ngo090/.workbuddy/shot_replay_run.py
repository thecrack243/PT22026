# Replay screenshot with the simulation actually running.
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("docs/assets")


def wait_settled(page, extra=2500):
    for _ in range(12):
        if page.locator('[data-testid="stStatusWidget"], [data-testid="stSpinner"]').count() == 0:
            break
        page.wait_for_timeout(1500)
    page.wait_for_timeout(extra)


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True,
                                args=["--disable-gpu", "--hide-scrollbars"])
    ctx = browser.new_context(viewport={"width": 1600, "height": 1000},
                              device_scale_factor=1.5)
    page = ctx.new_page()
    page.goto("http://localhost:8510/?page=replay", wait_until="domcontentloaded")
    page.wait_for_selector('[data-testid="stApp"]', timeout=30000)
    wait_settled(page, 3000)

    page.get_by_role("button", name="Start").first.click()
    page.wait_for_timeout(9000)          # let the replay stream in
    for _ in range(2):
        page.get_by_role("button", name="+1 day").first.click()
        page.wait_for_timeout(6000)
    wait_settled(page, 3000)
    page.screenshot(path=str(OUT / "shot_replay.png"), full_page=True)
    print("saved replay with data")
    browser.close()
