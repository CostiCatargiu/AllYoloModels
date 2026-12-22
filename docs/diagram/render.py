"""Renders app-map.html to ../images/app-map.png (needs: pip install playwright; playwright install chromium)."""
from pathlib import Path
from playwright.sync_api import sync_playwright
here = Path(__file__).resolve().parent
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1600, "height": 900}, device_scale_factor=1.5)
    pg.goto((here / "app-map.html").as_uri())
    pg.wait_for_timeout(500)
    pg.screenshot(path=str(here.parent / "images" / "app-map.png"), full_page=True)
    b.close()
