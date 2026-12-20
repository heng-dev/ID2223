"""Visit the dashboard in a headless browser, so that Streamlit Community Cloud keeps it awake.

Streamlit puts an app to sleep after hours without visitors, and only a browser session counts
as a visit. If the app is already asleep, this presses its wake-up button. Fails if the
dashboard does not load.
"""
import sys
import time

from playwright.sync_api import sync_playwright

URL = "https://sl-delay.streamlit.app/"
TITLE = "SL blue buses: delay forecast"
TIMEOUT_S = 300      # waking up reinstalls the app's packages
STAY_S = 20

if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.goto(URL, timeout=60_000)
        wake = page.get_by_test_id("wakeup-button-viewer")
        deadline = time.time() + TIMEOUT_S
        while time.time() < deadline:
            if wake.is_visible():
                print("asleep: waking it up")
                wake.click()
            # The app runs in an iframe of the page.
            if any(f.get_by_role("heading", name=TITLE).count() for f in page.frames):
                page.wait_for_timeout(STAY_S * 1000)
                errors = sum(f.get_by_test_id("stException").count() for f in page.frames)
                print("dashboard loaded" + (f" with {errors} error(s)" if errors else ""))
                sys.exit(1 if errors else 0)
            page.wait_for_timeout(5000)
        sys.exit("the dashboard did not load")
