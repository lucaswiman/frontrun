"""Take a screenshot of a deadlock diagram from the dining philosophers HTML report.

Generates the DPOR HTML report for the 3-philosopher dining problem, then uses
Playwright to open it, navigate to a deadlocked execution, and capture a
screenshot of the timeline showing the deadlock.

Usage::

    python scripts/screenshot_deadlock.py [output.png]

The script expects to be run from the repo root with the frontrun package
importable (e.g. via ``make screenshot``).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from examples.dpor_dining_philosophers import run_exploration


def main() -> None:
    output_path = sys.argv[1] if len(sys.argv) > 1 else "docs/_static/deadlock-diagram.png"

    # Generate report into a temp file
    report_fd, report_path = tempfile.mkstemp(suffix=".html", prefix="frontrun_report_")
    os.close(report_fd)
    try:
        run_exploration(report_path)
        _take_screenshot(report_path, output_path)
        print(f"Screenshot saved to {output_path}")
    finally:
        os.unlink(report_path)


def _take_screenshot(html_path: str, output_path: str) -> None:
    """Open the HTML report in a headless browser and screenshot the deadlock view."""
    import glob as _glob

    from playwright.sync_api import sync_playwright

    # Find a cached chromium binary (playwright may have a different version than installed).
    _chromium_candidates = sorted(
        _glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux/chrome"))
    )
    _executable = _chromium_candidates[-1] if _chromium_candidates else None

    with sync_playwright() as p:
        launch_kwargs: dict = {"executable_path": _executable} if _executable else {}
        browser = p.chromium.launch(**launch_kwargs)
        page = browser.new_page(viewport={"width": 800, "height": 900})

        file_url = f"file://{os.path.abspath(html_path)}"
        page.goto(file_url)

        # Wait for the web components to render.
        # dpor-report creates dpor-nav/dpor-timeline inside its shadow DOM.
        page.wait_for_selector("dpor-report", state="attached")
        page.wait_for_timeout(2000)

        # Navigate to a deadlocked execution by clicking a fail button in dpor-nav
        # (which lives inside dpor-report's shadow DOM).
        clicked_fail = page.evaluate("""() => {
            const report = document.querySelector('dpor-report');
            if (!report || !report.shadowRoot) return false;
            const nav = report.shadowRoot.querySelector('dpor-nav');
            if (!nav || !nav.shadowRoot) return false;
            const buttons = nav.shadowRoot.querySelectorAll('.exec-btn');
            for (const btn of buttons) {
                if (btn.classList.contains('fail')) {
                    btn.click();
                    return true;
                }
            }
            return false;
        }""")
        if not clicked_fail:
            raise RuntimeError("Could not find a failing execution button (.exec-btn.fail) in the report")
        page.wait_for_timeout(1000)

        # Click the DEADLOCK badge on the timeline to open the detail modal.
        # The marker is an SVG <g> element so we use dispatchEvent instead of click().
        clicked_deadlock = page.evaluate("""() => {
            const report = document.querySelector('dpor-report');
            if (!report || !report.shadowRoot) return false;
            const timeline = report.shadowRoot.querySelector('dpor-timeline');
            if (!timeline || !timeline.shadowRoot) return false;
            const marker = timeline.shadowRoot.querySelector('.deadlock-marker');
            if (!marker) return false;
            marker.dispatchEvent(new MouseEvent('click', {bubbles: true}));
            return true;
        }""")
        if not clicked_deadlock:
            raise RuntimeError("Could not find a .deadlock-marker element in the report timeline")
        page.wait_for_timeout(1000)

        # Verify the deadlock detail modal opened before saving the screenshot.
        modal_visible = page.evaluate("""() => {
            const report = document.querySelector('dpor-report');
            if (!report || !report.shadowRoot) return false;
            const modal = report.shadowRoot.querySelector('dpor-modal');
            if (!modal) return false;
            if (modal._visible) return true;
            return Boolean(modal.shadowRoot && modal.shadowRoot.querySelector('.modal'));
        }""")
        if not modal_visible:
            raise RuntimeError("Deadlock detail modal (<dpor-modal>) did not open after clicking .deadlock-marker")

        # Determine the actual content bounding box by inspecting shadow DOM elements.
        # We want just the nav panel + timeline SVG area, cropped tightly.
        content_bounds = page.evaluate("""() => {
            const report = document.querySelector('dpor-report');
            if (!report || !report.shadowRoot) return null;

            let maxX = 0, maxY = 0;
            const padding = 16;

            // Walk all elements in each shadow root and accumulate the bounding rect.
            function expandBounds(root) {
                for (const el of root.querySelectorAll('*')) {
                    const r = el.getBoundingClientRect();
                    if (r.width > 0 && r.height > 0) {
                        maxX = Math.max(maxX, r.right);
                        maxY = Math.max(maxY, r.bottom);
                    }
                    if (el.shadowRoot) expandBounds(el.shadowRoot);
                }
            }
            expandBounds(report.shadowRoot);

            if (maxX === 0 || maxY === 0) return null;
            return {x: 0, y: 0, width: maxX + padding, height: maxY + padding};
        }""")

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        if content_bounds:
            page.screenshot(path=output_path, full_page=False, clip=content_bounds)
        else:
            page.screenshot(path=output_path, full_page=False)

        browser.close()


if __name__ == "__main__":
    main()
