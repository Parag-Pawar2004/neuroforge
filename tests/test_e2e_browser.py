"""Drives the real UI in Chrome (Playwright): the static GitHub Pages bundle and the FastAPI-served app.

Skipped unless Playwright and a Chromium/Chrome are available. Set NF_CHROME to a browser binary to use it
instead of Playwright's bundled Chromium.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pw = pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.e2e


@pytest.fixture(scope="module")
def browser():
    with pw.sync_playwright() as p:
        kw = {"args": ["--no-sandbox"]}
        if os.environ.get("NF_CHROME"):
            kw["executable_path"] = os.environ["NF_CHROME"]
        try:
            b = p.chromium.launch(**kw)
        except Exception as exc:  # no browser installed
            pytest.skip(f"no Chromium available: {exc}")
        yield b
        b.close()


def _page(browser):
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    page.add_init_script("localStorage.setItem('neuroforge.welcomed', 'true')")  # skip the first-visit dialog
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))
    return page, errors


def _studio_flow(page):
    page.click(".tab[data-tab=studio]")
    page.wait_for_selector("#compile-status.ok", timeout=20000)
    assert page.locator("#example-list button").count() == 12
    for name, block in (
        ("gnn_node_classifier", "class GATConv"),
        ("transformer_classifier", "class TransformerBlock"),
        ("pinn_fourier", "class FourierFeatures"),
        ("ode_classifier", "class ODEBlock"),
    ):
        page.click(f"#example-list button:text-is('{name}')")
        page.wait_for_selector("#compile-status.ok")
        page.wait_for_function(f"document.querySelector('#code').textContent.includes('{block}')")
    page.click("#example-list button:has-text('broken_skip')")
    page.wait_for_selector("#compile-status.bad")
    assert "NF0203" in page.inner_text("#diags .diag.error")
    page.click("#diags button:has-text('Apply fix')")
    page.wait_for_selector("#compile-status.ok")
    page.wait_for_function("document.querySelector('#code').textContent.includes('class Model(nn.Module)')")
    page.fill("#copilot-input", "small cnn for 4 classes of images")
    page.click("#btn-copilot")
    page.wait_for_function("document.querySelector('#copilot-log').textContent.includes('compiled')")
    page.fill("#copilot-input", "graph attention network for 3 classes, 10 nodes")
    page.click("#btn-copilot")
    page.wait_for_function("document.querySelector('#code').textContent.includes('class GATConv')")
    page.click(".tab[data-tab=guided]")
    assert page.is_hidden("#tab-studio")


def _guided_flow(page, sample: str, expect: str):
    page.select_option("#sample", sample)
    page.wait_for_function("!document.querySelector('#btn-train').disabled", timeout=30000)
    page.click("#btn-train")
    page.wait_for_selector("#result .verdict", timeout=240000)
    assert expect in page.inner_text("#result .verdict")
    return page.inner_text("#health")


def _research_flow(page, sample: str, budget: str = "60"):
    page.click(".tab[data-tab=research]")
    page.select_option("#rs-sample", sample)
    page.wait_for_function("!document.querySelector('#rs-start').disabled", timeout=30000)
    page.eval_on_selector(
        "#rs-budget", f"(e) => {{ e.value = '{budget}'; e.dispatchEvent(new Event('input')); }}"
    )
    page.click("#rs-start")
    page.wait_for_function(
        "+document.querySelector('#rs-ev-count').textContent > 0", timeout=60000
    )  # evidence arrives early
    page.wait_for_selector("#rs-final .tile", timeout=300000)
    assert page.locator("#rs-pipeline .step.done").count() >= 5
    assert page.locator("#rs-feed .thought").count() > 3
    return page.inner_text("#rs-report")


def _chat(page, text: str, timeout: int = 240000) -> str:
    """Send one Assistant message and wait until the turn finishes; returns the reply's text."""
    page.click(".tab[data-tab=assistant]")
    n = page.locator(".as-msg.bot").count()
    page.fill(".as-box textarea", text)
    page.keyboard.press("Enter")
    page.wait_for_function(f"document.querySelectorAll('.as-msg.bot').length > {n}")
    page.wait_for_function("!document.querySelector('.as-send').classList.contains('stop')", timeout=timeout)
    return page.locator(".as-msg.bot").last.inner_text()


def _kaggle_files(d):
    import pandas as pd
    from sklearn.datasets import load_breast_cancer

    df = load_breast_cancer(as_frame=True).frame.iloc[:, [0, 1, 2, 7, 20, 27, 30]]
    df.insert(0, "id", range(len(df)))
    df.iloc[:450].to_csv(d / "train.csv", index=False)
    df.iloc[450:].drop(columns="target").to_csv(d / "test.csv", index=False)
    pd.DataFrame({"id": df.id[450:], "target": 0.5}).to_csv(d / "sample_submission.csv", index=False)
    return [d / "train.csv", d / "test.csv", d / "sample_submission.csv"]


def _assistant_flow(page):
    page.click(".tab[data-tab=assistant]")
    assert page.locator(".as-card").count() == 6  # welcome suggestions
    reply = _chat(page, "Build a small CNN for 4 classes of images and show me the code")
    assert "convolutional network" in reply and "class Model(nn.Module)" in reply
    assert page.locator(".as-msg.bot").last.locator(".as-step.ok").count() == 3
    reply = _chat(page, "make it deeper and use GELU")
    assert "still compiles" in reply
    reply = _chat(page, "load the broken_skip example and fix it")
    assert "compiles now" in reply and page.locator(".as-msg.bot").last.locator(".as-step.fail").count() == 0
    reply = _chat(page, "what is overfitting?")
    assert "memorised" in reply
    reply = _chat(page, "train on the churn sample")
    assert "baseline" in reply and page.locator(".as-msg.bot").last.locator(".nf-chart").count() >= 1
    assert "churn.csv" in page.inner_text(".as-ws")
    reply = _chat(page, "run competition mode, quick")
    assert "Honest cross-validated" in reply and "practice rows" in reply
    assert page.locator(".as-msg.bot").last.locator(".as-plan").count() == 1
    _chat(page, "/code")  # slash command
    assert page.locator(".as-list .as-item").count() == 1  # the conversation was saved
    page.click(".as-new")
    assert page.locator(".as-card").count() == 6


def _studio_ux(page):
    page.click(".tab[data-tab=studio]")
    before = page.inner_text("#graph-stats")
    page.fill("#palette-search", "gcnconv")
    page.keyboard.press("Enter")
    assert page.inner_text("#graph-stats") != before
    page.click("#canvas", position={"x": 500, "y": 600})
    page.keyboard.press("Control+z")
    assert page.inner_text("#graph-stats") == before
    page.keyboard.press("Control+Shift+z")
    assert page.inner_text("#graph-stats") != before
    page.keyboard.press("Control+z")
    page.keyboard.press("?")
    page.wait_for_selector(".modal")
    page.keyboard.press("Escape")
    assert page.locator(".modal").count() == 0
    page.click("#btn-theme")
    assert page.eval_on_selector("html", "e => e.dataset.theme") in ("light", "dark")


def test_static_bundle_in_chrome(browser):
    page, errors = _page(browser)
    page.goto((ROOT / "site" / "index.html").as_uri())
    assert page.is_visible("#mode-banner")
    assert page.is_visible("#tab-assistant")  # the Assistant is the landing tab
    _assistant_flow(page)
    _studio_ux(page)
    _studio_flow(page)
    health = _guided_flow(page, "churn_leaky", "baseline")
    assert "refund_issued" in health and "split by time" in health
    assert page.locator("#result a.dl").count() == 6
    with page.expect_download() as dl:
        page.click("#result a.dl:has-text('predict.py')")
    assert dl.value.suggested_filename == "predict.py"
    _guided_flow(page, "houses", "R²")
    page.click(".tab[data-tab=runs]")
    page.wait_for_selector("#runs-table tbody tr")
    assert page.locator("#runs-table tbody tr").count() == 3  # two Guided runs + one from the Assistant
    report = _research_flow(page, "churn")
    assert "Greedy" in page.inner_text("#rs-feed") and "References" in report
    report = _research_flow(page, "glyphic_translation")
    assert "Python app" in report and "MBR" in page.inner_text("#rs-plan")
    page.reload()  # the Studio graph survives a reload (autosave)
    page.wait_for_selector("#compile-status.ok")
    assert page.inner_text("#graph-stats")
    assert not errors, errors


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.mark.slow
def test_server_app_in_chrome(browser, tmp_path):
    port = _free_port()
    env = {**os.environ, "NEUROFORGE_HOME": str(tmp_path)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "neuroforge.server.app:app", "--port", str(port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        import urllib.request

        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        page, errors = _page(browser)
        page.goto(f"http://127.0.0.1:{port}/")
        assert page.is_hidden("#mode-banner")
        reply = _chat(page, "run a GNN on the karate club")
        assert "carries real signal" in reply and page.locator(".nf-bars").count() >= 1
        reply = _chat(page, "learn the unknown damping from noisy measurements")
        assert "recovered the unknown constant" in reply
        page.set_input_files(".as-box input[type=file]", [str(p) for p in _kaggle_files(tmp_path)])
        reply = _chat(page, "make a kaggle submission with AUC, quick")
        assert "submission.csv" in reply and "ready" in reply
        assert page.locator(".as-msg.bot").last.locator("a.dl:has-text('submission.csv')").count() == 1
        _studio_flow(page)
        health = _guided_flow(page, "churn_leaky", "HistGradientBoosting")
        assert "refund_issued" in health
        assert page.locator("#result a.dl:has-text('ONNX')").count() == 1
        report = _research_flow(page, "support_tickets", "45")
        assert "TF-IDF" in report and page.locator("#rs-final a.dl:has-text('REPORT.md')").count() == 1
        assert not errors, errors
    finally:
        proc.terminate()
        proc.wait(timeout=10)
