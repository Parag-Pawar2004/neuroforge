# Sharing NeuroForge

There are two ways to let other people use NeuroForge.

## 1. Browser demo on GitHub Pages (free, zero install)

`site/index.html` is one self-contained file holding the Studio and Guided UI, the in-browser compiler
(`web/engine.js`, checked against the Python compiler in CI) and an in-browser trainer for tabular models.
Nothing is uploaded anywhere: data stays on the visitor's machine.

1. Push the repository to GitHub.
2. Open **Settings → Pages → Build and deployment** and set **Source** to **GitHub Actions**.
3. Push to `main` (or run the *Deploy browser demo to GitHub Pages* workflow by hand).
4. The demo is live at `https://<your-user>.github.io/<repo>/`.

You can also double-click `site/index.html` to run it locally with no server.

After changing anything in `web/` or `examples/`, rebuild the bundle (`python site/build.py`) and commit it;
`tests/test_web_engine.py::test_bundle_is_current` fails if you forget. After adding or changing an op, run
`python site/build.py --refresh` to regenerate `site/data.json` from the Python op registry.

What the browser demo does **not** do (the page says so): ONNX/`.pt2`/`.safetensors` export with the
equivalence proof, the gradient-boosting baseline (it uses logistic/linear regression), training CNN or
attention graphs, Integrated Gradients (it uses permutation importance), and the Claude copilot (it uses the
offline rule-based copilot). Models trained in the browser can be downloaded as `model.py` + `weights.json` +
`preprocessing.json` + `predict.py` and run in PyTorch; the weights reproduce the browser's predictions.

## 2. The full app on a server

The `Dockerfile` serves the complete app (FastAPI + PyTorch) and honours `$PORT`.

| Host | How |
|---|---|
| **Render** | `render.yaml` is a blueprint: open `https://render.com/deploy?repo=https://github.com/<user>/<repo>`. Use at least the *Starter* plan (PyTorch needs more than 512 MB of RAM). |
| **Hugging Face Spaces** | Create a *Docker* Space, push this repo to it, and add this front matter at the top of the Space's `README.md`: `---`, `sdk: docker`, `app_port: 8000`, `---`. |
| **Fly.io / Railway / any VM** | `docker build -t neuroforge . && docker run -p 8000:8000 -e PORT=8000 neuroforge` |
| **Your machine** | `docker compose up`, or `pip install -e ".[server]" && neuroforge serve` |

Set `ANTHROPIC_API_KEY` to enable the Claude-backed copilot, the Claude web-search research agent and the Claude critic. Optional: `S2_API_KEY` (Semantic Scholar without the shared rate limit) and `OPENALEX_EMAIL` (OpenAlex polite pool). Research runs make outbound requests only to arXiv, OpenAlex, Semantic Scholar and the Anthropic API. The server has **no authentication**: anyone with
the URL can upload data and start training jobs. Put it behind your host's access controls before sharing the
link widely.
