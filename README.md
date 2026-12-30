# Football Stats

Explore Real Madrid’s 2025–26 matches in Streamlit. Compare wins with draws and losses, inspect correlations, and evaluate models for goal difference or win prediction. The app reads [the match CSV](real_madrid_2025_26.csv) directly; no notebook or data download is required.

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the repository root:

```sh
uv sync --locked
uv run --locked streamlit run app.py
```

Open <http://localhost:8501>. uv manages Python 3.13 and the project’s .venv. No Conda activation is needed. If you want to keep an older .venv, move it aside before syncing; uv can replace incompatible environments.

## Notebooks

To launch Jupyter with the plotting and data collection packages included:

```sh
uv run --locked --group notebooks jupyter notebook notebooks/
```

For VS Code, run `uv sync --locked --group notebooks` and select the project’s .venv as the notebook kernel. A plain `uv sync` removes notebook-only dependencies.

## Streamlit Community Cloud

Deploy from the repository root with `app.py` as the entry point and Python **3.13** in Advanced settings. Commit [pyproject.toml](pyproject.toml), [uv.lock](uv.lock), the match CSV, and both local match modules alongside the app. [Community Cloud detects uv.lock](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) and uses uv.

Use `uv add PACKAGE` for app dependencies or `uv add --group notebooks PACKAGE` for notebook tools. Commit the updated manifest and lockfile together.
