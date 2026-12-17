# Contributing

Contributions to **Rheometry by Computing** should start from a concrete rheological measurement question, declare all assumptions and SI conventions explicitly (matching [docs/notation.md](docs/notation.md)), and verify every working equation or correction against an independent analytical, numerical, or conservation reference.

## Architecture rules

1. **Pure-NumPy core:** The 20 measurement and instrument modules in `rheometrics/` must depend on **NumPy and the Python standard library alone**. Independent numerical solvers belong in `rheometrics/reference.py` (SciPy) and figure styling belongs in `rheometrics/plotting.py` (Matplotlib); both are imported lazily from `rheometrics/__init__.py`.
2. **Figures and animations:** Draw notebook figures through `rheometrics.plotting` (`use_style`, `figure`, `panel_label`, `slope_triangle`, `palette`, `COLORS`, `JOSEY_CMAP`), which implements the 14-stop colormap adapted from Josey et al. (*Nature* 636, 635–639, 2024) at 180 DPI.
3. **Synthetic data and math hygiene:** Keep synthetic datasets and random seeds (`np.random.default_rng(...)`) explicit in code and captions. Use `\mathrm{...}` instead of `\operatorname{...}` and `^{\ast}` instead of bare `^*` so GitHub Markdown and Jupyter Book 2 (MyST) render every equation identically.
4. **Notebook execution hygiene:** Store every notebook in `notebooks/` and `solutions/` freshly executed with globally unique cell IDs, zero stderr/error outputs, stripped `cell.metadata.execution` timing blocks, and no leaked `language_info.version`.

## Local development setup

```bash
pip install -e ".[dev,book]"
```

## Required verification suite

Run the full quality gate before opening a pull request:

```bash
ruff check .
pytest -W error -q
python scripts/make_gallery.py
python scripts/make_animations.py
BASE_URL=/rheometry-by-computing jupyter-book build --html
```
