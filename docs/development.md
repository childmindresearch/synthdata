# Development guide

## Environment and checks

```bash
uv sync --group dev
uv run pre-commit install   # once: formatting, and refuses to commit data files
uv run pytest -m "not integration and not slow and not network"
uv run --with catboost==1.2.10 pytest tests/integration -m "integration and not slow and not regression"
uv run ruff check .
uv run ruff format --check .
uv run ty check             # type check; only errors fail, see [tool.ty] in pyproject.toml
```

- [ty](https://docs.astral.sh/ty/) is also a language server: its editor extension (VS Code: "ty" by Astral) shows type errors as you type.
- After a dependency or submodule update, run the golden test (`uv run --with catboost==1.2.10 pytest tests/integration -m regression`), which flags any metric that moved. See the [integration test guide](../tests/integration/README.md).
- Tests are under [`tests/`](../tests/). `pyproject.toml` lists the test markers and dependency extras.

## Repository layout

| Folder | Contents |
| --- | --- |
| [`synthdata/`](../synthdata/) | Pipeline implementation |
| [`scripts/`](../scripts/) | Command-line entry points |
| [`configs/`](../configs/) | Example configurations (Hepatitis, simulated data, LORIS). The simulated and LORIS datasets are not distributed with the repository. |
| [`docs/`](.) | [User manual](user-manual.md), [metrics guide](metrics-guide.md), [verification record](verification.md) |
| [`tests/`](../tests/) | Unit and integration tests |
| [`notebooks/`](../notebooks/) | Optional exploratory work |

Older notebooks, an exploratory imputation benchmark and notes on removed code are listed in [older and exploratory code](legacy.md). They are not part of the supported pipeline.
