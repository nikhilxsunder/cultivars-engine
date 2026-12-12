## Summary

<!-- Describe what this PR does and why. -->

## Related Issues / Discussions

<!-- e.g. Related to #123. Closing keywords only take effect on merge to main, so also link the issue in the sidebar. -->

## Type of Change

- [ ] Bug fix
- [ ] Numerical correctness fix
- [ ] New or changed primitive (`_core`)
- [ ] New or changed model machinery (`_internals`)
- [ ] Change to a public module (`exceptions`, `summary`, `typing`)
- [ ] Performance improvement
- [ ] Documentation update
- [ ] Refactor / internal change
- [ ] CI / tooling / packaging

## Package Boundary

<!-- cultivars imports several hundred private names from the engine. See CONTRIBUTING.md, "Changes That Cross the Package Boundary". -->

- [ ] Touches no name cultivars uses and does not alter numerical output
- [ ] Renames, moves, removes or changes the signature or behavior of a name cultivars uses
- [ ] Changes `exceptions`, `summary` or `typing`, which are public API of cultivars

If it crosses the boundary, link the paired cultivars pull request and list the old and new spellings:

<!-- e.g. "_core._transforms._difference -> _core._transforms._diff; cultivars#123 adapts and bumps the pin" -->

## Layering

<!-- The rules in CONTRIBUTING.md under "Layering Rules". Tick what applies. -->

- [ ] Imports run downward only: `_core` does not import from `_internals`, and nothing imports from `cultivars`
- [ ] `_core` symbols know nothing about a model
- [ ] New modules, functions and classes in both layers carry a leading underscore
- [ ] Results and records are frozen dataclasses with every field annotated and documented
- [ ] `pandas` and `polars` are imported lazily, never at module import time
- [ ] MIT header present on any new `.py` file
- [ ] N/A: this PR does not touch library code

## How to Test

<!-- Provide concrete steps / commands for reviewers. -->

```bash
# Docstring examples that run without cultivars
uv run pytest --doctest-modules src/cultivars_engine \
  --ignore=src/cultivars_engine/exceptions.py \
  --ignore=src/cultivars_engine/summary.py \
  --ignore=src/cultivars_engine/_internals/_posteriors.py

# Against a cultivars checkout beside this one (see CONTRIBUTING.md)
cd ../cultivars && uv pip install -e ../cultivars-engine
uv run --no-sync pytest --doctest-modules src/cultivars
```

Result of the cultivars run (commit, and pass and fail counts before and after):

<!-- Required for any change to behavior. -->

## Checklist

- [ ] `uv run ruff check src`, `uv run ruff format --check src` and `uv run ty check src` all pass
- [ ] Docstring examples import from `cultivars_engine`, not from `cultivars`
- [ ] Docstrings updated (Google style) if behavior or a signature changed
- [ ] `CHANGELOG` updated, listing every renamed, moved or removed name, private ones included
- [ ] Commits are signed off (DCO: `git commit -s`)
- [ ] Pull request is opened against `dev`
- [ ] No unexpected changes to generated files (cache, lockfile churn, etc.)

## Additional Context

<!-- Anything reviewers should know: references implemented (with citation), known limitations, follow-up work. -->
