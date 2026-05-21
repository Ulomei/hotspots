# hotspots

A command-line tool that ranks functions in a Git repository by their estimated defect risk. It combines four metrics — time-decayed code churn, cyclomatic complexity, lines of code, and coupling — into a risk score using weights learned from the [BugsInPy](https://github.com/soarsmu/BugsInPy) benchmark of real-world Python bugs. Test coverage can optionally be added as a fifth signal with a user-supplied weight.

## Installation

```bash
pip install lizard gitpython pandas xmltodict tree-sitter tree-sitter-python
```

For other languages, install the corresponding tree-sitter grammar package (e.g. `tree-sitter-java`, `tree-sitter-javascript`). Coupling falls back to 0 for any language whose package is not installed; all other metrics still work.

Clone or download `hotspots.py` and run it directly — no package installation needed.

## Quick start

```bash
# Analyse the current directory
python hotspots.py

# Analyse a specific repository
python hotspots.py /path/to/repo

# Include test coverage from a coverage.xml report
python hotspots.py /path/to/repo --coverage coverage.xml --coverage-weight 0.1
```

## Flags

| Flag | Default | Description |
|------|---------|-------------|
| `repo_path` | `.` | Path to the repository root |
| `--coverage XML` | — | Path to a `coverage.xml` report (Cobertura format) |
| `--coverage-weight W` | — | Weight for the coverage penalty term; required when `--coverage` is given |
| `--weights W W W W` | learned | Custom weights for churn, complexity, lines, coupling — must sum to 1.0 |
| `--top N` | `20` | Number of highest-risk functions to print |
| `--since DAYS` | `365` | Churn window in days (max 3650) |
| `--output` | off | Write all functions and scores to `hotspots_output.csv` |
| `--include PATTERN` | — | Only analyse files matching the pattern(s) |
| `--exclude PATTERN` | — | Skip files matching the pattern(s) |

### Examples

```bash
# Show the top 50 riskiest functions
python hotspots.py --top 50

# Only churn from the last 90 days
python hotspots.py --since 90

# Analyse only the src/ directory, skip tests
python hotspots.py --include "src/*" --exclude "tests/*"

# Save all results to CSV
python hotspots.py --output

# Use custom weights
python hotspots.py --weights 0.5 0.2 0.2 0.1

# Full example with coverage
python hotspots.py /path/to/repo --coverage coverage.xml --coverage-weight 0.3 --top 30 --output
```

## How it works

1. **Static analysis** — [Lizard](https://github.com/terryyin/lizard) extracts every function with its cyclomatic complexity and line count. Coupling is counted as unique non-trivial outgoing function calls using [tree-sitter](https://github.com/tree-sitter/tree-sitter).

2. **Churn** — `git blame` timestamps are read for every line inside each function. Lines modified within the last `--since` days contribute a recency-weighted score; older lines contribute nothing.

3. **Coverage (optional)** — File-level line coverage is read from a Cobertura XML report and joined to the function list. Functions in uncovered files are excluded from the output when coverage is provided.

4. **Risk score** — Each metric is min-max normalised within the current repository and combined as a weighted sum. The default weights were learned from 6 195 methods across 17 Python projects using Differential Evolution optimising AUC. Under Leave-One-Project-Out evaluation the model achieves AUC 0.699 and Lift 1.96 — meaning the top 20% of the ranked list contains roughly twice as many real bugs as a random sample of the same size.

## Supported languages

Complexity and churn work for any language Lizard supports. Coupling uses tree-sitter and requires the language-specific grammar package to be installed:

| Language | Package |
|----------|---------|
| Python | `tree-sitter-python` |
| Java | `tree-sitter-java` |
| JavaScript | `tree-sitter-javascript` |
| TypeScript | `tree-sitter-typescript` |
| C / C++ | `tree-sitter-c` / `tree-sitter-cpp` |
| Go | `tree-sitter-go` |
| Ruby | `tree-sitter-ruby` |
| Rust | `tree-sitter-rust` |

## Notes

- The default weights were calibrated on Python projects from BugsInPy. Performance on other languages or codebases may differ; use `--weights` to supply your own if you have labelled data.
- `--coverage-weight` is on a different scale from the four base weights — a value of 0.3 gives coverage roughly the same influence as the churn weight. Start small and adjust based on how much you trust your test suite coverage.
- Directories such as `venv/`, `node_modules/`, `dist/`, and `build/` are automatically excluded.
