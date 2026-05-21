import argparse
import fnmatch
import importlib
import os
import re
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import xmltodict
from git import Repo
from git.exc import GitCommandError
import lizard


# ---------------------------------------------------------------------------
# DE model weights learned from BugsInPy via learn_risk_weights.py.
# Normalized to sum to 1; features are re-normalized per run against the
# current repository's data (min-max within the run).
# Calibrated on Python projects — retrain for other languages.
# ---------------------------------------------------------------------------
_DE_WEIGHTS = {
    "churn":      0.6613100614402639,
    "complexity": 0.28679290447082567,
    "lines":      0.02299900805407202,
    "coupling":   0.028898025847662493,
}


# ---------------------------------------------------------------------------
# Language support
# ---------------------------------------------------------------------------
_EXTENSION_TO_LANG = {
    '.py':   'python',
    '.java': 'java',
    '.c':    'c',
    '.h':    'c',
    '.cpp':  'cpp',
    '.cc':   'cpp',
    '.cxx':  'cpp',
    '.hpp':  'cpp',
    '.js':   'javascript',
    '.jsx':  'javascript',
    '.ts':   'typescript',
    '.tsx':  'tsx',
    '.go':   'go',
    '.rb':   'ruby',
    '.rs':   'rust',
}

_LANG_MODULE = {
    'python':     'tree_sitter_python',
    'java':       'tree_sitter_java',
    'c':          'tree_sitter_c',
    'cpp':        'tree_sitter_cpp',
    'javascript': 'tree_sitter_javascript',
    'typescript': 'tree_sitter_typescript',
    'tsx':        'tree_sitter_typescript',
    'go':         'tree_sitter_go',
    'ruby':       'tree_sitter_ruby',
    'rust':       'tree_sitter_rust',
}

_CALL_NODE_TYPES = {
    'python':     'call',
    'java':       'method_invocation',
    'c':          'call_expression',
    'cpp':        'call_expression',
    'javascript': 'call_expression',
    'typescript': 'call_expression',
    'tsx':        'call_expression',
    'go':         'call_expression',
    'ruby':       'call',
    'rust':       'call_expression',
}

_TRIVIAL_FUNCS = {
    'python': {
        'len', 'str', 'int', 'float', 'bool', 'list', 'dict', 'set', 'tuple',
        'range', 'enumerate', 'zip', 'sorted', 'reversed', 'sum', 'min', 'max',
        'abs', 'round', 'print', 'isinstance', 'hasattr', 'getattr', 'setattr',
        'open', 'close', 'read', 'write', 'append', 'extend', 'pop', 'remove',
        'keys', 'values', 'items', 'split', 'join', 'strip', 'replace', 'format',
        'type', 'super', 'property', 'staticmethod', 'classmethod',
    },
    'java': {
        'toString', 'equals', 'hashCode', 'getClass', 'notify', 'notifyAll', 'wait',
        'println', 'print', 'format', 'valueOf', 'parseInt', 'parseDouble',
        'length', 'size', 'isEmpty', 'contains', 'get', 'put', 'add', 'remove', 'clear',
    },
    'c': {
        'printf', 'fprintf', 'sprintf', 'snprintf', 'scanf', 'fscanf',
        'malloc', 'calloc', 'realloc', 'free', 'memcpy', 'memset', 'memmove',
        'strlen', 'strcpy', 'strncpy', 'strcmp', 'strncmp', 'strcat',
    },
    'cpp': {
        'printf', 'fprintf', 'malloc', 'free', 'memcpy', 'memset', 'strlen',
        'make_shared', 'make_unique', 'move', 'forward', 'swap',
        'begin', 'end', 'size', 'empty', 'push_back', 'emplace_back',
        'reserve', 'resize', 'clear', 'insert', 'erase', 'find',
    },
    'javascript': {
        'log', 'warn', 'error', 'info', 'debug',
        'toString', 'valueOf', 'parseInt', 'parseFloat', 'isNaN', 'isFinite',
        'push', 'pop', 'shift', 'unshift', 'splice', 'slice', 'concat',
        'map', 'filter', 'reduce', 'forEach', 'find', 'findIndex',
        'includes', 'indexOf', 'join', 'split', 'trim', 'replace',
        'stringify', 'parse',
    },
    'typescript': {
        'log', 'warn', 'error', 'info', 'debug',
        'toString', 'valueOf', 'parseInt', 'parseFloat',
        'push', 'pop', 'map', 'filter', 'reduce', 'forEach',
        'includes', 'indexOf', 'join', 'split', 'trim', 'replace',
    },
    'tsx': {
        'log', 'warn', 'error', 'toString', 'parseInt', 'parseFloat',
        'map', 'filter', 'reduce', 'forEach', 'includes',
    },
    'go': {
        'len', 'cap', 'make', 'new', 'append', 'copy', 'delete',
        'close', 'panic', 'recover', 'print', 'println',
    },
    'ruby': {
        'puts', 'print', 'p', 'raise', 'require', 'require_relative',
        'attr_accessor', 'attr_reader', 'attr_writer', 'include', 'extend',
    },
    'rust': {
        'println', 'print', 'eprintln', 'eprint', 'panic', 'assert',
        'assert_eq', 'assert_ne', 'format', 'unwrap', 'expect',
        'clone', 'iter', 'into_iter', 'collect', 'map', 'filter',
        'push', 'pop', 'len', 'is_empty',
    },
}

_EXCLUDE_DIRS = {
    '.venv', 'venv', '.git', '__pycache__',
    'node_modules', 'dist', 'build', 'target',
    '.gradle', 'vendor',
}

_parser_cache = {}


# -----------------------------
# COUPLING ANALYSIS
# -----------------------------
def _get_parser(lang):
    """Load and cache a tree-sitter Parser for lang. Returns None if the package is not installed."""
    if lang in _parser_cache:
        return _parser_cache[lang]

    module_name = _LANG_MODULE.get(lang)
    if module_name is None:
        _parser_cache[lang] = None
        return None

    try:
        from tree_sitter import Language, Parser
        module = importlib.import_module(module_name)
        if lang == 'typescript':
            language = Language(module.language_typescript())
        elif lang == 'tsx':
            language = Language(module.language_tsx())
        else:
            language = Language(module.language())
        _parser_cache[lang] = Parser(language)
    except Exception:
        _parser_cache[lang] = None

    return _parser_cache[lang]


def _get_call_name(node, lang):
    """Extract the called function's name from a call node. Returns None if not resolvable."""
    if lang == 'python':
        func = node.child_by_field_name('function')
        if func is None:
            return None
        if func.type == 'identifier':
            return func.text.decode('utf-8')
        if func.type == 'attribute':
            attr = func.child_by_field_name('attribute')
            return attr.text.decode('utf-8') if attr else None

    elif lang == 'java':
        name = node.child_by_field_name('name')
        return name.text.decode('utf-8') if name else None

    elif lang in ('c', 'cpp'):
        func = node.child_by_field_name('function')
        if func is None:
            return None
        if func.type == 'identifier':
            return func.text.decode('utf-8')
        if func.type in ('field_expression', 'qualified_identifier'):
            field = func.child_by_field_name('field')
            return field.text.decode('utf-8') if field else None

    elif lang in ('javascript', 'typescript', 'tsx'):
        func = node.child_by_field_name('function')
        if func is None:
            return None
        if func.type == 'identifier':
            return func.text.decode('utf-8')
        if func.type == 'member_expression':
            prop = func.child_by_field_name('property')
            return prop.text.decode('utf-8') if prop else None

    elif lang == 'go':
        func = node.child_by_field_name('function')
        if func is None:
            return None
        if func.type == 'identifier':
            return func.text.decode('utf-8')
        if func.type == 'selector_expression':
            field = func.child_by_field_name('field')
            return field.text.decode('utf-8') if field else None

    elif lang == 'ruby':
        method = node.child_by_field_name('method')
        return method.text.decode('utf-8') if method else None

    elif lang == 'rust':
        func = node.child_by_field_name('function')
        if func is not None:
            if func.type == 'identifier':
                return func.text.decode('utf-8')
            if func.type == 'field_expression':
                field = func.child_by_field_name('field')
                return field.text.decode('utf-8') if field else None
        method = node.child_by_field_name('method')
        return method.text.decode('utf-8') if method else None

    return None


def _collect_calls(node, lang, call_type, calls):
    if node.type == call_type:
        name = _get_call_name(node, lang)
        if name:
            calls.add(name)
    if lang == 'rust' and node.type == 'method_call_expression':
        name = _get_call_name(node, lang)
        if name:
            calls.add(name)
    for child in node.children:
        _collect_calls(child, lang, call_type, calls)


def count_function_calls(source_code, file_ext='.py'):
    """Count unique non-trivial function calls using tree-sitter. Returns 0 if the language
    package is not installed."""
    lang = _EXTENSION_TO_LANG.get(file_ext)
    if lang is None:
        return 0

    parser = _get_parser(lang)
    if parser is None:
        return 0

    try:
        tree = parser.parse(bytes(source_code, 'utf-8'))
    except Exception:
        return 0

    calls = set()
    _collect_calls(tree.root_node, lang, _CALL_NODE_TYPES[lang], calls)

    calls -= _TRIVIAL_FUNCS.get(lang, set())

    if lang == 'python':
        calls = {c for c in calls if not (c.startswith('__') and c.endswith('__'))}

    return len(calls)


def extract_function_source(file_path, start_line, end_line):
    """Extract source lines for a specific function."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        return ''.join(lines[start_line-1:end_line])
    except (IOError, IndexError):
        return ""


# -----------------------------
# PATTERN MATCHING
# -----------------------------
def _path_matches(rel_path, pattern):
    """Return True if rel_path matches pattern.

    Patterns without '/' are matched against the filename only, so
    'utils.py' matches 'src/requests/utils.py'. Patterns with '/' are
    matched against the full relative path.
    """
    if "/" not in pattern:
        return fnmatch.fnmatch(os.path.basename(rel_path), pattern)
    return fnmatch.fnmatch(rel_path, pattern)


# -----------------------------
# 1. COMPLEXITY (functions)
# -----------------------------
def extract_functions(repo_path, exclude_patterns=None, include_patterns=None):
    functions = []

    for root, dirs, files in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in _EXCLUDE_DIRS]

        for f in files:
            path = os.path.join(root, f)
            file_ext = os.path.splitext(f)[1]
            analysis = lizard.analyze_file(path)

            if not analysis.function_list:
                continue

            for func in analysis.function_list:
                rel_path = os.path.relpath(func.filename, repo_path).replace("\\", "/")
                if exclude_patterns and any(_path_matches(rel_path, p) for p in exclude_patterns):
                    continue
                if include_patterns and not any(_path_matches(rel_path, p) for p in include_patterns):
                    continue
                function_source = extract_function_source(func.filename, func.start_line, func.end_line)
                coupling = count_function_calls(function_source, file_ext)

                functions.append({
                    "file": rel_path,
                    "function_name": func.name,
                    "start": func.start_line,
                    "end": func.end_line,
                    "complexity": func.cyclomatic_complexity,
                    "lines": func.length,
                    "coupling": coupling
                })

    return pd.DataFrame(functions)


# -----------------------------
# 2. GIT BLAME CHURN (function-level)
# -----------------------------
def parse_blame_porcelain(blame_text):
    blame_rows = []
    current_commit = None
    current_author_time = None
    current_lineno = None

    for line in blame_text.splitlines():
        if line.startswith("\t"):
            if current_commit is None or current_lineno is None or current_author_time is None:
                continue
            blame_rows.append({
                "commit": current_commit,
                "line": current_lineno,
                "author_time": current_author_time,
            })
            continue

        if line.startswith("author-time "):
            current_author_time = int(line.split(" ", 1)[1])
            continue

        match = re.match(r"^([0-9a-f]{40}) \d+ (\d+) \d+", line)
        if match:
            current_commit = match.group(1)
            current_lineno = int(match.group(2))
            current_author_time = None

    return blame_rows


def extract_git_blame(repo_path, files=None, ref="HEAD"):
    repo = Repo(repo_path)
    blame_rows = []

    if files is None:
        files = []
        for root, dirs, filenames in os.walk(repo_path):
            dirs[:] = [d for d in dirs if d not in _EXCLUDE_DIRS]
            for f in filenames:
                if os.path.splitext(f)[1] in _EXTENSION_TO_LANG:
                    files.append(os.path.relpath(os.path.join(root, f), repo_path).replace("\\", "/"))

    for file in files:
        file_path = os.path.join(repo_path, file)
        if not os.path.exists(file_path):
            continue

        try:
            blame_text = repo.git.blame("--line-porcelain", ref, "--", file_path)
            for row in parse_blame_porcelain(blame_text):
                row["file"] = file.replace("\\", "/")
                blame_rows.append(row)
        except GitCommandError as e:
            if "no such path" in str(e) or "fatal" in str(e):
                continue
            raise

    return pd.DataFrame(blame_rows)


# -----------------------------
# 3. COVERAGE (file-level)
# -----------------------------
def extract_coverage(xml_path):
    with open(xml_path) as f:
        data = xmltodict.parse(f.read())

    rows = []

    packages = data["coverage"]["packages"]["package"]
    if not isinstance(packages, list):
        packages = [packages]

    for pkg in packages:
        classes = pkg["classes"]["class"]
        if not isinstance(classes, list):
            classes = [classes]

        for cls in classes:
            filename = cls["@filename"].replace("\\", "/")
            file_cov = float(cls["@line-rate"]) * 100
            rows.append({"file": filename, "coverage": file_cov})

    return pd.DataFrame(rows)


# -----------------------------
# 4. MAP CHURN → FUNCTIONS
# -----------------------------
def estimate_function_churn(functions_df, git_blame_df, max_age_days=365):
    def line_churn(author_time):
        age_days = (datetime.now(timezone.utc) - datetime.fromtimestamp(author_time, tz=timezone.utc)).days
        if age_days > max_age_days:
            return 0.0
        return (max_age_days - age_days) / max_age_days

    blame_by_file = {
        file: group
        for file, group in git_blame_df.groupby("file")
    }

    churn_values = []
    for _, function in functions_df.iterrows():
        blame = blame_by_file.get(function["file"])
        if blame is None or blame.empty:
            churn_values.append(0.0)
            continue

        function_blame = blame[
            (blame["line"] >= int(function["start"])) &
            (blame["line"] <= int(function["end"]))
        ]
        churn_values.append(function_blame["author_time"].apply(line_churn).sum())

    df = functions_df.copy()
    df["churn"] = churn_values
    return df


# -----------------------------
# 5. ATTACH COVERAGE
# -----------------------------
def attach_coverage(functions_df, coverage_df):
    return functions_df.merge(coverage_df, on="file", how="inner")


# -----------------------------
# 6. RISK MODEL
# -----------------------------
def compute_risk(df, weights=None, coverage_weight=None):
    """Score each method using learned or user-supplied weights.

    Each feature is min-max normalised against the current repository's
    data, then multiplied by the corresponding weight. If coverage_weight
    is given, a coverage penalty term is added:
    coverage_weight * (1 - coverage_n), so low-coverage functions score
    higher risk.
    """
    if weights is None:
        weights = _DE_WEIGHTS

    df = df.copy()

    def norm(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-9)

    df["risk_score"] = (
        weights["churn"]      * norm(df["churn"]) +
        weights["complexity"] * norm(df["complexity"]) +
        weights["lines"]      * norm(df["lines"]) +
        weights["coupling"]   * norm(df["coupling"])
    )

    if coverage_weight is not None:
        df["risk_score"] += coverage_weight * (1.0 - norm(df["coverage"]))
        df["coverage"] = df["coverage"].round(2)

    df["risk_score"] = df["risk_score"].round(3)
    return df.sort_values("risk_score", ascending=False)


# -----------------------------
# 7. MAIN PIPELINE
# -----------------------------
def run(repo_path, coverage_path=None, weights=None, coverage_weight=None, since=365, exclude_patterns=None, include_patterns=None):
    timings = {}

    start = time.time()
    print("Extracting functions...")
    funcs = extract_functions(repo_path, exclude_patterns=exclude_patterns, include_patterns=include_patterns)
    timings['extract_functions'] = time.time() - start
    print(f"  Done in {timings['extract_functions']:.2f}s\n")

    if funcs.empty:
        print("No functions found matching the given --include/--exclude patterns.")
        sys.exit(1)

    start = time.time()
    print("Extracting git blame churn...")
    churn = extract_git_blame(repo_path, files=funcs["file"].unique())
    timings['extract_git_blame'] = time.time() - start
    print(f"  Done in {timings['extract_git_blame']:.2f}s\n")

    start = time.time()
    print("Mapping churn...")
    funcs = estimate_function_churn(funcs, churn, max_age_days=since)
    timings['estimate_function_churn'] = time.time() - start
    print(f"  Done in {timings['estimate_function_churn']:.2f}s\n")

    if coverage_path is not None:
        start = time.time()
        print("Extracting coverage...")
        coverage = extract_coverage(coverage_path)
        timings['extract_coverage'] = time.time() - start
        print(f"  Done in {timings['extract_coverage']:.2f}s\n")

        start = time.time()
        print("Attaching coverage...")
        funcs = attach_coverage(funcs, coverage)
        timings['attach_coverage'] = time.time() - start
        print(f"  Done in {timings['attach_coverage']:.2f}s")
        print(f"  -> {len(funcs)} functions in covered files\n")

    start = time.time()
    print("Computing risk...")
    result = compute_risk(funcs, weights=weights, coverage_weight=coverage_weight)
    timings['compute_risk'] = time.time() - start
    print(f"  Done in {timings['compute_risk']:.2f}s\n")

    columns = ["function_name", "file", "churn", "complexity", "lines", "coupling", "risk_score"]
    if coverage_path is not None:
        columns.insert(5, "coverage")

    return result[columns], timings


# -----------------------------
# CLI
# -----------------------------
def _positive_int(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer (got {value})")
    return n


def _days_int(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive integer (got {value})")
    if n > 3650:
        raise argparse.ArgumentTypeError(f"must not exceed 3650 days (got {value})")
    return n


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Rank functions by fault risk using DE-learned weights "
            "(churn, complexity, lines, coupling)."
        )
    )
    parser.add_argument(
        "repo_path", nargs="?", default=".",
        help="Path to the repository root (default: current directory)",
    )
    parser.add_argument(
        "--coverage", metavar="XML",
        help="Path to a coverage.xml file",
    )
    parser.add_argument(
        "--coverage-weight", type=float, metavar="W",
        help=(
            "Weight for the coverage penalty term — required when --coverage is given. "
            "A value equal to a feature weight gives coverage the same influence as that feature."
        ),
    )
    parser.add_argument(
        "--weights", type=float, nargs=4, metavar=("churn", "complexity", "lines", "coupling"),
        help=(
            "Custom feature weights that must sum to 1. "
            "Order: churn complexity lines coupling. "
            "Example: --weights 0.4 0.3 0.2 0.1"
        ),
    )
    parser.add_argument(
        "--top", type=_positive_int, default=20, metavar="N",
        help="Number of highest-risk functions to display (default: 20)",
    )
    parser.add_argument(
        "--since", type=_days_int, default=365, metavar="DAYS",
        help="How many days back to count churn (default: 365, max: 3650)",
    )
    parser.add_argument(
        "--output", action="store_true",
        help="Write all methods with their data to hotspots_output.csv",
    )
    parser.add_argument(
        "--exclude", nargs="+", metavar="PATTERN",
        help="Exclude files matching these glob patterns (e.g. tests/* docs/*.py)",
    )
    parser.add_argument(
        "--include", nargs="+", metavar="PATTERN",
        help="Only analyse files matching these glob patterns (e.g. src/api/*)",
    )
    return parser


def print_config(args, weights, active_weights):
    print(f"repo_path:       {args.repo_path}")
    print(f"since:           {args.since} days")
    if args.exclude:
        for p in args.exclude:
            print(f"exclude:         {p}")
    if args.include:
        for p in args.include:
            print(f"include:         {p}")
    if args.coverage:
        print(f"coverage_path:   {args.coverage}")
        print(f"coverage_weight: {args.coverage_weight}")
    else:
        print("coverage:        disabled")
    source = "custom" if weights is not None else "default"
    print(f"weights ({source}):")
    for feat, w in active_weights.items():
        print(f"  {feat:<12} {w:.4f}")
    print()


def print_results(df, top_n, coverage_path):
    pd.set_option("display.max_rows", top_n + 10)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    label = "in covered files" if coverage_path else "across all files"
    print(f"TOP {top_n} HIGHEST RISK FUNCTIONS ({label})")
    print("=" * 80)
    print(df.head(top_n).to_string(index=False))


def print_timings(timings, total_time):
    print("\n" + "=" * 60)
    print("TIMING SUMMARY")
    print("=" * 60)
    for step, elapsed in timings.items():
        print(f"{step:.<40} {elapsed:>6.2f}s")
    print("-" * 60)
    print(f"{'Total':.<40} {total_time:>6.2f}s")
    print("=" * 60)


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if args.coverage and args.coverage_weight is None:
        parser.error("--coverage-weight is required when --coverage is provided")
    if args.coverage_weight is not None and not args.coverage:
        parser.error("--coverage-weight has no effect without --coverage")

    if args.weights is not None:
        total = sum(args.weights)
        if abs(total - 1.0) > 1e-6:
            parser.error(f"--weights must sum to 1.0 (got {total:.6f})")
        weights = dict(zip(["churn", "complexity", "lines", "coupling"], args.weights))
    else:
        weights = None

    active_weights = weights if weights is not None else _DE_WEIGHTS

    print_config(args, weights, active_weights)

    total_start = time.time()
    df, timings = run(
        args.repo_path,
        coverage_path=args.coverage,
        weights=weights,
        coverage_weight=args.coverage_weight,
        since=args.since,
        exclude_patterns=args.exclude,
        include_patterns=args.include,
    )
    total_time = time.time() - total_start

    total_functions = len(df)
    if args.top > total_functions:
        parser.error(f"--top {args.top} exceeds the number of available functions ({total_functions})")

    print_results(df, args.top, args.coverage)

    if args.output:
        out_path = "hotspots_output.csv"
        df.to_csv(out_path, index=False)
        print(f"\nOutput written to: {os.path.abspath(out_path)}  ({total_functions} methods)")

    print_timings(timings, total_time)
