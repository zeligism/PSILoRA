from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src", "tests", "scripts")
SCAN_EXTENSIONS = {".py", ".yaml", ".yml", ".sh"}

# Explicitly allow only intentional legacy references that enforce migration behavior.
ALLOWLIST = {
    "src/psilora_training_args.py": (
        "use_oplora",
        "use_oplora_proj",
        "use_oplora_fista",
        "use_oplora_scaled",
    ),
    "tests/test_adapter_config_resolution.py": (
        "--use_oplora_scaled",
        'adapter_optimizer="oplora_scaled"',
    ),
    "tests/test_optimizer_config_targets.py": (
        'importlib.import_module("src.oplora.optimizers")',
        'importlib.import_module("oplora.optimizers")',
        '"oplora.yaml"',
        '"oplora_proj.yaml"',
        '"oplora_fista.yaml"',
        '"oplora_vr.yaml"',
        '"scaled_oplora.yaml"',
    ),
}


def test_legacy_oplora_references_are_allowlisted_only() -> None:
    violations: list[str] = []

    for scan_dir in SCAN_DIRS:
        for path in (REPO_ROOT / scan_dir).rglob("*"):
            if not path.is_file() or path.suffix not in SCAN_EXTENSIONS:
                continue

            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel == "tests/test_legacy_name_allowlist.py":
                continue
            if "/_stashed/" in rel or rel.startswith("src/_stashed/"):
                continue
            allowed_snippets = ALLOWLIST.get(rel, ())

            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if "oplora" not in line and "OPLoRA" not in line:
                    continue
                if any(snippet in line for snippet in allowed_snippets):
                    continue
                violations.append(f"{rel}:{lineno}: {line.strip()}")

    assert not violations, (
        "Unexpected legacy OPLoRA names found outside allowlist:\n"
        + "\n".join(violations)
    )
