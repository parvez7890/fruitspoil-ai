from pathlib import Path

import yaml

import fruitspoil

ROOT = Path(__file__).resolve().parents[1]


def test_package_imports() -> None:
    assert fruitspoil.__version__ == "0.1.0"


def test_required_directories_exist() -> None:
    required = [
        "configs",
        "data/public_sandbox",
        "data/controlled_lab",
        "data/commercial_pilot",
        "docs/research",
        "docs/data_dictionary",
        "docs/protocols",
        "src/fruitspoil/ingestion",
        "src/fruitspoil/validation",
        "src/fruitspoil/cleaning",
        "src/fruitspoil/synchronization",
        "src/fruitspoil/features",
        "src/fruitspoil/preparation",
        "src/fruitspoil/reporting",
        "tests",
        "notebooks",
        "reports",
        "scripts",
    ]
    for relative_path in required:
        assert (ROOT / relative_path).is_dir(), relative_path


def test_configuration_files_exist_and_parse() -> None:
    for relative_path in ("configs/data.yaml", "configs/sensors.yaml"):
        config_path = ROOT / relative_path
        assert config_path.is_file()
        with config_path.open(encoding="utf-8") as file:
            parsed = yaml.safe_load(file)
        assert isinstance(parsed, dict)


def test_expected_package_modules_exist() -> None:
    modules = [
        "ingestion",
        "validation",
        "cleaning",
        "synchronization",
        "features",
        "preparation",
        "reporting",
    ]
    package_dir = ROOT / "src" / "fruitspoil"
    for module in modules:
        assert (package_dir / module / "__init__.py").is_file(), module
