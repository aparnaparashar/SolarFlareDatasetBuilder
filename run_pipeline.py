"""
run_pipeline.py
----------------
Top-level orchestrator for the SolarFlareDatasetBuilder pipeline.

Pipeline stage contract
========================
Every stage module (extract.py, solexs_reader.py, hel1os_reader.py,
quality_checks.py, denoise.py, synchronize.py, feature_engineering.py,
flare_labeling.py, dataset_builder.py, split_dataset.py) exposes a class
with the SAME interface so this orchestrator can chain them generically:

    class SomeStage:
        def __init__(self, config: dict): ...
        def execute(self, context: dict) -> dict: ...

`context` is a plain dict that flows through the whole pipeline. Each
stage reads whatever keys it needs from context (falling back to config
defaults if a key is missing) and writes back the paths / objects it
produced, e.g.:

    context = {
        "solexs_raw_zip": Path(...),
        "solexs_extracted_dir": Path(...),
        "solexs_dataframe": pd.DataFrame(...),
        "hel1os_dataframe": pd.DataFrame(...),
        "synchronized_dataframe": pd.DataFrame(...),
        "feature_matrix_path": Path(...),
        "master_dataset_path": Path(...),
        "train_path": Path(...),
        "validation_path": Path(...),
        "test_path": Path(...),
    }

This keeps every module independently testable (one responsibility per
file) while letting run_pipeline.py stay a thin conductor with no
domain logic of its own, per the project's design requirements.

Failure handling
================
If a stage raises an exception, the orchestrator logs it with full
traceback, marks the stage as FAILED in the run summary, and (depending
on --stop-on-error) either halts the pipeline or skips to the next
stage that can still run without the failed stage's output. Corrupted
individual *files* (e.g. one bad daily SoLEXS zip) are expected to be
handled INSIDE each stage (per spec: "Log errors and continue processing
when a file is corrupted") -- run_pipeline.py only handles whole-STAGE
failures.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import yaml

# --------------------------------------------------------------------- #
# Stage imports
#
# These modules are expected to live in src/ alongside this file, each
# implementing the execute(context) -> context contract described above.
# Until a given module is implemented, importing it will raise
# ImportError/ModuleNotFoundError -- the orchestrator catches this per
# stage and reports it clearly rather than crashing on the first
# `import` line, so partially-built checkouts still run whatever stages
# already exist.
# --------------------------------------------------------------------- #

sys.path.insert(0, str(Path(__file__).resolve().parent))

STAGE_IMPORT_ERRORS: dict[str, str] = {}


def _try_import(module_path: str, class_name: str):
    try:
        module = __import__(module_path, fromlist=[class_name])
        return getattr(module, class_name)
    except Exception as exc:  # noqa: BLE001 - we want to catch and report anything
        STAGE_IMPORT_ERRORS[class_name] = f"{type(exc).__name__}: {exc}"
        return None


RecursiveExtractor = _try_import("src.extract", "RecursiveExtractor")
SolexsReader = _try_import("src.solexs_reader", "SolexsReader")
HEL1OSReader = _try_import("src.hel1os_reader", "HEL1OSReader")
Synchronizer = _try_import("src.synchronize", "Synchronizer")
QualityChecker = _try_import("src.quality_checks", "QualityChecker")
Denoiser = _try_import("src.denoise", "Denoiser")
FeatureEngineer = _try_import("src.feature_engineering", "FeatureEngineer")
FlareLabeler = _try_import("src.flare_labeling", "FlareLabeler")
DatasetBuilder = _try_import("src.dataset_builder", "DatasetBuilder")

from src.split_dataset import DatasetSplitter  # this one is implemented


# --------------------------------------------------------------------- #
# Stage bookkeeping
# --------------------------------------------------------------------- #
@dataclass
class StageResult:
    name: str
    status: str  # "success" | "failed" | "skipped"
    duration_seconds: float = 0.0
    error: Optional[str] = None


@dataclass
class StageSpec:
    name: str
    factory: Optional[Callable]  # class reference, or None if import failed
    enabled: bool = True


@dataclass
class PipelineRunSummary:
    started_at: str
    finished_at: str = ""
    stages: list = field(default_factory=list)

    def add(self, result: StageResult):
        self.stages.append(result)

    def print_summary(self, logger: logging.Logger):
        logger.info("=" * 70)
        logger.info("PIPELINE RUN SUMMARY")
        logger.info("=" * 70)
        for s in self.stages:
            marker = {"success": "OK", "failed": "FAIL", "skipped": "SKIP"}.get(s.status, "?")
            logger.info("[%-4s] %-22s %6.2fs %s", marker, s.name, s.duration_seconds,
                        f"- {s.error}" if s.error else "")
        logger.info("=" * 70)


# --------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------- #
class Pipeline:
    def __init__(self, config: dict, logger: logging.Logger, stop_on_error: bool = True,
                 only_stages: Optional[list] = None, skip_stages: Optional[list] = None):
        self.config = config
        self.logger = logger
        self.stop_on_error = stop_on_error
        self.only_stages = set(only_stages) if only_stages else None
        self.skip_stages = set(skip_stages) if skip_stages else set()

        self.stage_specs: list[StageSpec] = [
            StageSpec("extract", RecursiveExtractor),
            StageSpec("solexs_reader", SolexsReader),
            StageSpec("hel1os_reader", HEL1OSReader),
            StageSpec("synchronize", Synchronizer),
            StageSpec("quality_checks", QualityChecker),
            StageSpec("denoise", Denoiser),
            StageSpec("feature_engineering", FeatureEngineer),
            StageSpec("flare_labeling", FlareLabeler),
            StageSpec("dataset_builder", DatasetBuilder),
            StageSpec("split_dataset", DatasetSplitter),
        ]

    def _should_run(self, stage_name: str) -> bool:
        if stage_name in self.skip_stages:
            return False
        if self.only_stages is not None and stage_name not in self.only_stages:
            return False
        return True

    def run(self) -> PipelineRunSummary:
        summary = PipelineRunSummary(started_at=datetime.now(timezone.utc).isoformat())
        context: dict = {}

        for spec in self.stage_specs:
            if not self._should_run(spec.name):
                self.logger.info("Skipping stage '%s' (excluded by CLI flags)", spec.name)
                summary.add(StageResult(spec.name, "skipped"))
                continue

            if spec.factory is None:
                err = STAGE_IMPORT_ERRORS.get(spec.name, "module not implemented yet")
                self.logger.warning(
                    "Skipping stage '%s': not available yet (%s)", spec.name, err
                )
                summary.add(StageResult(spec.name, "skipped", error=err))
                continue

            self.logger.info("-" * 70)
            self.logger.info("Starting stage: %s", spec.name)
            start = time.monotonic()
            try:
                stage_instance = spec.factory(self.config)
                context = stage_instance.execute(context)
                duration = time.monotonic() - start
                self.logger.info("Stage '%s' completed in %.2fs", spec.name, duration)
                summary.add(StageResult(spec.name, "success", duration))
            except Exception as exc:  # noqa: BLE001
                duration = time.monotonic() - start
                self.logger.error(
                    "Stage '%s' FAILED after %.2fs: %s", spec.name, duration, exc
                )
                self.logger.debug(traceback.format_exc())
                summary.add(StageResult(spec.name, "failed", duration, error=str(exc)))
                if self.stop_on_error:
                    self.logger.error("stop_on_error=True -> halting pipeline.")
                    break
                else:
                    self.logger.warning(
                        "stop_on_error=False -> continuing with next stage "
                        "(downstream stages may fail if they depend on this output)."
                    )

        summary.finished_at = datetime.now(timezone.utc).isoformat()
        return summary


# --------------------------------------------------------------------- #
# Logging / config setup
# --------------------------------------------------------------------- #
def setup_logging(log_dir: Path, level: str = "INFO") -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"pipeline_{timestamp}.log"

    logger = logging.getLogger("SolarFlareDatasetBuilder")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(fmt)
    logger.addHandler(console_handler)

    logger.info("Logging to %s", log_file)
    return logger


def load_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    if not config:
        raise ValueError(f"Config file at {config_path} is empty or invalid.")
    return config


def ensure_directories(config: dict) -> None:
    """Create every directory declared under config['paths'] if missing."""
    for key, value in config.get("paths", {}).items():
        if isinstance(value, str) and ("dir" in key or key.endswith("_dir")):
            Path(value).mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the SolarFlareDatasetBuilder end-to-end preprocessing pipeline."
    )
    parser.add_argument("--config", type=str, default="config/config.yaml",
                         help="Path to config.yaml")
    parser.add_argument("--log-level", type=str, default="INFO",
                         choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--stop-on-error", dest="stop_on_error", action="store_true",
                         default=True, help="Halt the pipeline on the first failed stage (default).")
    parser.add_argument("--continue-on-error", dest="stop_on_error", action="store_false",
                         help="Keep running remaining stages even if one fails.")
    parser.add_argument("--only", nargs="*", default=None,
                         help="Run only these stage names, e.g. --only feature_engineering flare_labeling")
    parser.add_argument("--skip", nargs="*", default=None,
                         help="Skip these stage names, e.g. --skip denoise")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = Path(args.config)
    config = load_config(config_path)

    log_dir = Path(config.get("paths", {}).get("logs_dir", "logs"))
    logger = setup_logging(log_dir, level=args.log_level)

    logger.info("Loaded config from %s", config_path)
    ensure_directories(config)

    if STAGE_IMPORT_ERRORS:
        logger.warning(
            "%d stage module(s) could not be imported and will be skipped: %s",
            len(STAGE_IMPORT_ERRORS), list(STAGE_IMPORT_ERRORS.keys())
        )

    pipeline = Pipeline(
        config=config,
        logger=logger,
        stop_on_error=args.stop_on_error,
        only_stages=args.only,
        skip_stages=args.skip,
    )

    summary = pipeline.run()
    summary.print_summary(logger)

    failed = [s for s in summary.stages if s.status == "failed"]
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()