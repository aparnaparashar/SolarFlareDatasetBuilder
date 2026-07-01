"""
extract.py
----------
Recursive extraction engine for nested archives of arbitrary depth.

SoLEXS archives are structured as:
    outer .zip -> daily .zip -> SDD1/SDD2 -> *.lc.gz / *.gti.gz / *.pi.gz

HEL1OS archives are structured as:
    YYYY/MM/DD/HLS_xxxxx/{cdte,czt,events,aux}/*.fits (sometimes zipped)

Rather than hardcoding a fixed number of unwrap steps, RecursiveExtractor
loops: "find any .zip or .gz under this tree -> extract it in place ->
delete the archive -> search again" until a full pass finds nothing left
to extract. This makes the extractor agnostic to how many nesting levels
exist in a given archive version.
"""

from __future__ import annotations

import gzip
import shutil
import zipfile
from pathlib import Path
from typing import List, Optional

from src.logger import get_logger

log = get_logger(__name__)


class RecursiveExtractor:
    """Recursively unwraps nested .zip / .gz archives under a directory tree."""

    def __init__(
        self,
        config: Optional[dict] = None,
        archive_extensions: List[str] = None,
        delete_archives_after_extract: bool = True,
        max_iterations: int = 25,
    ):
        self.config = config or {}
        paths_cfg = self.config.get("paths", {}) if isinstance(self.config, dict) else {}
        self.raw_solexs_dir = Path(paths_cfg.get("raw_solexs", "data/raw/solexs"))
        self.raw_hel1os_dir = Path(paths_cfg.get("raw_hel1os", "data/raw/hel1os"))
        self.output_root = Path(paths_cfg.get("extracted", "data/extracted"))
        self.archive_extensions = [e.lower() for e in (archive_extensions or [".zip", ".gz"])]
        self.delete_archives_after_extract = delete_archives_after_extract
        self.max_iterations = max_iterations

    def execute(self, context: dict) -> dict:
        solexs_dest = Path(context.get("solexs_extracted_dir") or self.output_root / "solexs")
        hel1os_dest = Path(context.get("hel1os_extracted_dir") or self.output_root / "hel1os")
        solexs_dest.mkdir(parents=True, exist_ok=True)
        hel1os_dest.mkdir(parents=True, exist_ok=True)

        self.extract_tree(str(self.raw_solexs_dir), str(solexs_dest))
        self.extract_tree(str(self.raw_hel1os_dir), str(hel1os_dest))

        context.update(
            {
                "extracted_dir": self.output_root,
                "solexs_extracted_dir": solexs_dest,
                "hel1os_extracted_dir": hel1os_dest,
            }
        )
        return context

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def extract_tree(self, source_dir: str, dest_dir: str) -> Path:
        """
        Copy `source_dir` contents into `dest_dir` (if not already there)
        and recursively extract every nested archive found, regardless of
        depth, until no .zip/.gz files remain.

        Returns the destination path.
        """
        source_path = Path(source_dir)
        dest_path = Path(dest_dir)
        dest_path.mkdir(parents=True, exist_ok=True)

        if not source_path.exists():
            log.warning("Source directory does not exist: %s", source_path)
            return dest_path

        self._stage_source_into_dest(source_path, dest_path)

        for iteration in range(1, self.max_iterations + 1):
            archives = self._find_archives(dest_path)
            if not archives:
                log.info(
                    "Extraction complete for %s after %d iteration(s). No archives remain.",
                    dest_path, iteration - 1,
                )
                break

            log.info("Iteration %d: found %d archive(s) to extract under %s",
                      iteration, len(archives), dest_path)

            for archive in archives:
                self._extract_one(archive)
        else:
            remaining = self._find_archives(dest_path)
            if remaining:
                log.warning(
                    "Reached max_iterations=%d with %d archive(s) still unextracted "
                    "(possible circular/self-referential archive). Leaving as-is.",
                    self.max_iterations, len(remaining),
                )

        return dest_path

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _stage_source_into_dest(self, source_path: Path, dest_path: Path) -> None:
        """Copy top-level raw archives/files into the extraction workspace
        without disturbing the read-only raw data directory."""
        for item in source_path.iterdir():
            target = dest_path / item.name
            if target.exists():
                continue
            try:
                if item.is_dir():
                    shutil.copytree(item, target)
                else:
                    shutil.copy2(item, target)
            except Exception as exc:  # noqa: BLE001
                log.error("Failed staging %s -> %s: %s", item, target, exc)

    def _find_archives(self, root: Path) -> List[Path]:
        found = []
        for ext in self.archive_extensions:
            found.extend(root.rglob(f"*{ext}"))
        # De-duplicate and ignore anything already flagged as processed
        return sorted(set(found))

    def _extract_one(self, archive_path: Path) -> None:
        if not archive_path.exists():
            return  # may have been removed by a prior nested extraction

        suffix = archive_path.suffix.lower()
        try:
            if suffix == ".zip":
                self._extract_zip(archive_path)
            elif suffix == ".gz":
                self._extract_gz(archive_path)
            else:
                log.debug("Skipping unsupported archive type: %s", archive_path)
                return
        except (zipfile.BadZipFile, OSError, gzip.BadGzipFile) as exc:
            log.error("Corrupted or unreadable archive %s: %s. Skipping.", archive_path, exc)
            return

        if self.delete_archives_after_extract:
            try:
                archive_path.unlink()
            except OSError as exc:
                log.warning("Could not delete archive %s: %s", archive_path, exc)

    def _extract_zip(self, zip_path: Path) -> None:
        extract_to = zip_path.parent / zip_path.stem
        extract_to.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_to)
        log.info("Extracted ZIP %s -> %s", zip_path.name, extract_to)

    def _extract_gz(self, gz_path: Path) -> None:
        # .lc.gz -> .lc, .gti.gz -> .gti, .pi.gz -> .pi, generic .gz -> stem
        out_path = gz_path.with_suffix("")
        try:
            with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
            log.info("Extracted GZ %s -> %s", gz_path.name, out_path.name)
        except gzip.BadGzipFile as exc:
            log.error("Bad gzip file %s: %s", gz_path, exc)
            raise