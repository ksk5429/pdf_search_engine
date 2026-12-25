"""One-shot ingest script for both PDF and Markdown corpora.

Runs the existing MD corpus (``literature_review/``) first — those files are already
converted and need no GROBID/MinerU. Then runs any new PDFs in ``new_pdf/`` through
the dual-backend pipeline.
"""

from __future__ import annotations

from pathlib import Path

from scholarpeer.config import get_settings
from scholarpeer.ingest.pipeline import IngestPipeline, list_pdfs
from scholarpeer.logging import get_logger

log = get_logger(__name__)


def main() -> int:
    settings = get_settings()

    tasks: list[Path] = []
    if settings.corpus_dir.exists():
        tasks.extend(sorted(settings.corpus_dir.glob("*.md")))
        log.info("md.count", n=len(tasks))
    if settings.pdf_dir.exists():
        pdfs = list_pdfs(settings.pdf_dir)
        tasks.extend(pdfs)
        log.info("pdf.count", n=len(pdfs))
    if not tasks:
        log.error("ingest.no_files", md=str(settings.corpus_dir), pdf=str(settings.pdf_dir))
        return 1

    log.info("ingest.all.start", total=len(tasks))
    results = IngestPipeline().ingest_many(tasks, workers=4)
    log.info("ingest.all.done", processed=len(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
