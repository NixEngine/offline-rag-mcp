from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import zlib
from pathlib import Path
from typing import Any, Dict, List, Tuple


TEXT_EXTENSIONS = {".md", ".txt", ".json", ".csv", ".tsv", ".py", ".rs", ".cpp", ".hpp", ".h", ".html", ".yaml", ".yml"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {".pdf"}

SCHEMA_DDL = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE originals(sha256 TEXT PRIMARY KEY, payload BLOB NOT NULL);
CREATE TABLE documents(
    id INTEGER PRIMARY KEY,
    relative_path TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    sha256 TEXT NOT NULL REFERENCES originals,
    byte_size INTEGER NOT NULL,
    page_count INTEGER NOT NULL
);
CREATE INDEX doc_hash ON documents(sha256);
CREATE TABLE pages(
    id INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents,
    page_no INTEGER NOT NULL,
    label TEXT,
    native_text TEXT NOT NULL,
    ocr_text TEXT NOT NULL DEFAULT '',
    method TEXT NOT NULL,
    ocr_reason TEXT,
    ocr_engine TEXT,
    UNIQUE(document_id, page_no)
);
CREATE TABLE chunks(
    id INTEGER PRIMARY KEY,
    page_id INTEGER NOT NULL REFERENCES pages,
    position INTEGER NOT NULL,
    body TEXT NOT NULL,
    UNIQUE(page_id, position)
);
CREATE VIRTUAL TABLE chunks_fts USING fts5(
    body,
    content='chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
CREATE VIEW citations AS
    SELECT c.id AS chunk_id, d.relative_path, p.page_no, p.label, p.method, c.position, c.body
    FROM chunks c
    JOIN pages p ON p.id = c.page_id
    JOIN documents d ON d.id = p.document_id;
"""


def _chunk_words(text: str, max_words: int = 190, overlap: int = 35) -> List[str]:
    words = text.split()
    if not words:
        return []
    out: List[str] = []
    step = max(1, max_words - overlap)
    idx = 0
    while idx < len(words):
        segment = " ".join(words[idx : idx + max_words])
        out.append(segment)
        if idx + max_words >= len(words):
            break
        idx += step
    return out


def _split_pages_from_text(text: str, lines_per_page: int = 80) -> List[Tuple[int, str]]:
    if "\f" in text:
        raw_pages = text.split("\f")
        return [(i + 1, p.strip()) for i, p in enumerate(raw_pages) if p.strip()] or [(1, text)]
    lines = text.splitlines()
    if not lines:
        return [(1, "")]
    pages: List[Tuple[int, str]] = []
    for i in range(0, len(lines), lines_per_page):
        pg_no = (i // lines_per_page) + 1
        pages.append((pg_no, "\n".join(lines[i : i + lines_per_page])))
    return pages


def _extract_pdf_pages(fp: Path, raw_bytes: bytes) -> Tuple[List[Tuple[int, str]], str]:
    """
    Zero-mandatory-dependency PDF page text extractor:
      1. Uses `pdftotext` CLI (Poppler/Xpdf) when present on PATH
      2. Falls back to `pypdfium2` when installed in Python environment
      3. Falls back to stdlib zlib FlateDecode PDF content-stream literal scanner
    """
    pdftotext_bin = shutil.which("pdftotext")
    if pdftotext_bin:
        try:
            res = subprocess.run(
                [pdftotext_bin, "-layout", "-enc", "UTF-8", str(fp), "-"],
                capture_output=True,
                check=True,
                timeout=120,
            )
            raw_pages = res.stdout.decode("utf-8", errors="replace").split("\f")
            if raw_pages and not raw_pages[-1].strip():
                raw_pages.pop()
            if raw_pages:
                return [(idx + 1, pg.strip()) for idx, pg in enumerate(raw_pages)], "pdftotext_utf8"
        except Exception:
            pass

    try:
        import pypdfium2 as pdfium  # type: ignore

        pages_out: List[Tuple[int, str]] = []
        with pdfium.PdfDocument(raw_bytes) as doc:
            for idx in range(len(doc)):
                page = doc[idx]
                try:
                    textpage = page.get_textpage()
                    try:
                        txt = textpage.get_text_range()
                    finally:
                        textpage.close()
                finally:
                    page.close()
                pages_out.append((idx + 1, txt.strip()))
        if pages_out:
            return pages_out, "pypdfium2_utf8"
    except Exception:
        pass

    # Pure-stdlib PDF literal string fallback for uncompressed and FlateDecode content streams
    fragments: List[str] = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw_bytes, flags=re.DOTALL):
        chunk = m.group(1)
        decoded = chunk
        for wbits in (zlib.MAX_WBITS, -zlib.MAX_WBITS):
            try:
                decoded = zlib.decompress(chunk, wbits)
                break
            except zlib.error:
                continue
        for lit in re.finditer(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)", decoded):
            s = lit.group(1).replace(rb"\(", b"(").replace(rb"\)", b")").replace(rb"\\", b"\\")
            txt = s.decode("latin-1", errors="ignore").strip()
            if txt:
                fragments.append(txt)
    joined = " ".join(fragments)
    return [(1, joined)], "stdlib_pdf_stream"


def build_corpus_sqlite(source_dir: Path, db_path: Path, max_file_mb: int = 32) -> Dict[str, Any]:
    src = Path(source_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src}")
    out_db = Path(db_path).resolve()
    if out_db.exists():
        raise FileExistsError(f"Refusing to overwrite existing database: {out_db}")
    out_db.parent.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(str(out_db))
    docs_indexed = 0
    chunks_indexed = 0
    pdf_docs_indexed = 0
    try:
        con.executescript(SCHEMA_DDL)
        con.execute("INSERT INTO meta VALUES ('schema_version', '1.0.0')")
        con.execute("INSERT INTO meta VALUES ('builder', 'offline-rag-mcp-v1.0.0')")
        con.execute("INSERT INTO meta VALUES ('source_root', ?)", (str(src),))

        for fp in sorted(src.rglob("*")):
            if not fp.is_file():
                continue
            ext = fp.suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue
            if fp.stat().st_size > max_file_mb * 1024 * 1024:
                continue

            raw_bytes = fp.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            rel = fp.relative_to(src).as_posix()

            if ext == ".pdf":
                pages, method = _extract_pdf_pages(fp, raw_bytes)
                pdf_docs_indexed += 1
            else:
                text = raw_bytes.decode("utf-8", errors="replace")
                pages = _split_pages_from_text(text)
                method = "native_utf8"

            con.execute("INSERT OR IGNORE INTO originals(sha256, payload) VALUES (?, ?)", (sha, raw_bytes))
            cur_doc = con.execute(
                "INSERT INTO documents(relative_path, title, sha256, byte_size, page_count) VALUES (?,?,?,?,?)",
                (rel, fp.stem, sha, len(raw_bytes), len(pages)),
            )
            doc_id = cur_doc.lastrowid
            docs_indexed += 1

            for pg_no, pg_txt in pages:
                cur_pg = con.execute(
                    "INSERT INTO pages(document_id, page_no, label, native_text, ocr_text, method) "
                    "VALUES (?,?,?,?, '', ?)",
                    (doc_id, pg_no, str(pg_no), pg_txt, method),
                )
                pg_id = cur_pg.lastrowid
                for pos, chunk_body in enumerate(_chunk_words(pg_txt)):
                    cur_ch = con.execute(
                        "INSERT INTO chunks(page_id, position, body) VALUES (?,?,?)",
                        (pg_id, pos, chunk_body),
                    )
                    ch_id = cur_ch.lastrowid
                    con.execute("INSERT INTO chunks_fts(rowid, body) VALUES (?,?)", (ch_id, chunk_body))
                    chunks_indexed += 1

        con.commit()
    finally:
        con.close()

    db_sha = hashlib.sha256(out_db.read_bytes()).hexdigest()
    return {
        "ok": True,
        "db_path": str(out_db),
        "db_sha256": db_sha,
        "documents_indexed": docs_indexed,
        "pdf_documents_indexed": pdf_docs_indexed,
        "chunks_indexed": chunks_indexed,
    }


def verify_corpus_sqlite(db_path: Path, max_blobs_to_hash: int = 50) -> Dict[str, Any]:
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        con.row_factory = sqlite3.Row
        doc_count = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunk_count = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        mismatches: List[str] = []
        checked = 0
        for row in con.execute("SELECT sha256, payload FROM originals LIMIT ?", (max_blobs_to_hash,)):
            checked += 1
            actual = hashlib.sha256(row["payload"]).hexdigest()
            if actual != row["sha256"]:
                mismatches.append(row["sha256"])
        return {
            "ok": True,
            "integrity_valid": len(mismatches) == 0,
            "documents_total": doc_count,
            "chunks_total": chunk_count,
            "originals_verified": checked,
            "mismatches": mismatches,
        }
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build offline citation-verified SQLite FTS5 RAG database (PDF + UTF-8)")
    ap.add_argument("--source", type=Path, required=True, help="Input directory of PDF/text/markdown/code files")
    ap.add_argument("--db", type=Path, required=True, help="Output .sqlite3 database path")
    args = ap.parse_args()
    res = build_corpus_sqlite(args.source, args.db)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
