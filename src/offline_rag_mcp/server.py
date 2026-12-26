from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import unicodedata
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional

from .builder import verify_corpus_sqlite


WORDS_RE = re.compile(r"[^\W_]+", re.UNICODE)
STOP_WORDS = set(
    "a as ao aos com como da das de do dos e em entre na nas no nos o os ou para "
    "por que se um uma the an and by for from how in is of on or to what with".split()
)
PT_EN_ALIASES = {
    "refletometria": ("reflectometry", "tdr"),
    "impedancia": ("impedance",),
    "atenuacao": ("attenuation",),
    "contrato": ("contract", "agreement"),
    "licenca": ("license",),
    "auditoria": ("audit", "ledger", "receipt"),
    "risco": ("risk", "cramer", "hawkes"),
    "chave": ("key",),
}

MCP_PROTOCOL_VERSION = "2025-11-25"


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s.casefold()) if not unicodedata.combining(c))


def _lit(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


class OfflineRagEngine:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path).resolve()
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite RAG database not found: {self.db_path}")

    def _connect_ro(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path.as_uri() + "?mode=ro", uri=True, timeout=5.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA query_only = ON")
        return con

    def search_bm25(self, query: str, limit: int = 5, document_filter: Optional[str] = None) -> Dict[str, Any]:
        words = WORDS_RE.findall(unicodedata.normalize("NFKC", query).casefold())
        if not words:
            return {"ok": False, "error": "Query must contain at least one alphanumeric word"}
        limit = max(1, min(int(limit), 25))
        doc_filter_clean = (document_filter or "").strip() or None
        terms = [w for w in dict.fromkeys(words) if _fold(w) not in STOP_WORDS] or list(dict.fromkeys(words))
        groups = []
        for w in terms:
            alts = [a for a in PT_EN_ALIASES.get(_fold(w), ()) if a != w]
            opts = [_lit(x) for x in (w, *alts)]
            groups.append("(" + " OR ".join(opts) + ")" if len(opts) > 1 else opts[0])

        stages = [
            ("exact_phrase", _lit(" ".join(words))),
            ("all_terms", " AND ".join(_lit(w) for w in terms)),
            ("all_expanded", " AND ".join(groups)),
            ("any_expanded", " OR ".join(groups)),
        ]
        doc_clause = (
            "AND (instr(lower(d.relative_path), lower(?)) > 0 OR instr(lower(d.title), lower(?)) > 0)"
            if doc_filter_clean
            else ""
        )
        sql = f"""
            SELECT c.id AS chunk_id, c.body, p.page_no, p.label AS page_label, p.method,
                   d.relative_path, d.title, d.sha256, chunks_fts.rank AS bm25
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            JOIN pages p ON p.id = c.page_id
            JOIN documents d ON d.id = p.document_id
            WHERE chunks_fts MATCH ?
            {doc_clause}
            ORDER BY chunks_fts.rank, c.id
            LIMIT ?
        """
        seen_ids = set()
        results: List[Dict[str, Any]] = []
        with closing(self._connect_ro()) as con:
            for stage_name, expr in stages:
                params: List[Any] = [expr]
                if doc_filter_clean:
                    params.extend([doc_filter_clean, doc_filter_clean])
                params.append(limit * 4)
                for row in con.execute(sql, params):
                    cid = row["chunk_id"]
                    if cid in seen_ids:
                        continue
                    seen_ids.add(cid)
                    results.append(
                        {
                            "rank": len(results) + 1,
                            "match_stage": stage_name,
                            "document": row["relative_path"],
                            "title": row["title"],
                            "page_no": row["page_no"],
                            "page_label": row["page_label"],
                            "document_sha256": row["sha256"],
                            "bm25_score": round(float(row["bm25"]), 5),
                            "citation": f"{row['relative_path']} (p. {row['page_no']})",
                            "excerpt": row["body"],
                        }
                    )
                    if len(results) >= limit:
                        break
                if len(results) >= limit:
                    break
        return {"ok": True, "query": query, "count": len(results), "results": results}

    def get_page_source(self, document_path: str, page_no: int = 1) -> Dict[str, Any]:
        doc_clean = (document_path or "").strip()
        if not doc_clean:
            return {"ok": False, "error": "document_path must be a non-empty string"}
        pg_int = int(page_no)
        if pg_int < 1:
            return {"ok": False, "error": "page_no must be >= 1"}

        with closing(self._connect_ro()) as con:
            row = con.execute(
                """
                SELECT d.relative_path, d.sha256, d.page_count, p.page_no, p.native_text, p.ocr_text, p.method
                FROM pages p
                JOIN documents d ON d.id = p.document_id
                WHERE (d.relative_path = ? OR instr(lower(d.relative_path), lower(?)) > 0)
                  AND p.page_no = ?
                ORDER BY CASE WHEN d.relative_path = ? THEN 0 ELSE 1 END, length(d.relative_path) ASC
                LIMIT 1
                """,
                (doc_clean, doc_clean, pg_int, doc_clean),
            ).fetchone()
            if not row:
                return {"ok": False, "error": f"Page {pg_int} not found for document matching {doc_clean!r}"}
            txt = row["native_text"] if row["native_text"].strip() else row["ocr_text"]
            return {
                "ok": True,
                "document": row["relative_path"],
                "document_sha256": row["sha256"],
                "page_no": row["page_no"],
                "page_count": row["page_count"],
                "extraction_method": row["method"],
                "text": txt,
            }

    def list_documents(self, limit: int = 50) -> Dict[str, Any]:
        limit = max(1, min(int(limit), 200))
        with closing(self._connect_ro()) as con:
            total = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            rows = con.execute(
                "SELECT relative_path, title, sha256, byte_size, page_count FROM documents ORDER BY relative_path LIMIT ?",
                (limit,),
            ).fetchall()
        return {
            "ok": True,
            "total_documents": total,
            "returned": len(rows),
            "documents": [dict(r) for r in rows],
        }

    def verify_integrity(self, max_blobs: int = 25) -> Dict[str, Any]:
        return verify_corpus_sqlite(self.db_path, max_blobs_to_hash=max(1, int(max_blobs)))


MCP_TOOLS = [
    {
        "name": "rag_search_bm25",
        "description": "Search air-gapped SQLite FTS5 corpus with bilingual PT/EN expansion and exact page + SHA-256 citations.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 5},
                "document_filter": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "rag_get_page_source",
        "description": "Retrieve full extracted page text and SHA-256 digest for a cited document and 1-based page number.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "document_path": {"type": "string"},
                "page_no": {"type": "integer", "default": 1},
            },
            "required": ["document_path"],
        },
    },
    {
        "name": "rag_list_documents",
        "description": "List indexed documents, page counts, byte sizes, and SHA-256 digests in the offline RAG database.",
        "inputSchema": {
            "type": "object",
            "properties": {"limit": {"type": "integer", "default": 50}},
        },
    },
    {
        "name": "rag_verify_corpus_integrity",
        "description": "Verify original stored document BLOBs against their recorded SHA-256 digests.",
        "inputSchema": {
            "type": "object",
            "properties": {"max_blobs": {"type": "integer", "default": 25}},
        },
    },
]


def handle_jsonrpc_message(engine: OfflineRagEngine, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if "id" not in req:
        return None
    msg_id = req["id"]
    method = req.get("method", "")

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "zeropx-offline-rag-mcp", "version": "1.0.0"},
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        params = req.get("params", {})
        name = params.get("name", "")
        args = params.get("arguments", {}) or {}
        try:
            if name == "rag_search_bm25":
                out = engine.search_bm25(
                    query=str(args.get("query", "")),
                    limit=int(args.get("limit", 5)),
                    document_filter=args.get("document_filter"),
                )
            elif name == "rag_get_page_source":
                out = engine.get_page_source(
                    document_path=str(args.get("document_path", "")),
                    page_no=int(args.get("page_no", 1)),
                )
            elif name == "rag_list_documents":
                out = engine.list_documents(limit=int(args.get("limit", 50)))
            elif name == "rag_verify_corpus_integrity":
                out = engine.verify_integrity(max_blobs=int(args.get("max_blobs", 25)))
            else:
                out = {"ok": False, "error": f"Unknown tool: {name}"}
        except Exception as exc:
            out = {"ok": False, "error": str(exc)}
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                "structuredContent": out,
                "isError": not out.get("ok", True),
            },
        }
    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="ZeroPx Offline Citation-Verified RAG MCP 2025-11-25 Server")
    ap.add_argument(
        "--db",
        type=Path,
        default=Path(os.environ.get("OFFLINE_RAG_DB", "corpus.sqlite3")),
        help="Path to SQLite FTS5 RAG database",
    )
    ap.add_argument("--self-test", action="store_true", help="Verify DB connection & BM25 search and exit")
    args = ap.parse_args()

    if args.self_test and not args.db.exists():
        import tempfile
        from .builder import build_corpus_sqlite
        with tempfile.TemporaryDirectory(prefix='zpx_rag_selftest_') as td:
            td_p = Path(td)
            src_d = td_p / 'src'
            src_d.mkdir()
            (src_d / 'spec.md').write_text('# ZeroPx Audit Ledger\nOffline receipt verification and TDR impedance.\n', encoding='utf-8')
            tmp_db = td_p / 'selftest.sqlite3'
            build_corpus_sqlite(src_d, tmp_db)
            eng = OfflineRagEngine(tmp_db)
            docs = eng.list_documents(limit=3)
            hits = eng.search_bm25('auditoria receipt', limit=3)
            integrity = eng.verify_integrity(max_blobs=3)
            assert hits.get('ok') and len(hits.get('results', [])) >= 1
            print(json.dumps({"ok": True, "self_test": "PASSED", "documents": docs["total_documents"], "integrity": integrity}, indent=2))
        return

    engine = OfflineRagEngine(args.db)
    if args.self_test:
        docs = engine.list_documents(limit=3)
        integrity = engine.verify_integrity(max_blobs=3)
        print(json.dumps({"ok": True, "documents": docs["total_documents"], "integrity": integrity}, indent=2))
        return

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            sys.stdout.write(
                json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}) + "\n"
            )
            sys.stdout.flush()
            continue
        resp = handle_jsonrpc_message(engine, req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
