from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from offline_rag_mcp.builder import build_corpus_sqlite, verify_corpus_sqlite
from offline_rag_mcp.server import OfflineRagEngine, handle_jsonrpc_message


def test_build_verify_bm25_and_mcp_protocol(tmp_path: Path) -> None:
    src = tmp_path / "docs"
    src.mkdir()
    (src / "a.md").write_text("# Contract Audit\nTamper-evident receipt ledger verification.\n", encoding="utf-8")
    (src / "b.txt").write_text("Time-domain reflectometry impedance calibration.\n", encoding="utf-8")
    db = tmp_path / "corpus.sqlite3"
    stats = build_corpus_sqlite(src, db)
    assert stats["documents_indexed"] == 2
    ver = verify_corpus_sqlite(db)
    assert ver["ok"] is True

    eng = OfflineRagEngine(db)
    assert eng.search_bm25("   ")["ok"] is False
    hits = eng.search_bm25("auditoria contrato", limit=5)
    assert hits["ok"] is True and len(hits["results"]) >= 1
    pg = eng.get_page_source("a.md", 1)
    assert pg["ok"] is True and "receipt ledger" in pg["text"]

    init = handle_jsonrpc_message(eng, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init is not None and init["result"]["protocolVersion"] == "2025-11-25"
    assert handle_jsonrpc_message(eng, {"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    call = handle_jsonrpc_message(
        eng,
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "rag_list_documents", "arguments": {}}},
    )
    assert call is not None and call["result"]["isError"] is False


def test_cli_self_test_works_without_preexisting_db(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "offline_rag_mcp.server", "--self-test"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
