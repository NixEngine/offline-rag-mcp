# `offline-rag-mcp` v1.0.0 — Air-Gapped Citation-Verified RAG Builder & MCP Server

Zero-cloud, zero-vector-DB-cost Enterprise RAG over single-file SQLite FTS5 (`unicode61 remove_diacritics 2`) with exact page citations and `SHA-256` original BLOB verification.

## 1. Build a Verifiable Corpus from Any Folder

```bash
offline-rag-build --source ./contracts_or_specs --db ./corpus.sqlite3
```

## 2. Expose to Claude Desktop / Cursor / Google Antigravity (`MCP 2025-11-25`)

```json
{
  "mcpServers": {
    "offline-rag": {
      "command": "offline-rag-mcp",
      "args": ["--db", "C:\\Corpora\\corpus.sqlite3"]
    }
  }
}
```

mcp-name: io.github.nixengine/offline-rag-mcp
