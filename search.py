#!/usr/bin/env python3
"""
foundry-local-embeddings-search
Semantic code search using Foundry Local 1.1 text embeddings.
"""

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

try:
    import urllib.request
    import urllib.error
except ImportError:
    pass

# --- Configuration ---

DEFAULT_CONFIG = {
    "chunk_size": 512,
    "overlap": 64,
    "extensions": [
        ".py", ".ts", ".js", ".tsx", ".jsx", ".go", ".rs",
        ".c", ".cpp", ".h", ".java", ".cs", ".rb", ".md"
    ],
    "ignore": ["node_modules", ".git", "__pycache__", "venv", ".venv", "dist", "build"],
    "foundry_url": "http://localhost:5272",
    "model": "text-embedding",
    "db_path": ".embedsearch.db",
}

LANGUAGE_DELIMITERS = {
    ".py": ["def ", "class ", "async def "],
    ".ts": ["function ", "export function ", "export default ", "class ", "interface ", "const "],
    ".js": ["function ", "export function ", "export default ", "class ", "const "],
    ".tsx": ["function ", "export function ", "export default ", "class ", "interface ", "const "],
    ".jsx": ["function ", "export function ", "export default ", "class ", "const "],
    ".go": ["func ", "type "],
    ".rs": ["fn ", "pub fn ", "impl ", "struct ", "enum "],
    ".c": ["int ", "void ", "static ", "struct "],
    ".cpp": ["int ", "void ", "class ", "namespace ", "template"],
    ".h": ["int ", "void ", "class ", "struct ", "typedef "],
    ".java": ["public ", "private ", "protected ", "class ", "interface "],
    ".cs": ["public ", "private ", "protected ", "internal ", "class ", "interface ", "namespace "],
}


def load_config(project_path: str) -> dict:
    """Load config from .embedsearch.yml or use defaults."""
    config = DEFAULT_CONFIG.copy()
    config_path = os.path.join(project_path, ".embedsearch.yml")
    if os.path.exists(config_path):
        with open(config_path) as f:
            user_config = yaml.safe_load(f) or {}
            config.update(user_config)
    return config


# --- Chunking ---

def chunk_file(filepath: str, config: dict) -> list[dict]:
    """Split a file into semantic chunks."""
    ext = Path(filepath).suffix.lower()
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
    except (IOError, OSError):
        return []

    if not content.strip():
        return []

    delimiters = LANGUAGE_DELIMITERS.get(ext)
    if delimiters:
        chunks = _split_by_delimiters(content, delimiters, config)
    else:
        chunks = _split_by_lines(content, config)

    return [
        {
            "file": filepath,
            "chunk_index": i,
            "text": chunk,
            "hash": hashlib.md5(chunk.encode()).hexdigest(),
        }
        for i, chunk in enumerate(chunks)
        if chunk.strip()
    ]


def _split_by_delimiters(content: str, delimiters: list[str], config: dict) -> list[str]:
    """Split content at language-specific boundaries."""
    lines = content.split("\n")
    chunks = []
    current_chunk = []
    current_size = 0

    for line in lines:
        is_boundary = any(line.lstrip().startswith(d) for d in delimiters)
        line_tokens = len(line.split())

        if is_boundary and current_chunk and current_size > 20:
            chunks.append("\n".join(current_chunk))
            # Keep overlap
            overlap_lines = current_chunk[-3:] if len(current_chunk) > 3 else []
            current_chunk = overlap_lines + [line]
            current_size = sum(len(l.split()) for l in current_chunk)
        else:
            current_chunk.append(line)
            current_size += line_tokens

        if current_size >= config["chunk_size"]:
            chunks.append("\n".join(current_chunk))
            overlap_lines = current_chunk[-3:] if len(current_chunk) > 3 else []
            current_chunk = overlap_lines
            current_size = sum(len(l.split()) for l in current_chunk)

    if current_chunk:
        chunks.append("\n".join(current_chunk))

    return chunks


def _split_by_lines(content: str, config: dict) -> list[str]:
    """Fallback: split by line count."""
    lines = content.split("\n")
    chunk_lines = max(20, config["chunk_size"] // 10)
    overlap = config["overlap"] // 10
    chunks = []

    for i in range(0, len(lines), chunk_lines - overlap):
        chunk = "\n".join(lines[i:i + chunk_lines])
        if chunk.strip():
            chunks.append(chunk)

    return chunks


# --- Foundry Local Embeddings ---

def get_embeddings(texts: list[str], config: dict) -> np.ndarray:
    """Call Foundry Local 1.1 text embeddings endpoint."""
    url = f"{config['foundry_url']}/v1/embeddings"
    payload = json.dumps({
        "input": texts,
        "model": config["model"],
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
    except urllib.error.URLError as e:
        print(f"Error: Cannot connect to Foundry Local at {config['foundry_url']}")
        print(f"Make sure Foundry Local 1.1+ is running: foundry local start")
        print(f"Details: {e}")
        sys.exit(1)

    embeddings = [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]
    return np.array(embeddings, dtype=np.float32)


# --- Vector Store (SQLite + numpy) ---

class VectorStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self._init_db()

    def _init_db(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                hash TEXT NOT NULL,
                embedding BLOB NOT NULL,
                indexed_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_file ON chunks(file);
            CREATE INDEX IF NOT EXISTS idx_hash ON chunks(hash);
        """)
        self.conn.commit()

    def upsert(self, chunk: dict, embedding: np.ndarray):
        # Remove existing chunk for same file+index
        self.conn.execute(
            "DELETE FROM chunks WHERE file = ? AND chunk_index = ?",
            (chunk["file"], chunk["chunk_index"]),
        )
        self.conn.execute(
            "INSERT INTO chunks (file, chunk_index, text, hash, embedding, indexed_at) VALUES (?, ?, ?, ?, ?, ?)",
            (chunk["file"], chunk["chunk_index"], chunk["text"], chunk["hash"],
             embedding.tobytes(), time.time()),
        )

    def search(self, query_embedding: np.ndarray, top_k: int = 10, ext_filter: Optional[str] = None) -> list[dict]:
        where = ""
        params = ()
        if ext_filter:
            where = f"WHERE file LIKE ?"
            params = (f"%{ext_filter}",)

        rows = self.conn.execute(
            f"SELECT file, chunk_index, text, embedding FROM chunks {where}", params
        ).fetchall()

        if not rows:
            return []

        results = []
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)

        for file, chunk_index, text, emb_bytes in rows:
            emb = np.frombuffer(emb_bytes, dtype=np.float32)
            emb_norm = emb / (np.linalg.norm(emb) + 1e-10)
            score = float(np.dot(query_norm, emb_norm))
            results.append({
                "file": file,
                "chunk_index": chunk_index,
                "text": text,
                "score": score,
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def get_indexed_hashes(self, filepath: str) -> set[str]:
        rows = self.conn.execute(
            "SELECT hash FROM chunks WHERE file = ?", (filepath,)
        ).fetchall()
        return {r[0] for r in rows}

    def remove_file(self, filepath: str):
        self.conn.execute("DELETE FROM chunks WHERE file = ?", (filepath,))

    def stats(self) -> dict:
        total = self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        files = self.conn.execute("SELECT COUNT(DISTINCT file) FROM chunks").fetchone()[0]
        return {"total_chunks": total, "total_files": files}

    def commit(self):
        self.conn.commit()

    def close(self):
        self.conn.close()


# --- Indexing ---

def collect_files(project_path: str, config: dict) -> list[str]:
    """Collect all indexable files."""
    files = []
    ignore = set(config["ignore"])
    extensions = set(config["extensions"])

    for root, dirs, filenames in os.walk(project_path):
        dirs[:] = [d for d in dirs if d not in ignore and not d.startswith(".")]
        for fname in filenames:
            if Path(fname).suffix.lower() in extensions:
                files.append(os.path.join(root, fname))

    return files


def index_project(project_path: str, config: dict, incremental: bool = False):
    """Index all files in a project."""
    project_path = os.path.abspath(project_path)
    db_path = os.path.join(project_path, config["db_path"])
    store = VectorStore(db_path)

    files = collect_files(project_path, config)
    print(f"Found {len(files)} files to index")

    batch_size = 32
    total_chunks = 0
    start_time = time.time()

    for filepath in files:
        chunks = chunk_file(filepath, config)
        if not chunks:
            continue

        if incremental:
            existing_hashes = store.get_indexed_hashes(filepath)
            chunks = [c for c in chunks if c["hash"] not in existing_hashes]
            if not chunks:
                continue

        # Batch embed
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c["text"] for c in batch]
            embeddings = get_embeddings(texts, config)

            for chunk, emb in zip(batch, embeddings):
                store.upsert(chunk, emb)
                total_chunks += 1

        store.commit()

    elapsed = time.time() - start_time
    stats = store.stats()
    store.close()

    print(f"Indexed {total_chunks} new chunks in {elapsed:.1f}s")
    print(f"Store: {stats['total_chunks']} chunks from {stats['total_files']} files")
    print(f"Database: {db_path}")


# --- Query ---

def query_project(project_path: str, query: str, config: dict,
                  top_k: int = 10, ext_filter: Optional[str] = None):
    """Search the indexed project."""
    project_path = os.path.abspath(project_path)
    db_path = os.path.join(project_path, config["db_path"])

    if not os.path.exists(db_path):
        print(f"Error: No index found. Run 'search.py index {project_path}' first.")
        sys.exit(1)

    store = VectorStore(db_path)
    query_emb = get_embeddings([query], config)[0]
    results = store.search(query_emb, top_k=top_k, ext_filter=ext_filter)
    store.close()

    if not results:
        print("No results found.")
        return

    print(f"\nResults for: \"{query}\"\n{'=' * 60}")
    for i, r in enumerate(results, 1):
        rel_path = os.path.relpath(r["file"], project_path)
        score_pct = r["score"] * 100
        print(f"\n[{i}] {rel_path} (chunk {r['chunk_index']}) — {score_pct:.1f}% match")
        print("-" * 50)
        # Show first 5 lines of chunk
        lines = r["text"].split("\n")[:5]
        for line in lines:
            print(f"  {line}")
        if len(r["text"].split("\n")) > 5:
            print(f"  ... ({len(r['text'].split(chr(10)))} lines total)")


# --- CLI ---

def main():
    parser = argparse.ArgumentParser(
        description="Semantic code search with Foundry Local 1.1 embeddings"
    )
    subparsers = parser.add_subparsers(dest="command")

    # Index
    idx_parser = subparsers.add_parser("index", help="Index a project directory")
    idx_parser.add_argument("path", help="Project directory to index")
    idx_parser.add_argument("--incremental", action="store_true", help="Only index new/changed chunks")

    # Query
    q_parser = subparsers.add_parser("query", help="Search indexed project")
    q_parser.add_argument("text", help="Natural language query")
    q_parser.add_argument("--path", default=".", help="Project directory (default: current)")
    q_parser.add_argument("--top", type=int, default=10, help="Number of results")
    q_parser.add_argument("--ext", help="Filter by extension (e.g. .py)")

    # Stats
    s_parser = subparsers.add_parser("stats", help="Show index statistics")
    s_parser.add_argument("--path", default=".", help="Project directory")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "index":
        config = load_config(args.path)
        index_project(args.path, config, incremental=args.incremental)

    elif args.command == "query":
        config = load_config(args.path)
        query_project(args.path, args.text, config, top_k=args.top, ext_filter=args.ext)

    elif args.command == "stats":
        config = load_config(args.path)
        db_path = os.path.join(os.path.abspath(args.path), config["db_path"])
        if not os.path.exists(db_path):
            print("No index found.")
            sys.exit(1)
        store = VectorStore(db_path)
        stats = store.stats()
        store.close()
        print(f"Chunks: {stats['total_chunks']}")
        print(f"Files:  {stats['total_files']}")


if __name__ == "__main__":
    main()
