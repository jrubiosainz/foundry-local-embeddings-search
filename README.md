# foundry-local-embeddings-search

Semantic code search running 100% offline using Foundry Local 1.1 text embeddings.

## What it does

Indexes your codebase into a local vector store using Foundry Local's new text embeddings capability (released May 14, 2026) and lets you search with natural language queries. No API keys, no cloud, no data leaving your machine.

## Requirements

- [Foundry Local 1.1+](https://devblogs.microsoft.com/foundry/foundry-local-v1-1/)
- Python 3.10+
- A codebase to index

## Quick Start

```bash
pip install -r requirements.txt

# Index a directory
python search.py index ./your-project

# Search with natural language
python search.py query "function that handles authentication"

# Search with file type filter
python search.py query "error handling" --ext .py

# Re-index (incremental)
python search.py index ./your-project --incremental
```

## How it works

1. **Chunking**: Splits source files into semantic chunks (functions, classes, blocks)
2. **Embedding**: Calls Foundry Local 1.1's text embeddings endpoint (runs on-device)
3. **Storage**: Saves vectors + metadata in a local SQLite + numpy store
4. **Query**: Embeds your query locally, finds nearest neighbors via cosine similarity

## Architecture

```
your-codebase/
     |
     v
[Chunker] --> [Foundry Local 1.1 Embeddings] --> [SQLite Vector Store]
                                                         |
                                                         v
                                              [Query] --> [Ranked Results]
```

## Supported languages

Any text file. The chunker has language-aware splitting for:
- Python (.py)
- JavaScript/TypeScript (.js, .ts, .jsx, .tsx)
- Go (.go)
- Rust (.rs)
- C/C++ (.c, .cpp, .h)
- Java (.java)
- C# (.cs)

Other files use line-based chunking.

## Configuration

```yaml
# .embedsearch.yml (optional, in project root)
chunk_size: 512        # max tokens per chunk
overlap: 64            # overlap between chunks
extensions:            # file extensions to index
  - .py
  - .ts
  - .go
ignore:                # patterns to skip
  - node_modules
  - .git
  - __pycache__
```

## Performance

On Apple Silicon (M-series), indexing runs at ~200 chunks/second. A 10k-file project indexes in under 2 minutes. Queries return in <100ms.

## Why Foundry Local?

Before 1.1, you needed either cloud APIs or heavyweight local setups (sentence-transformers + torch) for embeddings. Foundry Local 1.1 ships text embeddings as a first-class feature with hardware acceleration on Windows (DirectML) and macOS (Metal). Same quality, fraction of the setup.

## License

MIT
