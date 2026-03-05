# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`agent-memories` is a standalone TypeScript library for storing and retrieving vector-embedded memories. It provides a pipeline-based architecture with pluggable storage backends, embedders, and rerankers.

Design doc: `docs/plans/2026-03-05-agent-memories-design.md`
Implementation plan: `docs/plans/2026-03-05-agent-memories-implementation.md`

## Tech Stack

- **Runtime:** Bun (development), universal support (Bun/Node.js/Deno)
- **Build:** tsup (ESM + CJS output)
- **Linting:** Biome
- **Testing:** `bun test` (Bun's built-in test runner)
- **Vector search:** sqlite-vec extension
- **SQLite drivers:** Runtime-detected — `bun:sqlite` (Bun), `jsr:@db/sqlite` (Deno), `better-sqlite3` (Node.js fallback)

## Commands

```bash
bun test                    # Run all tests
bun test src/path/file.test.ts  # Run a single test file
bun run build               # Build with tsup
bun run lint                # Lint with Biome
bun run lint:fix            # Lint and auto-fix
```

## Architecture

Pipeline model:
```
insert:  consumer data + embedText → embed → store
search:  query → embed → store.search → rerank (optional) → results
```

Core pluggable interfaces (in `src/types.ts`): `Embedder`, `Store`, `Reranker`

Main entry point: `AgentMemories` class (`src/agent-memories.ts`) — orchestrates the pipeline with lazy initialization (store initialized on first insert/search).

### Default implementations

- **`SqliteStore`** (`src/store/sqlite-store.ts`) — SQLite + sqlite-vec with runtime-detected driver (`src/store/runtime.ts`). Documents stored as JSON blobs; filterable fields extracted into indexed columns.
- **`OpenAICompatibleEmbedder`** (`src/embedder/openai-compatible.ts`) — Pure `fetch()` wrapper, no SDK deps. Defaults to local Ollama with `mxbai-embed-large` model.

### Key design decisions

- `data` is `Record<string, unknown>` — no schema imposed on stored documents
- No AI SDK dependencies — embeddings via raw `fetch()` against OpenAI-compatible endpoints
- Dimensions auto-detected from first embedding if `getDimensions()` not implemented
- `Reranker` interface defined but no built-in implementation (extension point)
- Isolation via separate database files per consuming project
