# agent-memories — Design Document

## Overview

`agent-memories` is a standalone TypeScript library for storing and retrieving vector-embedded memories. It provides a pipeline-based architecture with pluggable storage backends, embedders, and rerankers.

The library handles **storage + embedding + search**. It is not responsible for creating documents or generating search queries — those concerns belong to the consuming application.

## Goals

- Dynamic document schema — consumers define their own data shape
- Pluggable embedder with sensible default (OpenAI-compatible endpoint, defaults to local Ollama)
- Pluggable database backend with sensible default (SQLite + sqlite-vec)
- Universal runtime support (Bun, Node.js, Deno)
- Reranker interface defined for future extension
- Single npm package, batteries-included

## Architecture: Pipeline Model

The library models search as a composable pipeline:

```
insert:  consumer data + embedText → embed → store
search:  query → embed → store.search → rerank (optional) → results
```

Each stage is backed by a pluggable interface.

## Core Interfaces

### Embedder

```ts
interface Embedder {
  embed(text: string): Promise<Float32Array>;
  getDimensions?(): number;
}
```

- `getDimensions()` is optional. If absent, dimensions are auto-detected from the first `embed()` call result.
- When present, allows eager DB table initialization before any data flows through.

### Store

```ts
interface Store {
  initialize(dimensions: number): Promise<void>;
  insert(id: string, embedding: Float32Array, data: Record<string, unknown>): Promise<void>;
  search(embedding: Float32Array, options: SearchOptions): Promise<SearchResult[]>;
  delete(id: string): Promise<void>;
  close(): Promise<void>;
}

interface SearchOptions {
  limit?: number;                    // default 10
  maxDistance?: number;              // max vector distance threshold
  filter?: Record<string, unknown>; // metadata filtering
}

interface SearchResult {
  id: string;
  data: Record<string, unknown>;
  distance: number;
}
```

- `data` is `Record<string, unknown>` — the library imposes no schema on stored documents.
- `filter` enables metadata filtering. The `SqliteStore` implementation creates indexed columns for declared filterable fields.
- All methods are async for compatibility with non-SQLite adapters.

### Reranker (v1: interface only, no built-in implementation)

```ts
interface Reranker {
  rerank(query: string, results: SearchResult[], limit: number): Promise<SearchResult[]>;
}
```

Defined to establish the extension point. Consumers can provide their own reranker. The pipeline skips reranking if none is configured.

## Main Entry Point: AgentMemories

```ts
interface AgentMemoriesConfig {
  store?: Store;
  embedder?: Embedder;
  reranker?: Reranker;
  defaultSearchOptions?: Partial<SearchOptions>;
}

interface InsertInput {
  id?: string;                    // auto-generated UUID if omitted
  data: Record<string, unknown>;  // arbitrary document data
  embedText: string;              // text to embed
}

interface InsertResult {
  id: string;
}

class AgentMemories {
  constructor(config?: AgentMemoriesConfig);

  insert(input: InsertInput): Promise<InsertResult>;
  search(query: string, options?: Partial<SearchOptions>): Promise<SearchResult[]>;
  searchMultiple(queries: string[], options?: Partial<SearchOptions>): Promise<SearchResult[]>;
  delete(id: string): Promise<void>;
  close(): Promise<void>;
}
```

### Search pipeline

1. `embedder.embed(query)` — convert query text to vector
2. `store.search(vector, options)` — KNN search against stored vectors
3. `reranker?.rerank(query, results, limit)` — optional reranking pass
4. Return final results

### searchMultiple

Runs multiple queries through the pipeline, deduplicates results by ID (keeping lowest distance), returns top N sorted by distance.

### Lazy initialization

`store.initialize(dimensions)` is called on first `insert()` or `search()`. Dimensions come from `embedder.getDimensions()` if available, otherwise auto-detected from the first embedding result.

## Default Implementations

### OpenAICompatibleEmbedder

```ts
interface OpenAICompatibleEmbedderConfig {
  baseUrl?: string;     // default: "http://localhost:11434/v1" (Ollama)
  apiKey?: string;      // default: undefined (Ollama needs none)
  model?: string;       // default: "mxbai-embed-large"
  dimensions?: number;  // optional — returned by getDimensions() if set
}
```

- Zero-config default assumes local Ollama with `mxbai-embed-large`.
- Works with any OpenAI-compatible endpoint (OpenAI, OpenRouter, vLLM, etc.).
- Implementation: thin `fetch()` wrapper against `POST {baseUrl}/embeddings`. No SDK dependency.

### SqliteStore

```ts
interface SqliteStoreConfig {
  path?: string;              // default: "./memories.sqlite"
  filterableFields?: string[]; // fields that get indexed columns
}
```

**Runtime detection:**

1. `globalThis.Bun` exists → `bun:sqlite`
2. `globalThis.Deno` exists → `jsr:@db/sqlite`
3. Fallback → `better-sqlite3` (Node.js)

**Schema:**

```sql
CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY,
  data JSON NOT NULL,
  created_at TEXT NOT NULL
);

-- Per filterable field:
-- ALTER TABLE memories ADD COLUMN _filter_{name} TEXT;
-- CREATE INDEX IF NOT EXISTS idx_{name} ON memories(_filter_{name});

CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
  id TEXT PRIMARY KEY,
  embedding float[{dimensions}]
);
```

- Document data stored as JSON blob — fully dynamic schema, no migrations.
- Filterable fields extracted into indexed columns for fast WHERE clauses.
- `sqlite-vec` loaded via the `sqlite-vec` npm package's `sqliteVec.load()`.

## Project Structure

```
agent-memories/
├── src/
│   ├── index.ts                    # Public exports
│   ├── agent-memories.ts           # Main AgentMemories class
│   ├── types.ts                    # Core interfaces
│   ├── store/
│   │   ├── sqlite-store.ts         # SqliteStore implementation
│   │   └── runtime.ts              # Runtime detection
│   └── embedder/
│       └── openai-compatible.ts    # OpenAICompatibleEmbedder
├── docs/
│   └── plans/
├── package.json
├── tsconfig.json
├── biome.json
└── README.md
```

## Public Exports

```ts
// Main class
export { AgentMemories } from "./agent-memories";

// Default implementations
export { SqliteStore } from "./store/sqlite-store";
export { OpenAICompatibleEmbedder } from "./embedder/openai-compatible";

// Interfaces for custom implementations
export type {
  Store,
  Embedder,
  Reranker,
  SearchOptions,
  SearchResult,
  InsertInput,
  InsertResult,
  AgentMemoriesConfig,
} from "./types";
```

## Distribution

- **Build:** ESM + CJS output for universal consumption
- **Linting:** Biome
- **Dependencies:** `sqlite-vec` (required by SqliteStore)
- **Optional peer deps:** `better-sqlite3` (Node.js without `node:sqlite`)
- **No framework deps:** No LangChain, no AI SDKs — pure `fetch()` for embeddings

## Multi-project Isolation

Each consuming project creates its own `AgentMemories` instance with its own database path:

```ts
const memories = new AgentMemories({
  store: new SqliteStore({ path: "~/.config/my-tool/memories.sqlite" }),
});
```

Isolation is achieved through separate database files. No namespace or multi-tenant abstraction needed.

## Usage Example

```ts
import { AgentMemories, SqliteStore, OpenAICompatibleEmbedder } from "agent-memories";

const memories = new AgentMemories({
  store: new SqliteStore({
    path: "~/.config/my-app/memories.sqlite",
    filterableFields: ["severity", "fileExtension"],
  }),
  embedder: new OpenAICompatibleEmbedder({
    // defaults to local Ollama — no config needed
  }),
});

// Store a memory
await memories.insert({
  data: {
    situation: "Service class with scope decorator...",
    lesson: "Always verify scope annotations match project conventions.",
    severity: "issue",
    fileExtension: ".ts",
  },
  embedText: "Service class with scope decorator. Scope annotation inconsistent...",
});

// Search
const results = await memories.search("inconsistent scope annotations in service classes", {
  limit: 5,
  maxDistance: 0.8,
  filter: { severity: "issue" },
});

// Multi-query search with deduplication
const results2 = await memories.searchMultiple(
  ["query one", "query two", "query three"],
  { limit: 10 },
);

// Cleanup
await memories.close();
```

## Migration Path from code-review-cli

After `agent-memories` is published:

1. Install `agent-memories` in code-review-cli
2. Replace `MemoryStore` with `SqliteStore` from agent-memories
3. Replace `Embedder` with `OpenAICompatibleEmbedder` from agent-memories
4. Replace `MemoryService.searchMemories()` with `AgentMemories.searchMultiple()`
5. Keep `MemoryService.createMemory()` in code-review-cli — it handles LLM-based document preparation (situation/lesson extraction), which is app-specific
6. Keep `MemoryQueryGenerator` in code-review-cli — query generation is app-specific
7. Remove `src/memory/memory-store.ts` and `src/memory/embedder.ts`
