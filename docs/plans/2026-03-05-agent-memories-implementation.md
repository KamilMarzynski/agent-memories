# agent-memories Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a standalone TypeScript library for storing and retrieving vector-embedded memories with pluggable storage, embedders, and rerankers.

**Architecture:** Pipeline model — insert embeds text and stores data, search embeds query, runs KNN, optionally reranks. All components (Store, Embedder, Reranker) are pluggable via interfaces. Ships with SQLite + sqlite-vec store and OpenAI-compatible embedder (defaults to local Ollama).

**Tech Stack:** TypeScript, Bun (dev runtime), Biome (linting), tsup (build), sqlite-vec (vector search), bun:sqlite / better-sqlite3 (runtime-detected SQLite driver)

**Design doc:** `docs/plans/2026-03-05-agent-memories-design.md`

---

### Task 1: Project Scaffolding

**Files:**
- Create: `package.json`
- Create: `tsconfig.json`
- Create: `biome.json`
- Create: `.gitignore`
- Create: `src/` directory

**Step 1: Initialize git repository**

```bash
cd /Users/mayk/Projects/private/agent-memories
git init
```

**Step 2: Create package.json**

```json
{
  "name": "agent-memories",
  "version": "0.0.1",
  "description": "Pluggable vector memory store for AI agents",
  "type": "module",
  "main": "./dist/index.cjs",
  "module": "./dist/index.js",
  "types": "./dist/index.d.ts",
  "exports": {
    ".": {
      "import": "./dist/index.js",
      "require": "./dist/index.cjs",
      "types": "./dist/index.d.ts"
    }
  },
  "scripts": {
    "build": "tsup",
    "lint": "biome check",
    "lint:fix": "biome check --write",
    "test": "bun test"
  },
  "dependencies": {
    "sqlite-vec": "^0.1.7-alpha.2"
  },
  "peerDependencies": {
    "better-sqlite3": ">=9.0.0"
  },
  "peerDependenciesMeta": {
    "better-sqlite3": {
      "optional": true
    }
  },
  "devDependencies": {
    "@biomejs/biome": "^2.3.11",
    "@types/better-sqlite3": "^7.6.8",
    "@types/bun": "latest",
    "tsup": "^8.0.0",
    "typescript": "^5"
  }
}
```

**Step 3: Create tsconfig.json**

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "ESNext",
    "moduleResolution": "bundler",
    "declaration": true,
    "strict": true,
    "noEmit": true,
    "esModuleInterop": true,
    "skipLibCheck": true,
    "forceConsistentCasingInFileNames": true,
    "resolveJsonModule": true,
    "isolatedModules": true,
    "types": ["bun-types"]
  },
  "include": ["src"],
  "exclude": ["node_modules", "dist"]
}
```

**Step 4: Create biome.json**

```json
{
  "$schema": "https://biomejs.dev/schemas/2.3.11/schema.json",
  "organizeImports": { "enabled": true },
  "linter": {
    "enabled": true,
    "rules": { "recommended": true }
  },
  "formatter": {
    "enabled": true,
    "indentStyle": "tab"
  }
}
```

**Step 5: Create .gitignore**

```
node_modules/
dist/
*.sqlite
*.sqlite-journal
```

**Step 6: Create tsup.config.ts**

```ts
import { defineConfig } from "tsup";

export default defineConfig({
	entry: ["src/index.ts"],
	format: ["esm", "cjs"],
	dts: true,
	clean: true,
	external: ["bun:sqlite", "better-sqlite3"],
});
```

**Step 7: Install dependencies and commit**

```bash
cd /Users/mayk/Projects/private/agent-memories
bun install
git add package.json tsconfig.json biome.json .gitignore tsup.config.ts bun.lock
git commit -m "chore: scaffold agent-memories project"
```

---

### Task 2: Core Type Definitions

**Files:**
- Create: `src/types.ts`

**Step 1: Create all interfaces and types**

```ts
// src/types.ts

export interface Embedder {
	embed(text: string): Promise<Float32Array>;
	getDimensions?(): number;
}

export interface Store {
	initialize(dimensions: number): Promise<void>;
	insert(
		id: string,
		embedding: Float32Array,
		data: Record<string, unknown>,
	): Promise<void>;
	search(
		embedding: Float32Array,
		options: SearchOptions,
	): Promise<SearchResult[]>;
	delete(id: string): Promise<void>;
	close(): Promise<void>;
}

export interface SearchOptions {
	limit?: number;
	maxDistance?: number;
	filter?: Record<string, unknown>;
}

export interface SearchResult {
	id: string;
	data: Record<string, unknown>;
	distance: number;
}

export interface Reranker {
	rerank(
		query: string,
		results: SearchResult[],
		limit: number,
	): Promise<SearchResult[]>;
}

export interface AgentMemoriesConfig {
	store?: Store;
	embedder?: Embedder;
	reranker?: Reranker;
	defaultSearchOptions?: Partial<SearchOptions>;
}

export interface InsertInput {
	id?: string;
	data: Record<string, unknown>;
	embedText: string;
}

export interface InsertResult {
	id: string;
}

export interface OpenAICompatibleEmbedderConfig {
	baseUrl?: string;
	apiKey?: string;
	model?: string;
	dimensions?: number;
}

export interface SqliteStoreConfig {
	path?: string;
	filterableFields?: string[];
}
```

**Step 2: Run lint to verify**

```bash
bun biome check src/types.ts
```
Expected: No errors.

**Step 3: Commit**

```bash
git add src/types.ts
git commit -m "feat: add core type definitions and interfaces"
```

---

### Task 3: OpenAICompatibleEmbedder

**Files:**
- Create: `src/embedder/__tests__/openai-compatible.test.ts`
- Create: `src/embedder/openai-compatible.ts`

**Step 1: Write failing tests**

```ts
// src/embedder/__tests__/openai-compatible.test.ts
import { afterEach, beforeEach, describe, expect, mock, test } from "bun:test";
import { OpenAICompatibleEmbedder } from "../openai-compatible";

describe("OpenAICompatibleEmbedder", () => {
	const originalFetch = globalThis.fetch;

	afterEach(() => {
		globalThis.fetch = originalFetch;
	});

	function mockFetchResponse(embedding: number[]) {
		globalThis.fetch = mock(() =>
			Promise.resolve(
				new Response(
					JSON.stringify({
						data: [{ embedding, index: 0 }],
					}),
				),
			),
		) as typeof fetch;
	}

	test("sends correct request to embeddings endpoint", async () => {
		mockFetchResponse([1, 2, 3, 4]);

		const embedder = new OpenAICompatibleEmbedder({
			baseUrl: "http://test-server/v1",
			model: "test-model",
		});

		await embedder.embed("hello world");

		expect(globalThis.fetch).toHaveBeenCalledWith(
			"http://test-server/v1/embeddings",
			expect.objectContaining({
				method: "POST",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({
					model: "test-model",
					input: "hello world",
				}),
			}),
		);
	});

	test("sends Authorization header when apiKey is provided", async () => {
		mockFetchResponse([1, 2, 3, 4]);

		const embedder = new OpenAICompatibleEmbedder({
			baseUrl: "http://test-server/v1",
			apiKey: "test-key",
		});

		await embedder.embed("hello");

		expect(globalThis.fetch).toHaveBeenCalledWith(
			expect.any(String),
			expect.objectContaining({
				headers: {
					"Content-Type": "application/json",
					Authorization: "Bearer test-key",
				},
			}),
		);
	});

	test("returns Float32Array from embedding response", async () => {
		mockFetchResponse([0.1, 0.2, 0.3, 0.4]);

		const embedder = new OpenAICompatibleEmbedder({
			baseUrl: "http://test-server/v1",
		});

		const result = await embedder.embed("test");

		expect(result).toBeInstanceOf(Float32Array);
		expect(result.length).toBe(4);
		expect(result[0]).toBeCloseTo(0.1);
	});

	test("throws on non-ok response", async () => {
		globalThis.fetch = mock(() =>
			Promise.resolve(new Response("Server error", { status: 500 })),
		) as typeof fetch;

		const embedder = new OpenAICompatibleEmbedder({
			baseUrl: "http://test-server/v1",
		});

		await expect(embedder.embed("test")).rejects.toThrow(
			"Embeddings error 500",
		);
	});

	test("throws on empty embedding response", async () => {
		globalThis.fetch = mock(() =>
			Promise.resolve(
				new Response(JSON.stringify({ data: [] })),
			),
		) as typeof fetch;

		const embedder = new OpenAICompatibleEmbedder({
			baseUrl: "http://test-server/v1",
		});

		await expect(embedder.embed("test")).rejects.toThrow(
			"empty embedding",
		);
	});

	test("getDimensions returns configured value", () => {
		const embedder = new OpenAICompatibleEmbedder({ dimensions: 1024 });
		expect(embedder.getDimensions()).toBe(1024);
	});

	test("getDimensions returns undefined when not configured", () => {
		const embedder = new OpenAICompatibleEmbedder();
		expect(embedder.getDimensions()).toBeUndefined();
	});

	test("defaults to Ollama localhost and mxbai-embed-large", async () => {
		mockFetchResponse([1, 2, 3]);

		const embedder = new OpenAICompatibleEmbedder();
		await embedder.embed("test");

		expect(globalThis.fetch).toHaveBeenCalledWith(
			"http://localhost:11434/v1/embeddings",
			expect.objectContaining({
				body: expect.stringContaining('"model":"mxbai-embed-large"'),
			}),
		);
	});
});
```

**Step 2: Run tests to verify they fail**

```bash
bun test src/embedder/__tests__/openai-compatible.test.ts
```
Expected: FAIL — module `../openai-compatible` not found.

**Step 3: Implement the embedder**

```ts
// src/embedder/openai-compatible.ts
import type { Embedder, OpenAICompatibleEmbedderConfig } from "../types";

const DEFAULT_BASE_URL = "http://localhost:11434/v1";
const DEFAULT_MODEL = "mxbai-embed-large";

export class OpenAICompatibleEmbedder implements Embedder {
	private baseUrl: string;
	private apiKey: string | undefined;
	private model: string;
	private configuredDimensions: number | undefined;

	constructor(config?: OpenAICompatibleEmbedderConfig) {
		this.baseUrl = config?.baseUrl ?? DEFAULT_BASE_URL;
		this.apiKey = config?.apiKey;
		this.model = config?.model ?? DEFAULT_MODEL;
		this.configuredDimensions = config?.dimensions;
	}

	async embed(text: string): Promise<Float32Array> {
		const headers: Record<string, string> = {
			"Content-Type": "application/json",
		};
		if (this.apiKey) {
			headers.Authorization = `Bearer ${this.apiKey}`;
		}

		const response = await fetch(`${this.baseUrl}/embeddings`, {
			method: "POST",
			headers,
			body: JSON.stringify({
				model: this.model,
				input: text,
			}),
		});

		if (!response.ok) {
			const body = await response.text();
			throw new Error(`Embeddings error ${response.status}: ${body}`);
		}

		const data = (await response.json()) as {
			data?: { embedding?: number[]; index: number }[];
		};
		const embedding = data.data?.[0]?.embedding;

		if (!embedding || embedding.length === 0) {
			throw new Error("Embeddings API returned empty embedding");
		}

		return new Float32Array(embedding);
	}

	getDimensions(): number | undefined {
		return this.configuredDimensions;
	}
}
```

**Step 4: Run tests to verify they pass**

```bash
bun test src/embedder/__tests__/openai-compatible.test.ts
```
Expected: All 8 tests PASS.

**Step 5: Lint and commit**

```bash
bun biome check --write src/embedder/
git add src/embedder/
git commit -m "feat: add OpenAICompatibleEmbedder with tests"
```

---

### Task 4: SqliteStore

**Files:**
- Create: `src/store/__tests__/sqlite-store.test.ts`
- Create: `src/store/sqlite-store.ts`

**Step 1: Write failing tests**

Note: These are integration tests using real SQLite + sqlite-vec. Use temp directories for database files.

```ts
// src/store/__tests__/sqlite-store.test.ts
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { SqliteStore } from "../sqlite-store";

const DIMENSIONS = 4;

function makeVector(seed: number): Float32Array {
	const vec = new Float32Array(DIMENSIONS);
	for (let i = 0; i < DIMENSIONS; i++) {
		vec[i] = Math.sin(seed * (i + 1));
	}
	// Normalize to unit vector for cosine similarity
	let norm = 0;
	for (let i = 0; i < DIMENSIONS; i++) {
		norm += vec[i] * vec[i];
	}
	norm = Math.sqrt(norm);
	for (let i = 0; i < DIMENSIONS; i++) {
		vec[i] /= norm;
	}
	return vec;
}

describe("SqliteStore", () => {
	let tempDir: string;
	let store: SqliteStore;

	beforeEach(async () => {
		tempDir = await mkdtemp(join(tmpdir(), "agent-memories-test-"));
		store = new SqliteStore({ path: join(tempDir, "test.sqlite") });
		await store.initialize(DIMENSIONS);
	});

	afterEach(async () => {
		await store.close();
		await rm(tempDir, { recursive: true });
	});

	test("initialize creates tables without error", async () => {
		// If we got here, initialize succeeded in beforeEach
		expect(true).toBe(true);
	});

	test("insert stores a document", async () => {
		const vec = makeVector(1);
		await store.insert("doc-1", vec, { title: "Test document" });

		// Verify by searching — should find it
		const results = await store.search(vec, { limit: 1 });
		expect(results).toHaveLength(1);
		expect(results[0].id).toBe("doc-1");
		expect(results[0].data).toEqual({ title: "Test document" });
	});

	test("search returns results sorted by distance", async () => {
		const vec1 = makeVector(1);
		const vec2 = makeVector(2);
		const vec3 = makeVector(100); // very different

		await store.insert("close", vec1, { label: "close" });
		await store.insert("medium", vec2, { label: "medium" });
		await store.insert("far", vec3, { label: "far" });

		const results = await store.search(vec1, { limit: 3 });

		expect(results).toHaveLength(3);
		// First result should be the closest (itself)
		expect(results[0].id).toBe("close");
		expect(results[0].distance).toBeCloseTo(0, 1);
		// Distances should be ascending
		expect(results[0].distance).toBeLessThanOrEqual(results[1].distance);
		expect(results[1].distance).toBeLessThanOrEqual(results[2].distance);
	});

	test("search respects limit", async () => {
		const vec = makeVector(1);
		await store.insert("a", vec, { n: 1 });
		await store.insert("b", makeVector(2), { n: 2 });
		await store.insert("c", makeVector(3), { n: 3 });

		const results = await store.search(vec, { limit: 2 });
		expect(results).toHaveLength(2);
	});

	test("search respects maxDistance", async () => {
		await store.insert("close", makeVector(1), { label: "close" });
		await store.insert("far", makeVector(100), { label: "far" });

		const results = await store.search(makeVector(1), {
			limit: 10,
			maxDistance: 0.01,
		});

		// Only the exact match should be within distance 0.01
		expect(results).toHaveLength(1);
		expect(results[0].id).toBe("close");
	});

	test("delete removes a document", async () => {
		const vec = makeVector(1);
		await store.insert("to-delete", vec, { label: "delete me" });

		await store.delete("to-delete");

		const results = await store.search(vec, { limit: 10 });
		expect(results).toHaveLength(0);
	});

	test("insert with duplicate id throws", async () => {
		const vec = makeVector(1);
		await store.insert("dup", vec, { n: 1 });

		await expect(
			store.insert("dup", makeVector(2), { n: 2 }),
		).rejects.toThrow();
	});
});

describe("SqliteStore with filterable fields", () => {
	let tempDir: string;
	let store: SqliteStore;

	beforeEach(async () => {
		tempDir = await mkdtemp(join(tmpdir(), "agent-memories-filter-test-"));
		store = new SqliteStore({
			path: join(tempDir, "test.sqlite"),
			filterableFields: ["severity", "category"],
		});
		await store.initialize(DIMENSIONS);
	});

	afterEach(async () => {
		await store.close();
		await rm(tempDir, { recursive: true });
	});

	test("search with filter narrows results", async () => {
		const vec = makeVector(1);
		await store.insert("high-1", vec, {
			severity: "high",
			msg: "important",
		});
		await store.insert("low-1", makeVector(1.01), {
			severity: "low",
			msg: "minor",
		});

		const results = await store.search(vec, {
			limit: 10,
			filter: { severity: "high" },
		});

		expect(results.every((r) => r.data.severity === "high")).toBe(true);
	});

	test("search with multiple filters applies all", async () => {
		const vec = makeVector(1);
		await store.insert("match", vec, {
			severity: "high",
			category: "bug",
		});
		await store.insert("partial", makeVector(1.01), {
			severity: "high",
			category: "style",
		});
		await store.insert("none", makeVector(1.02), {
			severity: "low",
			category: "style",
		});

		const results = await store.search(vec, {
			limit: 10,
			filter: { severity: "high", category: "bug" },
		});

		expect(results).toHaveLength(1);
		expect(results[0].id).toBe("match");
	});

	test("filter on non-filterable field is ignored", async () => {
		const vec = makeVector(1);
		await store.insert("a", vec, { severity: "high", custom: "value" });

		// "custom" is not in filterableFields — should be ignored
		const results = await store.search(vec, {
			limit: 10,
			filter: { custom: "value" },
		});

		// Should return result since filter is ignored
		expect(results).toHaveLength(1);
	});
});
```

**Step 2: Run tests to verify they fail**

```bash
bun test src/store/__tests__/sqlite-store.test.ts
```
Expected: FAIL — module `../sqlite-store` not found.

**Step 3: Implement SqliteStore**

```ts
// src/store/sqlite-store.ts
import { existsSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import type { SearchOptions, SearchResult, SqliteStoreConfig, Store } from "../types";

type SqliteDatabase = {
	exec(sql: string): void;
	prepare(sql: string): {
		run(...params: unknown[]): void;
		all(...params: unknown[]): Record<string, unknown>[];
	};
	loadExtension(path: string): void;
	transaction<T extends (...args: unknown[]) => unknown>(fn: T): T;
	close(): void;
};

const HOMEBREW_SQLITE_PATHS = [
	"/opt/homebrew/opt/sqlite/lib/libsqlite3.dylib", // Apple Silicon
	"/usr/local/opt/sqlite/lib/libsqlite3.dylib", // Intel
];

export class SqliteStore implements Store {
	private db: SqliteDatabase | null = null;
	private path: string;
	private filterableFields: string[];

	constructor(config?: SqliteStoreConfig) {
		this.path = config?.path ?? "./memories.sqlite";
		this.filterableFields = config?.filterableFields ?? [];
	}

	async initialize(dimensions: number): Promise<void> {
		this.db = await this.createDatabase();
		await this.loadVecExtension();
		this.createTables(dimensions);
	}

	private async createDatabase(): Promise<SqliteDatabase> {
		const dir = dirname(this.path);
		if (!existsSync(dir)) {
			mkdirSync(dir, { recursive: true });
		}

		if (typeof globalThis.Bun !== "undefined") {
			return this.createBunDatabase();
		}

		return this.createNodeDatabase();
	}

	private async createBunDatabase(): Promise<SqliteDatabase> {
		const { Database } = await import("bun:sqlite");

		if (process.platform === "darwin") {
			for (const p of HOMEBREW_SQLITE_PATHS) {
				if (existsSync(p)) {
					Database.setCustomSQLite(p);
					break;
				}
			}
		}

		return new Database(this.path) as unknown as SqliteDatabase;
	}

	private async createNodeDatabase(): Promise<SqliteDatabase> {
		const BetterSqlite3 = (await import("better-sqlite3")).default;
		return new BetterSqlite3(this.path) as unknown as SqliteDatabase;
	}

	private async loadVecExtension(): Promise<void> {
		if (!this.db) throw new Error("Database not initialized");
		const sqliteVec = await import("sqlite-vec");
		sqliteVec.load(this.db);
	}

	private createTables(dimensions: number): void {
		if (!this.db) throw new Error("Database not initialized");

		// Main data table
		let createTableSql = `
			CREATE TABLE IF NOT EXISTS memories (
				id TEXT PRIMARY KEY,
				data JSON NOT NULL,
				created_at TEXT NOT NULL
		`;

		// Add filterable field columns inline
		for (const field of this.filterableFields) {
			createTableSql += `,\n\t\t\t\t_filter_${field} TEXT`;
		}
		createTableSql += "\n\t\t\t)";

		this.db.exec(createTableSql);

		// Create indexes for filterable fields
		for (const field of this.filterableFields) {
			this.db.exec(
				`CREATE INDEX IF NOT EXISTS idx_filter_${field} ON memories(_filter_${field})`,
			);
		}

		// Vector table
		this.db.exec(`
			CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
				id TEXT PRIMARY KEY,
				embedding float[${dimensions}]
			)
		`);
	}

	private toBytes(embedding: Float32Array): Uint8Array {
		return new Uint8Array(
			embedding.buffer,
			embedding.byteOffset,
			embedding.byteLength,
		);
	}

	async insert(
		id: string,
		embedding: Float32Array,
		data: Record<string, unknown>,
	): Promise<void> {
		if (!this.db) throw new Error("Store not initialized");

		const filterCols = this.filterableFields
			.map((f) => `, _filter_${f}`)
			.join("");
		const filterPlaceholders = this.filterableFields.map(() => ", ?").join("");

		const insertMemory = this.db.prepare(
			`INSERT INTO memories (id, data, created_at${filterCols}) VALUES (?, ?, ?${filterPlaceholders})`,
		);
		const insertVec = this.db.prepare(
			"INSERT INTO memories_vec (id, embedding) VALUES (?, ?)",
		);

		const filterValues = this.filterableFields.map(
			(f) => (data[f] as string) ?? null,
		);

		const tx = this.db.transaction(() => {
			insertMemory.run(
				id,
				JSON.stringify(data),
				new Date().toISOString(),
				...filterValues,
			);
			insertVec.run(id, this.toBytes(embedding));
		});
		tx();
	}

	async search(
		embedding: Float32Array,
		options: SearchOptions,
	): Promise<SearchResult[]> {
		if (!this.db) throw new Error("Store not initialized");

		const limit = options.limit ?? 10;
		const params: unknown[] = [this.toBytes(embedding), limit];
		const filterClauses: string[] = [];

		if (options.maxDistance !== undefined) {
			filterClauses.push("v.distance <= ?");
			params.push(options.maxDistance);
		}

		if (options.filter) {
			for (const [key, value] of Object.entries(options.filter)) {
				if (this.filterableFields.includes(key)) {
					filterClauses.push(`m._filter_${key} = ?`);
					params.push(value);
				}
			}
		}

		const whereExtra =
			filterClauses.length > 0
				? `AND ${filterClauses.join(" AND ")}`
				: "";

		const sql = `
			SELECT m.id, m.data, v.distance
			FROM memories_vec v
			JOIN memories m ON m.id = v.id
			WHERE v.embedding MATCH ?
				AND k = ?
				${whereExtra}
			ORDER BY v.distance
		`;

		const rows = this.db.prepare(sql).all(...params) as Array<{
			id: string;
			data: string;
			distance: number;
		}>;

		return rows.map((row) => ({
			id: row.id,
			data: JSON.parse(row.data),
			distance: row.distance,
		}));
	}

	async delete(id: string): Promise<void> {
		if (!this.db) throw new Error("Store not initialized");

		const tx = this.db.transaction(() => {
			this.db!.prepare("DELETE FROM memories WHERE id = ?").run(id);
			this.db!.prepare("DELETE FROM memories_vec WHERE id = ?").run(id);
		});
		tx();
	}

	async close(): Promise<void> {
		this.db?.close();
		this.db = null;
	}
}
```

**Step 4: Run tests to verify they pass**

```bash
bun test src/store/__tests__/sqlite-store.test.ts
```
Expected: All 9 tests PASS.

Note: If `sqliteVec.load(db)` doesn't work on Bun, fall back to manual extension loading:
```ts
private async loadVecExtension(): Promise<void> {
    if (!this.db) throw new Error("Database not initialized");
    // Try sqliteVec.load first, fall back to manual resolution
    try {
        const sqliteVec = await import("sqlite-vec");
        sqliteVec.load(this.db);
    } catch {
        // Manual: find vec0 dylib in node_modules
        const { join } = await import("node:path");
        const platform = `${process.platform}-${process.arch === "arm64" ? "arm64" : "x64"}`;
        const extPath = join(
            process.cwd(),
            `node_modules/sqlite-vec-${platform === "darwin-arm64" ? "darwin-arm64" : platform}/vec0`,
        );
        this.db.loadExtension(extPath);
    }
}
```

**Step 5: Lint and commit**

```bash
bun biome check --write src/store/
git add src/store/
git commit -m "feat: add SqliteStore with vector search and filterable fields"
```

---

### Task 5: AgentMemories Main Class

**Files:**
- Create: `src/__tests__/agent-memories.test.ts`
- Create: `src/agent-memories.ts`

**Step 1: Write failing tests**

Tests use mock Store and Embedder to unit-test the pipeline logic.

```ts
// src/__tests__/agent-memories.test.ts
import { describe, expect, mock, test } from "bun:test";
import { AgentMemories } from "../agent-memories";
import type { Embedder, Reranker, SearchOptions, SearchResult, Store } from "../types";

function createMockEmbedder(dims = 4): Embedder {
	return {
		embed: mock(async (_text: string) => {
			return new Float32Array(dims).fill(0.5);
		}),
		getDimensions: () => dims,
	};
}

function createMockStore(): Store & {
	inserted: Array<{ id: string; embedding: Float32Array; data: Record<string, unknown> }>;
	searchResults: SearchResult[];
} {
	const inserted: Array<{
		id: string;
		embedding: Float32Array;
		data: Record<string, unknown>;
	}> = [];
	const searchResults: SearchResult[] = [];

	return {
		inserted,
		searchResults,
		initialize: mock(async (_dims: number) => {}),
		insert: mock(
			async (
				id: string,
				embedding: Float32Array,
				data: Record<string, unknown>,
			) => {
				inserted.push({ id, embedding, data });
			},
		),
		search: mock(
			async (
				_embedding: Float32Array,
				_options: SearchOptions,
			): Promise<SearchResult[]> => {
				return searchResults;
			},
		),
		delete: mock(async (_id: string) => {}),
		close: mock(async () => {}),
	};
}

describe("AgentMemories", () => {
	test("insert embeds text and stores in store", async () => {
		const embedder = createMockEmbedder();
		const store = createMockStore();
		const memories = new AgentMemories({ store, embedder });

		const result = await memories.insert({
			data: { msg: "hello" },
			embedText: "embed this",
		});

		expect(embedder.embed).toHaveBeenCalledWith("embed this");
		expect(store.initialize).toHaveBeenCalledWith(4);
		expect(store.insert).toHaveBeenCalledTimes(1);
		expect(store.inserted[0].data).toEqual({ msg: "hello" });
		expect(result.id).toBeDefined();
	});

	test("insert uses provided id", async () => {
		const embedder = createMockEmbedder();
		const store = createMockStore();
		const memories = new AgentMemories({ store, embedder });

		const result = await memories.insert({
			id: "custom-id",
			data: { msg: "hello" },
			embedText: "embed this",
		});

		expect(result.id).toBe("custom-id");
		expect(store.inserted[0].id).toBe("custom-id");
	});

	test("insert auto-generates UUID when id not provided", async () => {
		const embedder = createMockEmbedder();
		const store = createMockStore();
		const memories = new AgentMemories({ store, embedder });

		const r1 = await memories.insert({
			data: { n: 1 },
			embedText: "a",
		});
		const r2 = await memories.insert({
			data: { n: 2 },
			embedText: "b",
		});

		expect(r1.id).not.toBe(r2.id);
		expect(r1.id).toMatch(
			/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/,
		);
	});

	test("search runs embed → store.search pipeline", async () => {
		const embedder = createMockEmbedder();
		const store = createMockStore();
		store.searchResults.push({
			id: "r1",
			data: { msg: "found" },
			distance: 0.1,
		});

		const memories = new AgentMemories({ store, embedder });
		const results = await memories.search("find me", { limit: 5 });

		expect(embedder.embed).toHaveBeenCalledWith("find me");
		expect(store.search).toHaveBeenCalledTimes(1);
		expect(results).toHaveLength(1);
		expect(results[0].data).toEqual({ msg: "found" });
	});

	test("search applies reranker when configured", async () => {
		const embedder = createMockEmbedder();
		const store = createMockStore();
		store.searchResults.push(
			{ id: "a", data: { n: 1 }, distance: 0.1 },
			{ id: "b", data: { n: 2 }, distance: 0.2 },
		);

		const reranker: Reranker = {
			rerank: mock(
				async (
					_query: string,
					results: SearchResult[],
					_limit: number,
				) => {
					return results.reverse();
				},
			),
		};

		const memories = new AgentMemories({ store, embedder, reranker });
		const results = await memories.search("query", { limit: 2 });

		expect(reranker.rerank).toHaveBeenCalledTimes(1);
		expect(results[0].id).toBe("b"); // reversed by reranker
	});

	test("search merges defaultSearchOptions with call options", async () => {
		const embedder = createMockEmbedder();
		const store = createMockStore();

		const memories = new AgentMemories({
			store,
			embedder,
			defaultSearchOptions: { limit: 3, maxDistance: 0.5 },
		});

		await memories.search("query", { limit: 7 });

		// limit should be overridden to 7, maxDistance should be 0.5 from defaults
		const searchCall = (store.search as ReturnType<typeof mock>).mock
			.calls[0];
		expect(searchCall[1]).toEqual({
			limit: 7,
			maxDistance: 0.5,
		});
	});

	test("searchMultiple deduplicates by id keeping best distance", async () => {
		const embedder = createMockEmbedder();
		const store = createMockStore();

		let callCount = 0;
		store.search = mock(async () => {
			callCount++;
			if (callCount === 1) {
				return [
					{ id: "shared", data: { n: 1 }, distance: 0.3 },
					{ id: "only-q1", data: { n: 2 }, distance: 0.1 },
				];
			}
			return [
				{ id: "shared", data: { n: 1 }, distance: 0.1 }, // better distance
				{ id: "only-q2", data: { n: 3 }, distance: 0.2 },
			];
		});

		const memories = new AgentMemories({ store, embedder });
		const results = await memories.searchMultiple(["q1", "q2"], {
			limit: 10,
		});

		expect(embedder.embed).toHaveBeenCalledTimes(2);
		expect(store.search).toHaveBeenCalledTimes(2);

		// "shared" should appear once with distance 0.1 (best)
		const shared = results.find((r) => r.id === "shared");
		expect(shared).toBeDefined();
		expect(shared!.distance).toBe(0.1);

		// All unique results present
		const ids = results.map((r) => r.id);
		expect(ids).toContain("only-q1");
		expect(ids).toContain("only-q2");

		// Sorted by distance
		for (let i = 1; i < results.length; i++) {
			expect(results[i].distance).toBeGreaterThanOrEqual(
				results[i - 1].distance,
			);
		}
	});

	test("searchMultiple respects limit after dedup", async () => {
		const embedder = createMockEmbedder();
		const store = createMockStore();

		store.search = mock(async () => [
			{ id: "a", data: {}, distance: 0.1 },
			{ id: "b", data: {}, distance: 0.2 },
			{ id: "c", data: {}, distance: 0.3 },
		]);

		const memories = new AgentMemories({ store, embedder });
		const results = await memories.searchMultiple(["q1", "q2"], {
			limit: 2,
		});

		expect(results).toHaveLength(2);
	});

	test("lazy initialization calls store.initialize once", async () => {
		const embedder = createMockEmbedder();
		const store = createMockStore();
		const memories = new AgentMemories({ store, embedder });

		await memories.insert({ data: { n: 1 }, embedText: "a" });
		await memories.insert({ data: { n: 2 }, embedText: "b" });
		await memories.search("c");

		expect(store.initialize).toHaveBeenCalledTimes(1);
	});

	test("auto-detects dimensions when embedder has no getDimensions", async () => {
		const embedder: Embedder = {
			embed: mock(async () => new Float32Array([1, 2, 3])),
			// no getDimensions
		};
		const store = createMockStore();
		const memories = new AgentMemories({ store, embedder });

		await memories.insert({ data: {}, embedText: "test" });

		expect(store.initialize).toHaveBeenCalledWith(3);
	});

	test("close delegates to store", async () => {
		const embedder = createMockEmbedder();
		const store = createMockStore();
		const memories = new AgentMemories({ store, embedder });

		await memories.close();

		expect(store.close).toHaveBeenCalledTimes(1);
	});

	test("delete delegates to store", async () => {
		const embedder = createMockEmbedder();
		const store = createMockStore();
		const memories = new AgentMemories({ store, embedder });

		// Initialize first
		await memories.insert({ data: {}, embedText: "init" });
		await memories.delete("some-id");

		expect(store.delete).toHaveBeenCalledWith("some-id");
	});
});
```

**Step 2: Run tests to verify they fail**

```bash
bun test src/__tests__/agent-memories.test.ts
```
Expected: FAIL — module `../agent-memories` not found.

**Step 3: Implement AgentMemories**

```ts
// src/agent-memories.ts
import { randomUUID } from "node:crypto";
import type {
	AgentMemoriesConfig,
	Embedder,
	InsertInput,
	InsertResult,
	Reranker,
	SearchOptions,
	SearchResult,
	Store,
} from "./types";

export class AgentMemories {
	private store: Store;
	private embedder: Embedder;
	private reranker: Reranker | undefined;
	private defaultSearchOptions: Partial<SearchOptions>;
	private initialized = false;
	private detectedDimensions: number | undefined;

	constructor(config?: AgentMemoriesConfig) {
		if (!config?.store) {
			throw new Error(
				"Store is required. Use SqliteStore or provide a custom Store implementation.",
			);
		}
		if (!config?.embedder) {
			throw new Error(
				"Embedder is required. Use OpenAICompatibleEmbedder or provide a custom Embedder implementation.",
			);
		}
		this.store = config.store;
		this.embedder = config.embedder;
		this.reranker = config.reranker;
		this.defaultSearchOptions = config.defaultSearchOptions ?? {};
	}

	private async ensureInitialized(embedding?: Float32Array): Promise<void> {
		if (this.initialized) return;

		let dimensions = this.embedder.getDimensions?.();

		if (dimensions === undefined && embedding) {
			dimensions = embedding.length;
		}

		if (dimensions === undefined) {
			throw new Error(
				"Cannot determine embedding dimensions. Provide getDimensions() on embedder or call insert/search first.",
			);
		}

		this.detectedDimensions = dimensions;
		await this.store.initialize(dimensions);
		this.initialized = true;
	}

	async insert(input: InsertInput): Promise<InsertResult> {
		const id = input.id ?? randomUUID();
		const embedding = await this.embedder.embed(input.embedText);

		await this.ensureInitialized(embedding);
		await this.store.insert(id, embedding, input.data);

		return { id };
	}

	async search(
		query: string,
		options?: Partial<SearchOptions>,
	): Promise<SearchResult[]> {
		const mergedOptions: SearchOptions = {
			...this.defaultSearchOptions,
			...options,
		};

		const embedding = await this.embedder.embed(query);
		await this.ensureInitialized(embedding);

		const results = await this.store.search(embedding, mergedOptions);

		if (this.reranker) {
			const limit = mergedOptions.limit ?? 10;
			return this.reranker.rerank(query, results, limit);
		}

		return results;
	}

	async searchMultiple(
		queries: string[],
		options?: Partial<SearchOptions>,
	): Promise<SearchResult[]> {
		const mergedOptions: SearchOptions = {
			...this.defaultSearchOptions,
			...options,
		};

		const allResults: SearchResult[] = [];

		for (const query of queries) {
			const results = await this.search(query, mergedOptions);
			allResults.push(...results);
		}

		// Deduplicate by ID, keeping best (lowest) distance
		const bestByID = new Map<string, SearchResult>();
		for (const result of allResults) {
			const existing = bestByID.get(result.id);
			if (!existing || result.distance < existing.distance) {
				bestByID.set(result.id, result);
			}
		}

		const deduplicated = Array.from(bestByID.values());
		deduplicated.sort((a, b) => a.distance - b.distance);

		const limit = mergedOptions.limit ?? 10;
		return deduplicated.slice(0, limit);
	}

	async delete(id: string): Promise<void> {
		await this.store.delete(id);
	}

	async close(): Promise<void> {
		await this.store.close();
	}
}
```

**Step 4: Run tests to verify they pass**

```bash
bun test src/__tests__/agent-memories.test.ts
```
Expected: All 11 tests PASS.

**Step 5: Lint and commit**

```bash
bun biome check --write src/agent-memories.ts src/__tests__/
git add src/agent-memories.ts src/__tests__/
git commit -m "feat: add AgentMemories main class with pipeline search"
```

---

### Task 6: Public Exports

**Files:**
- Create: `src/index.ts`

**Step 1: Create index.ts with all public exports**

```ts
// src/index.ts
export { AgentMemories } from "./agent-memories";
export { SqliteStore } from "./store/sqlite-store";
export { OpenAICompatibleEmbedder } from "./embedder/openai-compatible";

export type {
	AgentMemoriesConfig,
	Embedder,
	InsertInput,
	InsertResult,
	OpenAICompatibleEmbedderConfig,
	Reranker,
	SearchOptions,
	SearchResult,
	SqliteStoreConfig,
	Store,
} from "./types";
```

**Step 2: Verify build works**

```bash
bun run build
```
Expected: `dist/` directory created with `index.js`, `index.cjs`, `index.d.ts`.

**Step 3: Verify exports resolve**

```bash
bun -e "const m = require('./dist/index.cjs'); console.log(Object.keys(m))"
```
Expected: Prints `['AgentMemories', 'SqliteStore', 'OpenAICompatibleEmbedder']`.

**Step 4: Lint and commit**

```bash
bun biome check --write src/index.ts
git add src/index.ts dist/ tsup.config.ts
git commit -m "feat: add public exports and build configuration"
```

---

### Task 7: Integration Test

**Files:**
- Create: `src/__tests__/integration.test.ts`

**Step 1: Write end-to-end integration test**

This test uses real SqliteStore with sqlite-vec and a fake embedder (to avoid needing Ollama running).

```ts
// src/__tests__/integration.test.ts
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { AgentMemories } from "../agent-memories";
import { SqliteStore } from "../store/sqlite-store";
import type { Embedder } from "../types";

const DIMENSIONS = 4;

// Deterministic embedder: produces unique vectors based on text content
// Uses simple hash-to-vector for reproducibility without network calls
function createTestEmbedder(): Embedder {
	return {
		embed: async (text: string) => {
			const vec = new Float32Array(DIMENSIONS);
			for (let i = 0; i < DIMENSIONS; i++) {
				let hash = 0;
				for (let j = 0; j < text.length; j++) {
					hash = (hash * 31 + text.charCodeAt(j) + i * 7) | 0;
				}
				vec[i] = Math.sin(hash);
			}
			// Normalize
			let norm = 0;
			for (let i = 0; i < DIMENSIONS; i++) norm += vec[i] * vec[i];
			norm = Math.sqrt(norm);
			for (let i = 0; i < DIMENSIONS; i++) vec[i] /= norm;
			return vec;
		},
		getDimensions: () => DIMENSIONS,
	};
}

describe("Integration: AgentMemories with SqliteStore", () => {
	let tempDir: string;
	let memories: AgentMemories;

	beforeEach(async () => {
		tempDir = await mkdtemp(join(tmpdir(), "agent-memories-integration-"));
		memories = new AgentMemories({
			store: new SqliteStore({
				path: join(tempDir, "test.sqlite"),
				filterableFields: ["severity"],
			}),
			embedder: createTestEmbedder(),
		});
	});

	afterEach(async () => {
		await memories.close();
		await rm(tempDir, { recursive: true });
	});

	test("full lifecycle: insert, search, delete", async () => {
		// Insert
		const { id } = await memories.insert({
			data: {
				situation: "Missing null check in service handler",
				lesson: "Always validate optional params before use",
				severity: "high",
			},
			embedText: "Missing null check in service handler for optional params",
		});

		expect(id).toBeDefined();

		// Search — same text should match
		const results = await memories.search(
			"null check missing in handler",
			{ limit: 5, maxDistance: 2.0 },
		);

		expect(results.length).toBeGreaterThanOrEqual(1);
		expect(results[0].data.situation).toBe(
			"Missing null check in service handler",
		);

		// Delete
		await memories.delete(id);

		// Verify deleted
		const afterDelete = await memories.search(
			"null check missing in handler",
			{ limit: 5, maxDistance: 2.0 },
		);
		expect(afterDelete).toHaveLength(0);
	});

	test("searchMultiple with deduplication", async () => {
		await memories.insert({
			data: { topic: "error handling" },
			embedText: "error handling in async functions",
		});
		await memories.insert({
			data: { topic: "null safety" },
			embedText: "null safety checks before property access",
		});

		const results = await memories.searchMultiple(
			[
				"error handling patterns",
				"async error handling",
				"null checks",
			],
			{ limit: 10, maxDistance: 2.0 },
		);

		// Should have no duplicate IDs
		const ids = results.map((r) => r.id);
		expect(new Set(ids).size).toBe(ids.length);
	});

	test("filter by metadata field", async () => {
		await memories.insert({
			data: { msg: "critical bug", severity: "high" },
			embedText: "critical bug in production",
		});
		await memories.insert({
			data: { msg: "minor style issue", severity: "low" },
			embedText: "minor style issue in tests",
		});

		const highOnly = await memories.search("bug in code", {
			limit: 10,
			maxDistance: 2.0,
			filter: { severity: "high" },
		});

		expect(highOnly.every((r) => r.data.severity === "high")).toBe(true);
	});
});
```

**Step 2: Run integration tests**

```bash
bun test src/__tests__/integration.test.ts
```
Expected: All 3 tests PASS.

**Step 3: Run full test suite**

```bash
bun test
```
Expected: All tests across all files PASS.

**Step 4: Lint everything and commit**

```bash
bun biome check --write src/
git add src/__tests__/integration.test.ts
git commit -m "test: add end-to-end integration tests"
```

---

### Task 8: README

**Files:**
- Create: `README.md`

**Step 1: Write README**

```markdown
# agent-memories

Pluggable vector memory store for AI agents. Store and retrieve memories using vector similarity search with configurable embedders, storage backends, and rerankers.

## Install

```bash
bun add agent-memories
# or
npm install agent-memories
```

## Quick Start

```ts
import { AgentMemories, SqliteStore, OpenAICompatibleEmbedder } from "agent-memories";

const memories = new AgentMemories({
  store: new SqliteStore({ path: "./my-memories.sqlite" }),
  embedder: new OpenAICompatibleEmbedder(), // defaults to local Ollama
});

// Store
await memories.insert({
  data: { situation: "...", lesson: "..." },
  embedText: "text to embed for similarity search",
});

// Search
const results = await memories.search("query text", { limit: 5 });

// Cleanup
await memories.close();
```

## Custom Implementations

Implement `Store`, `Embedder`, or `Reranker` interfaces for custom backends:

```ts
import { AgentMemories, type Embedder, type Store } from "agent-memories";

class MyStore implements Store { /* ... */ }
class MyEmbedder implements Embedder { /* ... */ }

const memories = new AgentMemories({
  store: new MyStore(),
  embedder: new MyEmbedder(),
});
```

## License

MIT
```

**Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README"
```

---

## Post-Implementation Checklist

After all tasks are complete:

1. Run full test suite: `bun test`
2. Run linter: `bun biome check`
3. Build: `bun run build`
4. Verify dist output has ESM, CJS, and .d.ts files
5. Tag initial version: `git tag v0.0.1`
