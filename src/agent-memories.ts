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
