export interface Embedder {
	embed(text: string): Promise<Float32Array>;
	getDimensions?(): number | undefined;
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
