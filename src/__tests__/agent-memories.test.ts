import { describe, expect, mock, test } from "bun:test";
import { AgentMemories } from "../agent-memories";
import type {
	Embedder,
	Reranker,
	SearchOptions,
	SearchResult,
	Store,
} from "../types";

function createMockEmbedder(dims = 4): Embedder {
	return {
		embed: mock(async (_text: string) => {
			return new Float32Array(dims).fill(0.5);
		}),
		getDimensions: () => dims,
	};
}

function createMockStore(): Store & {
	inserted: Array<{
		id: string;
		embedding: Float32Array;
		data: Record<string, unknown>;
	}>;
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
				async (_query: string, results: SearchResult[], _limit: number) => {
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
		const searchCall = (store.search as ReturnType<typeof mock>).mock.calls[0];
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
		expect(shared?.distance).toBe(0.1);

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
