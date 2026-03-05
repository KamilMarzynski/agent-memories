import { afterEach, describe, expect, mock, test } from "bun:test";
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
			Promise.resolve(new Response(JSON.stringify({ data: [] }))),
		) as typeof fetch;

		const embedder = new OpenAICompatibleEmbedder({
			baseUrl: "http://test-server/v1",
		});

		await expect(embedder.embed("test")).rejects.toThrow("empty embedding");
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
