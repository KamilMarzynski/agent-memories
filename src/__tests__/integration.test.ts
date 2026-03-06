import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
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
		const results = await memories.search("null check missing in handler", {
			limit: 5,
			maxDistance: 2.0,
		});

		expect(results.length).toBeGreaterThanOrEqual(1);
		expect(results[0].data.situation).toBe(
			"Missing null check in service handler",
		);

		// Delete
		await memories.delete(id);

		// Verify deleted
		const afterDelete = await memories.search("null check missing in handler", {
			limit: 5,
			maxDistance: 2.0,
		});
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
			["error handling patterns", "async error handling", "null checks"],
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
