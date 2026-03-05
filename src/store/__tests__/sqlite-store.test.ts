import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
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
