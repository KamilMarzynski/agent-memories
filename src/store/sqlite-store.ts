import { existsSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import type {
	SearchOptions,
	SearchResult,
	SqliteStoreConfig,
	Store,
} from "../types";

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

let bunSqliteConfigured = false;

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

		if (!bunSqliteConfigured && process.platform === "darwin") {
			for (const p of HOMEBREW_SQLITE_PATHS) {
				if (existsSync(p)) {
					Database.setCustomSQLite(p);
					break;
				}
			}
			bunSqliteConfigured = true;
		}

		return new Database(this.path) as unknown as SqliteDatabase;
	}

	private async createNodeDatabase(): Promise<SqliteDatabase> {
		const BetterSqlite3 = (await import("better-sqlite3")).default;
		return new BetterSqlite3(this.path) as unknown as SqliteDatabase;
	}

	private async loadVecExtension(): Promise<void> {
		if (!this.db) throw new Error("Database not initialized");
		try {
			const sqliteVec = await import("sqlite-vec");
			sqliteVec.load(this.db);
		} catch {
			// Manual: find vec0 dylib in node_modules
			const { join } = await import("node:path");
			const platform = `${process.platform}-${process.arch === "arm64" ? "arm64" : "x64"}`;
			const extPath = join(
				process.cwd(),
				`node_modules/sqlite-vec-${platform}/vec0`,
			);
			this.db.loadExtension(extPath);
		}
	}

	private createTables(dimensions: number): void {
		if (!this.db) throw new Error("Database not initialized");

		// Main data table
		let createTableSql = `
			CREATE TABLE IF NOT EXISTS memories (
				id TEXT PRIMARY KEY,
				data JSON NOT NULL,
				created_at TEXT NOT NULL`;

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
			filterClauses.length > 0 ? `AND ${filterClauses.join(" AND ")}` : "";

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
			this.db?.prepare("DELETE FROM memories WHERE id = ?").run(id);
			this.db?.prepare("DELETE FROM memories_vec WHERE id = ?").run(id);
		});
		tx();
	}

	async close(): Promise<void> {
		this.db?.close();
		this.db = null;
	}
}
