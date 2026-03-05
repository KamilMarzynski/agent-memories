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
