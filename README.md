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
