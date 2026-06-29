# Scaling And GPU Plan

The text-chat runtime scales around local vLLM throughput and FastAPI concurrency.

Recommended baseline:

- Keep the local OpenAI-compatible vLLM service on a dedicated GPU host.
- Keep the FastAPI app lightweight and horizontally scalable.
- Tune `--max-num-seqs`, context length, and prefix caching against real chat-session load.
- Track latency with `last_llm_ms`, chat duration, active session counts, and LLM error streaks.

Capacity planning should be measured with the actual survey prompt, because the long system prompt and guided JSON shape dominate token cost. Increase app replicas for HTTP concurrency, and add GPU capacity when p95 LLM latency or queueing exceeds the product target.