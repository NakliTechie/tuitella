# Video Memory Study (Batch B)

tuitella needs to answer questions about earlier moments in a video stream ("was an animal here earlier?", "has it left?", "what species visited before?"). Batch B implements the simplest mechanism first — a bounded text log of past typed answers — and records what three stronger visual-memory architectures offer if future benchmarks expose gaps that a text log cannot cover.

## 1. Implemented in Batch B: Rolling text log (`AnswerLogMemory`)

- **Mechanism:** After each frame is evaluated, tuitella appends a compact one-line summary of the frame's factual (non-memory) typed answers and probabilities to a ring buffer (`max_entries`, default 16–32). On the next frame, the buffer is passed as plain `context_text` alongside the current image.
- **Cost:** ~25–40 text tokens per past frame; zero extra vision encodes, zero `llama.cpp` modifications, works on any 2B–4B GGUF on Apple Silicon.
- **Strength:** Directly answers temporal questions about standing observables (presence history, arrivals/departures, prior species/counts) with exact timestamps.
- **Hard limit:** Only remembers what standing questions *already asked*. It cannot retroactively answer a brand-new question about an unasked visual detail from 10 minutes ago.

## 2. Studied, not built yet

| Method | Core mechanism | Storage / compute trade-off | Compatibility with stock `llama-server` |
|---|---|---|---|
| **Memryoshka** (Jeddi et al., arXiv:2611.35456, MIT) | Training-free nested bitstreams for visual tokens (512-dim PCA, 8-bit ordered prefixes, 32–4096 bits/token). A single price-per-bit rule shortens or drops old codes under a fixed byte budget (e.g. 7.2 MB/hr). At query time, LongCLIP retrieves top frames and prefills <=1,000 decoded visual tokens. | Near-zero write compute (no LLM run on write); ~450x less RAM than streaming KV caches; query-time prefill latency scales with retrieved tokens. Authors report 59.7% avg across 6 benchmarks (70.6% StreamingBench, 53.2% OVO-Bench; 80.1% / 60.3% with 4 recent frames) on Qwen2.5-VL-7B. | Requires access to raw vision-encoder tokens and custom token injection into the LLM prefill — not exposed by stock `llama-server` HTTP API. Reference release requires 24 GB NVIDIA GPU. |
| **StreamingVLM** (MIT HAN Lab, MIT) | Sliding KV-cache window over streaming video + attention sink tokens, keeping recent visual/text KV states warm in GPU memory while evicting middle frames. | Bounded GPU KV memory; low per-frame latency once warm; runs every frame through the LLM at write time. | Stock `llama-server` has context shifting, not multimodal-aware sliding KV with custom sink eviction. |
| **StreamTTT** (Apache-2.0, Qwen3-VL) | Test-time training (TTT) recurrent fast-weight layer updated per frame so long-horizon visual history is compressed into fixed-size recurrent state rather than growing KV cache. | Constant memory over arbitrarily long streams; requires TTT-trained weights and custom inference kernel. | Not supported in stock `llama.cpp` / GGUF architectures. |

## 3. Decision for tuitella

Keep `AnswerLogMemory` through Feature Complete and Benchmark. Only consider a visual-token memory (starting with a Memryoshka-style keyframe/token store, or a small keyframe ring buffer using `llamajev`'s multi-image support) if Benchmark shows concrete accuracy gaps on StreamingBench / OVO-Bench that text-log memory cannot close.
