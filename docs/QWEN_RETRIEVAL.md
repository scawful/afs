# Local file search and Qwen3 retrieval

## Start with the question

Run this from a tracked project with a source profile, or add a project-relative
`--source` directory. The default search runs locally with no model.

```sh
afs context packet --incremental -- "Someone changed the same note. Can my save overwrite their edit?"
```

Look at both the comparison and what follows it. A check on an optional version
only protects edits that supply that version. For overlapping edits the search
adds a short set of terms for version comparisons and conflicts, visible in
`routing.search_hint` with `--json`. Use `--focus` to supply your own terms.
These hints affect search only. Check the returned lines before making claims.

Native Windows paths such as `--source src\afs` are accepted. Keep forward
slashes in shared JSON profiles. On Windows, `--incremental` falls back to
an in-memory index because POSIX mode bits cannot verify a private cache
directory. Look for `index.in_memory` in JSON. On macOS and Linux the cache
tracks changed files by content and excludes files dropped from scope.

Start with distinct files when looking for the implementation of a feature. Run from the project you want to search.

```sh
afs search --mode files --limit 5 'wake an agent on directed mail'
afs search --local-qwen --limit 5 'wake an agent on directed mail'
```

**Files** selects one passage per source file from up to 300 scoped hits. It favors high text and exact ranks alongside symbol and path matches. It loads no neural models. Use plain `afs search` to see multiple passages in a file.

**Local Qwen** normally embeds the query and up to 12 distinct candidate passages, combines their similarity ranks with the first pass, and reranks 6 to 10 candidates when available. It compares the model's yes and no logits and combines the resulting rank with the first pass. Use a limit of 1 to 10. The first pass requires a lexical match somewhere in the candidate file. An empty shortlist skips ranking.

**Full local vectors** can find passages that use different vocabulary. Start with a small project. The first run embeds all eligible chunks in scope locally, which can take a long time. Reuse the same project and context for later searches. Pass `--rebuild` after source changes or replacing weights.

```sh
afs search --local-qwen --semantic --limit 3 --json 'regain access to my account'
```

Keep `--local-qwen` in the command for offline retrieval. Plain `--semantic` uses the existing provider settings and may contact an external service. Provider and model overrides are rejected with local Qwen. No provider discovery, automatic download, or remote fallback is used in this mode. Missing required model files cause an error when the model is needed. Ordinary search, context queries and MCP defaults are unchanged.

## Install and restore

On Apple Silicon use the AFS environment with the `mlx` extra and tokenizers. The tested setup uses Python 3.14, mlx 0.32.5, mlx-embeddings 0.1.0 and tokenizers 0.23.3. Set `AFS_QWEN_ROOT` to override the default `~/models/qwen-retrieval`. Put each original model in its own directory under this root.

- [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) produces 1,024-dimensional passage and instructed query vectors.
- [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) scores pairs using the publisher's prompt and tied output weights.

Each directory needs `config.json`, `tokenizer.json` and `model.safetensors` from the same verified snapshot. Keep the accompanying model card, tokenizer configuration and license. The original pair runs in float16 on the Mac GPU worker and float32 for CPU and one-shot inference. The optional int8 pair is specific to the shortlist worker. `AFS_QWEN_DEVICE=auto` uses the Mac GPU when MLX reports it available and otherwise uses CPU. Set `AFS_QWEN_DEVICE=cpu` to reserve GPU capacity or `AFS_QWEN_DEVICE=gpu` to require GPU support. Allow about 2.4 GB for both sets of GPU worker weights or 4.8 GB at float32, plus working memory.

## 8-bit shortlist default

From the AFS source checkout with the MLX environment, run the converter once. It reads the original pair, applies MLX affine 8-bit quantization with groups of 64, and writes a separate pair to `~/models/qwen-retrieval-int8`. It refuses to overwrite an existing output directory. The converter checks all 197 matrices per model including token embeddings, reloads the files, and writes SHA-256 digests to `manifest.json`. Allow about 1.27 GB for the pair on disk.

```sh
PYTHONPATH=src .venv/bin/python scripts/convert_local_qwen.py
```

From the runtime checkout use one of the following commands to choose the precision for subsequent AFS and Relay shortlist searches.

```sh
PYTHONPATH=src .venv/bin/python -m afs.qwen_worker precision int8
PYTHONPATH=src .venv/bin/python -m afs.qwen_worker precision float16
```

Without a saved preference the worker selects int8 when both converted model directories have all three files and matching MLX quantization settings. Otherwise it uses the original pair. It never combines a converted model with an original model during automatic selection. The preference lives under the private worker directory and takes effect on the next shortlist request. A changed model root rotates the worker. `AFS_QWEN_ROOT` overrides the preference for that client. Keep it pointed at original weights for full semantic indexing. Changing the worker preference leaves full-vector indexes and one-shot inference on their original weights. Use worker status after a search to verify the loaded precision.

## Mac shortlist worker

The AFS launcher sets `AFS_ROOT`, which enables one local worker on macOS for nonempty Qwen shortlists. This covers `afs search --local-qwen`, `afs context packet --local-qwen`, weak matches routed to Qwen by `--auto`, and the corresponding Relay inspector modes. Files-only lookups never start it. Full semantic indexing and search use the caller's own models. A Python caller without `AFS_ROOT` can opt in with `AFS_QWEN_WORKER=1`.

The client selects and filters files for each search. A private Unix socket under `~/.local/state/afs/qwen` carries the question, up to twelve relative paths, excerpts and first-pass scores. The worker returns ranks and scores, keeping the models in memory between requests. It has no network listener or disk cache of questions or answers. Each client still controls its own index. Requests run one at a time. Changes to model file identity, device, runtime or timeout retire the previous worker on the next request.

### Persistent passage embeddings

AFS and Relay reuse passage vectors across worker exits. A cache hit requires the same relative path and preview text, including whitespace. The key includes SHA-256 digests of the embedding model weights, configuration and tokenizer, the effective MLX device and the passage encoding version. Full shortlists embed the query and run the reranker afresh. Reranker-only searches skip the embedding cache entirely. A restarted worker still needs to load both models. Changing the reranker alone does not invalidate passage embeddings.

The worker stores up to 4,096 vectors in `~/.local/state/afs/qwen/passages.sqlite3` (owner only), evicting the oldest insertions first. The database contains digests and derived vectors. Treat it as private. It stores no plaintext paths, source, queries or rankings. Deleted or excluded passages cannot enter a fresh shortlist through the cache, though their vectors may remain until eviction. To clear them, stop the worker between searches and remove that database. Set `AFS_QWEN_WORKER=0` for a one-shot CLI search without passage caching.

Worker status reports cumulative `passage_cache` hits, misses and errors for this process after the first successful cache initialization. A failed open leaves caching disabled for the process. A missing or damaged vector is recomputed. Full semantic indexes are separate.

### Adaptive shortlist ranking

The Mac worker uses the selected reranker alone when Ollama holds a model, when its residency probe is inconclusive, or after a queue wait that observed a memory warning. An offline Ollama server counts as absent. A warning still blocks admission until pressure returns to normal. Critical pressure still stops inference. A clear subsequent request with Ollama absent returns to both encoders.

In reranker-only mode the worker releases any loaded embedding encoder, takes the first 6 to 10 eligible candidates in their supplied file or packet order and combines cross-encoder rank with first-pass rank. It computes no query or passage vectors. This can change which files reach the reranker. Inspect `mode` in worker status and `qwen_reranker.mode` in per-hit signals for `reranker-only`. The full semantic index and one-shot paths are unchanged.

### Search admission and early loading

Explicit local Qwen packets and non-semantic Qwen searches start a best-effort model preload in parallel with source preparation. It can run even if the search ultimately finds no eligible code. It sends no query or document, skips a busy client lock, and starts only at normal pressure with no existing worker socket. The preload selects the reranker alone when Ollama is resident or its status is unknown. Otherwise it selects the embedding model. Files-only, automatic routing, full-vector search and one-shot inference do not request speculative loading.

A shortlist entering the worker queue has one 20-second admission budget across client lock contention, warning pressure, worker startup, and retries before the worker accepts the request. The cross-process lock serializes clients without a FIFO guarantee. Queueing clients poll pressure and give up on critical pressure. A warning at admission can be retried within the original deadline. A worker rejects expired requests before inference. The socket allows 120 seconds for the response after acceptance. Source preparation and accepted inference are outside the admission budget.

Worker status includes `preloaded` if this process completed an early load and `queue_ms` for the most recently accepted search. The latter includes time waiting behind a preload. Check `embedding_loaded` for current residency.

### Memory policy

When Ollama has no local model loaded, the process exits 120 seconds after the last completed search by default. Set `AFS_QWEN_IDLE_SECONDS` to an integer from 1 through 3600 in the invoking environment. The worker clears MLX scratch allocations after inference. It checks Mac memory pressure at least every two seconds while idle. A warning prevents a new model load at startup. The client waits for normal pressure within its admission budget, whether or not Ollama is resident. A persistent warning releases the worker at the next idle check. Critical pressure interrupts processing between model calls. Automatic packet routing keeps file results when Qwen is unavailable. An explicit Qwen request reports an error instead of silently switching modes.

The worker reads only `GET /api/ps` on `127.0.0.1:11434` to check Ollama residency. It sends no queries to Ollama and never loads or unloads Ollama models. When Ollama holds a model, Qwen keeps only the reranker for a burst of adaptive searches. If Ollama loads after a full search, the worker releases the embedding model after six idle seconds or before the next adaptive search. After twenty idle seconds it exits. A shorter configured timeout wins. A warning during a search can release the embedding model as soon as the vector comparisons finish. The next full shortlist recreates it lazily. A timeout or invalid Ollama response selects the shorter retention policy. A refused connection means Ollama is absent.

Worker status includes `ollama_resident` (null if unknown), the effective `idle_seconds`, `embedding_loaded`, `reranker_loaded`, and active MLX bytes after a search. Ollama residency does not establish whether a model is generating.

To inspect or stop the worker from the AFS checkout using its MLX environment, run

```sh
PYTHONPATH=src .venv/bin/python -m afs.qwen_worker status
PYTHONPATH=src .venv/bin/python -m afs.qwen_worker stop
```

Status does not extend the idle timer. For a one-shot reference comparison, prefix the search with `AFS_QWEN_WORKER=0`. Stop any resident worker first to avoid keeping two sets of weights in memory. Float16 scores may differ from float32 and can change close rankings.

## Inspect results

`--json` reports paths, scores, model names and index provenance. For `qwen-shortlist`, `semantic_requested=false` refers to the full index. Inspect the `qwen_embedding` and `qwen_reranker` signals for per-query work. For `qwen-hybrid`, check `semantic_status=ready` and the `semantic` and `qwen_reranker` signals. The final score combines ranks and is not a confidence probability.

Both file search and the shortlist use `.afs/search-qwen` inside the context root. Full vectors use `.afs/search-qwen-full`. Both use shorter passages of 120 words with 24 words of overlap. The original `.afs/search` remains separate. Project scope and sensitivity rules still apply. Excluded sources may explain a missing answer. Avoid weakening those rules to raise a benchmark score.

## Reproduce the comparison

From the repository root with the MLX environment active, run the following. The script indexes only `src/` in temporary storage to exclude the question file. It reports per-question paths, timings, top-one and top-five counts, and mean reciprocal rank at five.

```sh
HF_HUB_OFFLINE=1 PYTHONPATH=src python scripts/eval_local_qwen.py
```

On the eight existing AFS core retrieval cases, text found 3 of 8 expected files in the top five. Files and local Qwen each found 6 of 8. Their mean reciprocal ranks were 0.188, 0.521 and 0.542 respectively. The same cases informed tuning. Treat this as a regression check. It does not measure full-vector indexing or compare against another embedding model. Before changing defaults, test unseen questions from real work and compare latency, retrieval and privacy exclusions.

## Assemble a local context packet

Run from a project root. The default packet uses file ranking. Add `--local-qwen` to rerank code locally.

```sh
afs context packet 'How do directed messages wake an agent?'
afs context packet --local-qwen --chars 2400 'How does the search index handle sensitive paths?'
afs context packet --source src/afs/cli --json 'where is the search command registered?'
```

The packet contains paths, one-based line numbers, and excerpts from the current working copies of Git-tracked files. The default budget of 3,600 characters applies to the rendered packet, including labels. JSON carries additional provenance. When space allows, a matching document occupies one slot. Check its date and applicability before relying on it as a decision.

A project opts in with `docs/local-context.json`. For example, use `{"source":["src"],"references":["docs/decisions.md"]}`. List actual source files or directories and individual Markdown references. Alternatively, pass one or more `--source` paths. These replace the profile and select code only. A packet never searches other repositories or private AFS history. Hidden paths, symlinks, training and data directories, untracked files, the root ignore rules and configured sensitivity exclusions are respected. Review the content before sharing. The filters cannot recognize every possible secret in ordinary source.

Each request uses temporary storage for a fresh snapshot and index, capped at 4,000 eligible files and 64 MiB. It leaves the regular indexes alone and skips AFS CLI invocation history. Shell history and a host application's own logs are separate. There is no automatic send, cloud fallback or cross-project aggregation. Use the existing context pack command for broader session state.

### Search for multiple parts of a task

Use `--focus` to supply one to three short searches for different parts of the same question. For example, to find a caller and the code that handles its request in this repository, run

```sh
afs context packet --incremental --local-qwen \
  --focus 'context packet CLI flags' \
  --focus 'weak file match Qwen routing' \
  'How does the packet command decide whether to rerank?'
```

The main question and each focused search share a filtered snapshot. Results take turns in focus order, with the main question last in each round. The first passage for each file supplies the ranking input. The final excerpt can move to more relevant lines in that file. The merged code list has at most 12 files. When enabled, Qwen ranks that list once against the main question. The main question still determines reference selection. The packet keeps its existing entry and character limits.

Focused searches cost extra lexical lookups and may displace useful context. Use ordinary search for a single topic. For cross-project questions, run a separate packet in each checkout with relevant terms for that project. Each call stays within its own source scope.

### Preserve coverage in a packet

When several focused searches contribute files, the final selection keeps the highest ranked code result and tries to retain the leading file from each focus in order. A filename stem explicitly named in a focus can take priority among its first three matches. It fills remaining slots in rank order. An omitted lead can return from the same 12-file shortlist even if the cross-encoder skipped it. File paths remain unique. A small character budget, reference slot or low entry limit can leave a focus uncovered.

For Yaze, include `src/cli/handlers` in the source scope. A literal command such as `dungeon-list-sprites` in the main question or a focus links its inline C++ GetName string to the handler's ExecuteWithContext or Execute definition and make_unique registration. These links are rebuilt in memory from the filtered tracked files. They help locate code without compiling Yaze. Computed names, macros, other registration conventions and excluded files can leave gaps. Ordinary packets without a focus or matching command keep the previous ranking.

### References and Python callers

A relevant reference still fills an unused slot. In a full packet, asking for documentation or matching the reference title protects its slot. Otherwise a linked Python file in the final slot stays in the packet. For other files AFS compares the concepts the reference would add with those in the last selected source. A source matching at least two query concepts keeps the slot on a tie. This comparison also respects the character budget.

Packet search can follow a single Python call from the first six code candidates to a definition in the same filtered snapshot. It recognizes direct imports, aliases, dotted module names and explicit relative imports. At least two query concepts must match the called symbol. When a top-three result defines the called symbol, AFS can also recover its caller from the first 12 candidates. Up to two linked files can join the 12-file shortlist after the first three hits. The parser reads at most 2 MB of caller and definition sources per packet. It never imports or runs the searched code.

These are static hints. Ambiguous absolute module suffixes, dynamic dispatch, re-exports, nested definitions and unsupported syntax may leave links unresolved. Local shadowing can produce false matches. Verify the excerpt before relying on a link.

### Linked Swift methods and source passages

Packet search follows simple Swift calls from the first six candidates. It can link a typed parameter or a static receiver to a method in a struct, class, enum, actor or extension when the question mentions both type and member concepts. It skips duplicate definitions and scans up to 4 MB of filtered Swift sources for definitions. It does not invoke a compiler. Inference, overloads, shadowed variables, comments and nested types can produce misses or false links.

After ranking, AFS uses Python syntax trees and Swift and C++ declaration patterns to select useful source lines. A short handler that delegates to a named C++ function in the same file can include that helper. A unique small Python handler for an explicitly named operation can be shown in full. Other files get one or more windows around query matches. Registration lines, short files and larger implementations share the character budget according to their available content and ranking. Each excerpt is capped at 2,200 characters for Relay.

In JSON, `start` and `end` bound the excerpt. Use `ranges` for the exact included one-based line intervals. A continuation label such as `… [lines 51-57]` indicates a gap. A trailing ellipsis can mark a truncated individual line. Treat the text as evidence to verify against the source. Distinct ranges are not consecutive statements.

### Second pass over selected source files

After choosing the first windows, AFS checks which search and focus terms are still missing from each source excerpt. It looks for matching operations and follows simple local assignments, branch conditions and outcomes up to 24 lines back and eight lines forward. It can include up to two additional groups of related statements, preserving the original search centers and a match for each previously covered term. Surrounding lines can be displaced. The file list and character budget stay fixed.

This pass uses the same filtered bytes without another model request. It skips references, fixed ranges, clipped lines, files over 30,000 lines and allocations under 260 characters. Names and indentation are heuristics. They cannot prove scope, control flow or whether an answer is complete. Check the returned line intervals when citing a condition and its effect.

### Following return values across files

Packet retrieval can follow a query-matched Python wrapper to an imported function even when the question omits its name. It recognizes a direct return, an awaited call or an immediately returned assignment. An indexed C++ command handler can also lead to a unique free-function implementation when the returned call matches the query. The extra pass contributes at most two links and only uses files already in the filtered snapshot. Python parsing and potential C++ definitions share a 2 MB budget, with at most 32 MB of C++ data scanned for names. These are static hints. Conditional imports, overloaded functions, shadowing, namespaces and indirect dispatch can give ambiguous or incomplete results.

### Cited source answers

From a checkout with a packet profile, run

```sh
afs context packet --grounded --json 'Which conditions enable whole-project search?'
```

The optional `--grounded` step needs a locally installed Ollama `gemma3:4b`. Combine it with `--local-qwen` to rerank first. Plain packet retrieval never starts Gemma. The extractor sends the question and numbered packet lines only to loopback, requests an 8,192-token context and releases the model after the response. It rejects clipped output, unknown IDs and unexpected response fields.

The model selects up to 12 line IDs. AFS reconstructs the exact text, path, source digest and one-based line number in `grounded.facts`. A separate query-based selection can supply up to 12 related lines in `grounded.context`. The plain-text answer lists the cited lines and labels added context. An empty selection reports insufficient evidence. No generated prose is accepted as evidence. A correct citation establishes provenance only. Check surrounding conditions, call sites and file revisions before drawing conclusions. The original packet remains available in JSON.
