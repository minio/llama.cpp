# KV Store Format — Manifest + Content-Addressed Chunks

Status: design + reference implementation
Branch: `feat/v2-chunked-slot-save`
Base: upstream master `07eaf919e` (2026-05-06)

This document specifies a chunked, content-addressed on-disk layout
(magic `QSV2`) for the per-session KV state that `llama-server`'s slot
save/restore HTTP API persists. It also describes the `kv_store_v1`
dlopen ABI used to plug remote stores in behind the same code path —
durable, multi-tenant, network-attached. The data lives until
explicitly deleted; the term "cache" is reserved for the in-RAM
runtime structure.

## Motivation

`llama-server`'s slot save/restore today writes a single opaque binary
blob per session (the `qsgg` v1 format). For multi-turn chat, every
turn rewrites the entire file even though the KV cache is append-only
and >99% of the bytes are unchanged from the previous turn. For
multi-tenant deployments, sessions sharing a system prompt store
byte-identical copies of the prefix bytes once per session — there is
no cross-session sharing.

The v1 wire format is *not* the underlying constraint. Internally,
`llama_kv_cache::state_write` emits the K and V tensors token-major within
each layer, so the byte ranges holding tokens 0..N of layer `l`'s K tensor
are deterministic given the model and those tokens — independent of which
slot or session they came from. Two sessions with the same first N tokens
have byte-identical bytes for those token ranges. The single-blob layout is
a consequence of how `llama_state_seq_save_file` chooses to serialize, not
of how the bytes are produced.

This document specifies a v2 on-disk layout that keeps the public C API
unchanged (`llama_state_seq_save_file` / `llama_state_seq_load_file` and the
HTTP `POST /slots/:id?action=save|restore`) but writes a manifest + a set
of content-addressed chunks. Same wire to clients, same model semantics,
but with three properties that v1 cannot express:

1. **Cross-session prefix dedup** — sessions sharing tokens store the
   shared chunks once.
2. **Per-turn delta save** — extending a session by N tokens rewrites only
   the tail chunks; earlier chunks are byte-identical and unchanged on
   disk.
3. **Pluggable backends** — the `chunks/` keyspace is a key→bytes
   namespace; can be local FS, memkv, S3, Redis, etc. — chosen by the
   path scheme on `--slot-save-path`.

## Empirical evidence the design works

Verified on macmini (M4, Qwen2.5-0.5B-Instruct Q4_K_M) on 2026-05-06:

- **Idempotency**: same prompt → same slot, twice → byte-identical files.
  No per-call randomness. ✓
- **Cross-slot determinism**: same prompt → slot 0 vs slot 1 → 86,704 of
  86,736 bytes match at shift +4. The 4-byte shift is a per-stream
  preamble (`cell_count = 0` on stream 0 when the data lives on stream
  1); the K/V tensor data is byte-identical. ✓
- **Cross-prefix dedup**: two prompts sharing a 9-token prefix
  ("You are a helpful assistant. Tell me about ") produce 82.4% of bytes
  identical in runs ≥64 B, distributed as 48 separate slabs of ~2.3 KB
  each — exactly one slab per (layer, K-or-V) covering the shared
  prefix tokens. ✓

Predicted vs observed: 9 shared tokens × 256 B/token (Qwen2.5-0.5B
`k_size_row`) × 24 layers × 2 (K and V) = ~110 KB of shared bytes; file
size 135,952 B; predicted match ≈ 81%. Observed: 82.4%. ✓

## Out of scope

- No changes to `include/llama.h` public C API.
- No changes to `src/llama-context.cpp` `state_seq_write_data` or the
  underlying `llama_io_write_i` / `llama_kv_cache::state_write` / `_read`
  byte layout. The v2 format is a **packaging** change, not a serialization
  change.
- No changes to runtime KV cache layout (no paging, no block manager).
- No changes to model files, kernels, scheduler.
- v2 is opt-in via a server-side flag; v1 stays default until v2 has bedded
  in.

## Surface area

- `tools/server/` slot save/restore handler (~50 LOC of dispatch).
- New helper file under `tools/server/` (~300-500 LOC) implementing the
  manifest writer/reader and chunk store dispatch.
- New CLI flag on `llama-server`: `--slot-save-format {legacy|chunked}`,
  default `legacy`.
- New CLI flag on `llama-server`: `--slot-chunk-tokens <N>`, default 256.
- Optional path-scheme backends loaded via `dlopen` when
  `--slot-save-path` starts with `<scheme>://` (e.g. `memkv://`).

## v1 reference

For each save call, the byte stream produced by
`llama_state_seq_get_data_ext(ctx, dst, size, seq_id, flags)` looks like:

```
+-------------------------------------------------+
| n_stream                                  4 B   |  (== n_seq_max)
+-------------------------------------------------+
| For each stream s in 0..n_stream:               |
|   cell_count                              4 B   |  (== n_tokens for the saved seq, or 0 if seq lives on a different stream)
|   if cell_count > 0:                            |
|     META BLOB (cell_count entries):             |
|       pos                 llama_pos     (4 B)   |
|       n_seq_id            uint32_t      (4 B)   |
|       [optional ext]      ~16 B if MRoPE        |
|       seq_ids[n_seq_id]   n × llama_seq_id      |
|     For each layer l in 0..n_layers:            |
|       k_type              int32_t       (4 B)   |
|       k_size_row          uint64_t      (8 B)   |
|       K_l data            cell_count × k_size_row B  ← TOKEN-MAJOR
|     For each layer l in 0..n_layers:            |
|       v_type              int32_t       (4 B)   |
|       v_size_row          uint64_t      (8 B)   |
|       V_l data            cell_count × v_size_row B  ← TOKEN-MAJOR
|       (if v_trans: per-row transposed instead — see state_write_data)
+-------------------------------------------------+
```

Key observation: each per-layer slab is **token-major within the layer**.
The first `n × k_size_row` bytes of `K_l` are the K-vectors for tokens
[0, n) at layer `l` — bit-deterministic given model and tokens. Same for
`V_l`. Sessions sharing those tokens have byte-identical bytes for those
ranges.

The metadata blob carries per-cell `seq_ids[]` which is the only
per-session-variable component of the data; it is small (~12-20 B/cell)
and stored inline in the v2 manifest.

`llama_state_seq_save_file` is a thin wrapper that prepends a small file
header (`"qsgg"` magic + version + model arch identity hash + tokens
length + tokens) before this byte stream and writes the whole thing to
disk.

## v2 format

A "saved session" in v2 is no longer one file. It is **one manifest** plus
**a set of content-addressed chunk objects** in the `chunks/` keyspace.

### File system layout (local-fs backend)

```
<--slot-save-path>/
  alice.manifest             ← what the server writes when it sees filename=alice.bin in chunked mode
  chunks/
    a/ab12cd3f4567...e5      ← content-addressed chunk, name = lowercase hex of xxhash3 of contents
    f/fe34de9001ab...01
    7/7a8b...
    ...
```

Chunks are sharded one level deep by the first hex byte of the hash to
keep any one directory below ~64K entries on disk.

### Manifest format (binary, v2)

Little-endian fixed fields. All offsets/sizes in bytes. Magic chosen
distinct from v1 ("qsgg") to make detection at-load-time trivial.

```
magic                      4 B   "QSV2"
version                    2 B   1
flags                      2 B   bit 0 = v_trans, bit 1 = MRoPE ext present, bit 2-15 reserved
chunk_size_tokens          4 B   the W used for this manifest (tokens per chunk along the token axis)
n_layers                   4 B
n_tokens                   4 B   (cell_count for the saved seq; per-stream summed if multi-stream)
n_streams                  4 B   from upstream's n_stream
hash_alg                   1 B   1 = xxhash3-64, 2 = xxhash3-128, 3 = blake3 (future)
reserved                   3 B   zero
model_arch_hash            8 B   from the v1 wrapper header — re-asserted here so restore can fail fast on model mismatch
tokens_offset              4 B   file offset to start of tokens[]
tokens_count               4 B
meta_offset                4 B   file offset to start of stream-meta blob
meta_size                  4 B   bytes
k_chunk_table_offset       4 B   file offset to k_chunk_table[]
v_chunk_table_offset       4 B   file offset to v_chunk_table[]
chunk_table_entry_size     2 B   bytes per chunk-table entry (== sizeof hash, depending on hash_alg)
reserved2                  2 B   zero

— variable section —

tokens[]                   tokens_count × sizeof(llama_token)   the saved token sequence
meta_blob                  meta_size bytes                       per-cell metadata, copied verbatim from v1's state_write_meta output
k_chunk_table[]            n_layers × ceil(n_tokens / chunk_size_tokens) entries of chunk_table_entry_size bytes each
v_chunk_table[]            same shape
```

`k_chunk_table[layer][window]` and `v_chunk_table[layer][window]` are the
content-addressed hashes of the corresponding chunk. To reconstruct a
session's bytes, the loader walks both tables in (layer, window) order
and fetches each chunk by its hash.

#### Why hashes inline, not chunk paths

A hash is a fixed-size key into the chunk store. The store decides how to
materialize that key as a path/object/blob. This decoupling lets the same
manifest target a local FS, a memkv cluster, S3, or Redis without any
manifest changes.

#### Why the meta_blob is inline

The per-cell metadata (`pos`, `n_seq_id`, `seq_ids[]`, optional ext)
contains slot-specific information (`seq_ids` differs across slots) and
is small (~12-20 B/cell, ~50 KB even for a 4K-token session). Storing it
inline keeps the per-session-variable bytes co-located with the manifest
and avoids a chunk dedup miss for trivially-different metadata.

### Chunk format

A chunk's bytes are simply the **raw slab content** for one
`(layer, K-or-V, token-window)` slice — exactly the bytes that the v1
serializer would write for that range.

```
chunk = K_l[i*W*k_size_row .. min((i+1)*W, n_tokens) * k_size_row]
   or   V_l[i*W*v_size_row .. min((i+1)*W, n_tokens) * v_size_row]
```

For `v_trans = true`, the chunk holds the transposed-V slice with the
same range semantics. Key derivation is independent of v_trans because
the byte content is what's hashed.

The last chunk in a layer's slab may be partial (fewer than W tokens).
**No padding**. The chunk's length is implied by `n_tokens mod W`.

Chunks have **no internal header** — the manifest carries all the typing
and sizing information. This is what makes them content-addressable: any
two chunks with the same hash have byte-identical raw tensor data.

### Hashing

- Default: **xxhash3-64**. Fast (>10 GB/s on M4 NEON), small (8 B keys),
  good distribution. Already a workspace dep in the memkv backend.
- For very-large deployments (billions of chunks across a fleet), the
  manifest can declare `hash_alg = 2` (xxhash3-128) to push the
  birthday-attack threshold past 2^64. The chunk-table-entry size grows
  to 16 B; everything else is unchanged.
- BLAKE3 reserved as `hash_alg = 3` for users who want collision
  resistance against an adversary (not just accidental). Costs ~3 GB/s
  on M4 — still fast enough for the slot-save path.

### Atomicity

- Chunks are written first (idempotent: putting a chunk that already
  exists is a no-op for the store; the local-fs backend uses
  `O_EXCL` + ignore-EEXIST).
- Manifest is written to a temp path under the same directory and
  `rename(2)`'d into place — atomic on every POSIX filesystem.
- A crash between chunk write and manifest write leaves orphan chunks
  but no half-written state. Garbage collection of orphans is a separate
  GC pass (not in the hot path; not in this v2 spec).

### Backward compatibility (v1 ↔ v2)

`llama_state_seq_load_file` (and the chunked-format reader) detects v1
by reading the first 4 bytes:

- `"qsgg"` → v1 single-blob; defer to existing `llama_state_seq_load_file`.
- `"QSV2"` → v2 chunked manifest; use the chunked reader.
- otherwise → invalid format, fail with the existing
  `"failed to restore"` semantics.

This means a server can load both formats transparently. Saves obey the
`--slot-save-format` flag.

### Save flow

```
slot-save handler in tools/server:

  if args.slot_save_format == "legacy":
      return llama_state_seq_save_file(ctx, path, slot_id, tokens, n_tokens)    // unchanged

  // chunked path:
  size = llama_state_seq_get_size_ext(ctx, slot_id, 0)
  buf  = malloc(size); llama_state_seq_get_data_ext(ctx, buf, size, slot_id, 0)

  layout = parse_v1_byte_stream_layout(buf, size)
    → { n_streams, cell_count_per_stream, meta_offset/size, k_layer_offsets[], k_size_row[], v_layer_offsets[], v_size_row[], v_trans }

  manifest = new manifest header (model id, n_layers, n_tokens, W, hash_alg, ...)
  manifest.tokens   = tokens[..n_tokens]
  manifest.meta_blob = buf[layout.meta_offset .. layout.meta_offset + layout.meta_size]

  for layer in 0..n_layers:
    slab = buf[layout.k_layer_offsets[layer] .. + cell_count * k_size_row]
    for window in 0..ceil(n_tokens / W):
      lo = window * W * k_size_row
      hi = min(lo + W * k_size_row, slab.len())
      chunk = slab[lo..hi]
      hash = xxhash3_64(chunk)
      store.put_if_absent(hash, chunk)
      manifest.k_chunks[layer][window] = hash

  // V identical
  ...

  store.put_manifest_atomic(path, manifest.serialize())
```

Cost: one `_get_data_ext` call (single contiguous buffer), one parse pass
(O(n_layers + n_tokens), pointer arithmetic only — no extra copy), one
hash + put per chunk. The chunk hash and put are independent across
chunks; can be parallelized trivially.

### Restore flow

```
slot-restore handler in tools/server:

  bytes = store.get_manifest(path)
  if bytes[0..4] == "qsgg":
      return llama_state_seq_load_file(ctx, path, slot_id, tokens_out, n_token_capacity, n_token_count_out)

  manifest = parse_v2_manifest(bytes)
  validate(manifest.model_arch_hash matches ctx)
  validate(manifest.n_layers, dtypes match ctx)

  buf = malloc(reconstruct_size(manifest))
  // write the v1 byte stream into `buf` from manifest + chunks
  write n_stream
  for each stream:
    write cell_count_for_stream
    if cell_count > 0:
      write manifest.meta_blob
      for layer in 0..n_layers:
        write k_type, k_size_row
        for window in 0..n_windows:
          chunk = store.get(manifest.k_chunks[layer][window])
          append chunk to buf
      // V identical
      ...

  llama_state_seq_set_data_ext(ctx, buf, buf.len(), slot_id, 0)
```

The reconstructed buffer is byte-identical to what v1 would have written,
so `_set_data_ext` doesn't need any modification. Memory cost is one
buffer allocation equal to the full session size; chunk fetches can be
pipelined to hide latency on a remote backend.

## Backend interface

The chunk store is a small abstraction over a key→bytes namespace.
Loaded via `dlopen(libkv_store_<scheme>.so)` when `--slot-save-path`
has the form `<scheme>://...`. The canonical header is at
`tools/server/kv_store_abi.h`; the vendor-facing specification —
method semantics, memory ownership, threading, error codes, and
versioning rules — is published at
[min.io/memkv/kv-store-abi](https://min.io/memkv/kv-store-abi).

In-tree backends:

- `local-fs`: writes chunks under `<path>/chunks/<hex>` and manifests
  under `<path>/<name>`. Default; no dlopen needed.

Out-of-tree backends (loaded by dlopen):

- `memkv`: chunks are memkv keys keyed by their hash. Manifests are
  memkv keys keyed by name. Lives in `miniohq/memkv` repo, shipped as
  `libkv_store_memkv.so`. Linked against `memkv-client`.

Future:

- `redis`: chunks are Redis keys, manifests are Redis hashes.
- `s3`: chunks are S3 objects, manifests are S3 objects.

## CLI

```
llama-server \
    --slot-save-path <path-or-uri> \
    --slot-save-format {legacy|chunked}      [default legacy]
    --slot-chunk-tokens <N>                  [default 256, only used in chunked mode]
```

Examples:

```bash
# Legacy v1 (default)
llama-server -m model.gguf --slot-save-path /var/cache/slots

# v2 chunked, local FS backend
llama-server -m model.gguf --slot-save-path /var/cache/slots \
    --slot-save-format chunked --slot-chunk-tokens 256

# v2 chunked, memkv backend (memkv backend .so loaded at runtime)
llama-server -m model.gguf --slot-save-path memkv://10.0.0.1:9900/llama \
    --slot-save-format chunked --slot-chunk-tokens 256
```

## Open questions (to resolve in prototype, not block this spec)

1. **`v_trans` mode**: needs verification that the chunk content remains
   content-deterministic across slots. Same hashing logic should apply,
   but the byte layout differs.
2. **`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`** (SWA / recurrent): partial
   states have fewer bytes per token. Chunking still works, but the
   manifest needs to tag whether it represents a partial save so
   `set_data_ext` is called with matching flags.
3. **Multi-stream handling**: when `n_stream > 1` and the saved seq lives
   on a non-zero stream, the byte stream has empty-stream preambles
   (`cell_count=0`). The manifest should reconstruct these on restore;
   we expect `n_streams` to match between save and restore (same model
   + same `-np`).
4. **GC of orphan chunks**: a manifest delete leaves chunks in place.
   Need a periodic refcount/sweep pass, or eager refcounting in the
   manifest writer. Out of scope for the first cut.
5. **Streaming the buffer**: today the chunker materializes the full
   byte stream via `_get_data_ext`. For very long sessions this peaks
   at session-size memory. A future optimization could chunk during
   the write itself by intercepting `llama_io_write_i`, but that
   requires `src/` changes — explicit non-goal for v2.

## Implementation order

1. `tools/server/slot_v2.{h,cc}`: layout parser + manifest read/write +
   local-fs backend.
2. Wire `--slot-save-format` and `--slot-chunk-tokens` through
   `common/arg.cpp`.
3. Dispatch in the slot-save / slot-restore handlers.
4. Add tests under `tools/server/tests/`: round-trip, dedup factor,
   delta save, v1↔v2 boundary.
5. Define the dlopen ABI header and load it lazily when `--slot-save-path`
   has a `<scheme>://` prefix.
6. Bench against macmini (filemode loopback) + coe02 (network) at
   chunk_size_tokens = 64, 128, 256, 512, 1024.

## What this is *not*

- Not a paging proposal. The runtime KV cache stays unified.
- Not a new public C API. The buffer-shaped state APIs already exist
  (`_get_data_ext` / `_set_data_ext`), and our format-detection on read
  preserves the existing file API contract for v1 files.
- Not a replacement for in-process prefix caching (`--cram`). v2 is
  about disk/remote persistence; `--cram` is about in-RAM cross-slot
  prefix reuse. They compose.
- Not coupled to memkv. The local-fs backend is the reference; memkv
  is one of N possible drop-in stores.
