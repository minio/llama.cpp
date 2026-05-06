#pragma once

// kv_store_v1 — vendor-neutral dlopen ABI for inference-engine KV state
// persistence backends. A backend ships as a shared object
// (libkv_store_<scheme>.so / .dylib) that exports one symbol:
//
//     extern "C" const kv_store_vtable * kv_store_get_vtable(void);
//
// llama-server resolves the .so when --slot-save-path begins with
// "<scheme>://"; otherwise the in-tree local-fs store is used.
//
// The full vendor-facing specification — semantics, memory ownership,
// threading, error codes, versioning rules, and a worked-example
// skeleton — is published at:
//
//     https://min.io/memkv/kv-store-abi
//
// Stability: this header is the contract between any consumer
// (llama.cpp, oMLX) and any backend (MemKV, Redis, S3, etc.). New
// methods are appended at the end of the vtable and gated by the
// `version` field; consumers MUST check the version before calling
// any method added after v1.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct kv_store_v1 kv_store_v1;

typedef struct {
    // ABI level. 1 = base methods only. 2 = adds prefetch_chunks.
    // Callers must check `version` before invoking any field added after
    // version 1.
    uint32_t version;

    // Open a backend instance from a URI. The URI format is
    // backend-specific; e.g. "memkv://host:port/namespace". Returns NULL
    // on failure.
    kv_store_v1 * (*open)(const char * uri);

    // Close a backend instance opened by `open`.
    void (*close)(kv_store_v1 * self);

    // Put a content-addressed chunk. `hash` is the raw hash bytes (e.g.
    // 8 B for xxh3-64). Idempotent: putting an existing hash is a no-op.
    // The backend MAY buffer the put and flush at the next put_manifest
    // call; callers must therefore order put_chunk strictly before the
    // matching put_manifest.
    // Returns 0 on success, 1 if the chunk already existed, <0 on error.
    int (*put_chunk)(kv_store_v1 * self,
                     const uint8_t * hash, size_t hash_len,
                     const uint8_t * data, size_t data_len);

    // Get a content-addressed chunk. The backend allocates the buffer via
    // malloc(); the caller must `free(*out_data)`. Returns 0 on success,
    // <0 on error or missing chunk.
    int (*get_chunk)(kv_store_v1 * self,
                     const uint8_t * hash, size_t hash_len,
                     uint8_t ** out_data, size_t * out_len);

    // Atomically put the manifest blob under `name`. Implementations MUST
    // flush any pending put_chunk buffer before publishing the manifest
    // so a concurrent reader never sees the manifest before its chunks.
    int (*put_manifest)(kv_store_v1 * self,
                        const char * name,
                        const uint8_t * data, size_t data_len);

    // Get the manifest blob under `name`. Caller must `free(*out_data)`.
    int (*get_manifest)(kv_store_v1 * self,
                        const char * name,
                        uint8_t ** out_data, size_t * out_len);

    int (*delete_manifest)(kv_store_v1 * self, const char * name);

    // ---- version 2 ----

    // Hint that the caller will issue get_chunk for each of `n_hashes`
    // chunks (laid out as `n_hashes` contiguous `hash_len`-byte hashes
    // in `hashes`). The backend may pre-fetch and cache; subsequent
    // get_chunk calls then read from the cache. May be NULL on a
    // version-1 backend; callers must check.
    int (*prefetch_chunks)(kv_store_v1 * self,
                           const uint8_t * hashes,
                           size_t hash_len, size_t n_hashes);
} kv_store_vtable;

#ifdef __cplusplus
}
#endif
