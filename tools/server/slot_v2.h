#pragma once

#include <cstddef>
#include <cstdint>

struct llama_context;
typedef int32_t llama_token;

// v2 chunked slot save/restore. Same C-level contract as
// llama_state_seq_save_file / llama_state_seq_load_file: returns the byte
// count actually written/read, or 0 on failure.
//
// Layout: a single manifest file (magic "QSV2") at `path`, plus a sibling
// directory `<path-parent>/chunks/<hex[0]>/<hex>` of content-addressed
// chunks (xxhash3-64 of the raw slab content).
//
// chunk_size_tokens controls the K-slab/V-slab token-window granularity used
// for save. Restore always reads the value baked into the manifest.

size_t llama_state_seq_save_file_v2(struct llama_context * ctx,
                         const char * path,
                         int32_t seq_id,
                         const llama_token * tokens, size_t n_tokens,
                         uint32_t chunk_size_tokens);

size_t llama_state_seq_load_file_v2(struct llama_context * ctx,
                         const char * path,
                         int32_t seq_id,
                         llama_token * tokens_out, size_t n_token_capacity,
                         size_t * n_token_count_out);

// Returns 1 for v1 ("qsgg"), 2 for v2 ("QSV2"), 0 if file does not exist
// or first-4-byte sniff is unrecognised.
int llama_state_seq_detect_format(const char * path);
