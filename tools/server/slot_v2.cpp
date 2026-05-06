#include "slot_v2.h"
#include "kv_store_abi.h"

#include "llama.h"
#include "log.h"

#define XXH_INLINE_ALL
#include "xxhash/xxhash.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr uint32_t QSV2_MAGIC          = 0x32565351; // "QSV2"
constexpr uint32_t V1_MAGIC            = 0x67677371; // "qsgg"
constexpr uint16_t QSV2_VERSION        = 1;
constexpr uint8_t  HASH_ALG_XXH3_64    = 1;
constexpr uint16_t HASH_BYTES_XXH3_64  = 8;
constexpr uint16_t FLAG_V_TRANS        = 1u << 0;
// The buffer returned by llama_state_seq_get_data_ext (and consumed by
// llama_state_seq_set_data_ext) prefixes the kv_cache byte stream with an
// 8-byte (io_magic, seq_id) preamble. We strip it on save and re-emit it
// on restore. Tracks the constant in src/llama-context.cpp.
constexpr uint32_t IO_MAGIC            = 0xaf143cd8;
constexpr size_t   IO_PREAMBLE_BYTES   = 8;
// Reserved bit for a future MRoPE / per-cell-ext layout. The current parser
// rejects those models, so the flag is never set on disk yet.

// On-disk header for the v2 manifest. Little-endian. All offsets count
// from the start of the manifest file.
struct manifest_header {
    uint32_t magic;
    uint16_t version;
    uint16_t flags;
    uint32_t chunk_size_tokens;
    uint32_t n_layers;
    uint32_t n_tokens;
    uint32_t n_streams;
    uint32_t saved_stream;
    uint8_t  hash_alg;
    uint8_t  reserved0[3];
    int32_t  k_type;
    int32_t  v_type;
    uint64_t k_size_row;
    uint64_t v_size_row;
    uint32_t v_size_el;
    uint32_t n_embd_v_gqa;
    uint32_t tokens_offset;
    uint32_t tokens_count;
    uint32_t meta_offset;
    uint32_t meta_size;
    uint32_t k_chunk_table_offset;
    uint32_t v_chunk_table_offset;
    uint16_t chunk_table_entry_size;
    uint16_t reserved1;
    uint32_t reserved2;
};

static inline void put_u16(std::vector<uint8_t> & v, uint16_t x) {
    uint8_t b[2]; std::memcpy(b, &x, 2); v.insert(v.end(), b, b + 2);
}
static inline void put_u32(std::vector<uint8_t> & v, uint32_t x) {
    uint8_t b[4]; std::memcpy(b, &x, 4); v.insert(v.end(), b, b + 4);
}
static inline void put_u64(std::vector<uint8_t> & v, uint64_t x) {
    uint8_t b[8]; std::memcpy(b, &x, 8); v.insert(v.end(), b, b + 8);
}
static inline uint32_t rd_u32(const uint8_t * p) { uint32_t x; std::memcpy(&x, p, 4); return x; }
static inline uint64_t rd_u64(const uint8_t * p) { uint64_t x; std::memcpy(&x, p, 8); return x; }

// Walk the v1 byte stream produced by llama_state_seq_get_data_ext and
// extract everything we need to chunk it. Returns true if the stream is in
// the (uniform-layer, single saved stream, no-MRoPE) shape we support;
// false otherwise so the caller can fall back to v1.
struct v1_layout {
    uint32_t n_stream     = 0;
    uint32_t saved_stream = 0;
    uint32_t cell_count   = 0;
    bool     v_trans      = false;
    uint32_t n_layer      = 0;
    int32_t  k_type       = 0;
    int32_t  v_type       = 0;
    uint64_t k_size_row   = 0;
    uint64_t v_size_row   = 0; // v_trans=false
    uint32_t v_size_el    = 0; // v_trans=true
    uint32_t n_embd_v_gqa = 0; // v_trans=true
    size_t   meta_offset  = 0; // start of meta blob within the byte stream
    size_t   meta_size    = 0; // bytes
    size_t   k_data_offset = 0; // first byte of layer-0 K data
    size_t   v_data_offset = 0; // first byte of layer-0 V data
    size_t   k_layer_stride = 0; // bytes from start of layer i K data to start of layer i+1 K header
    size_t   v_layer_stride = 0; // same for V
    size_t   k_layer_header = 0; // bytes of header before each layer's K data (12)
    size_t   v_layer_header = 0; // bytes of header before each layer's V data (12)
    size_t   k_slab_size   = 0;  // bytes of K data per layer
    size_t   v_slab_size   = 0;  // bytes of V data per layer
};

bool parse_v1_layout(const uint8_t * buf, size_t size, uint32_t expected_n_layer,
                     v1_layout & out, std::string & err) {
    if (size < IO_PREAMBLE_BYTES + 4) { err = "buffer too small"; return false; }
    if (rd_u32(buf) != IO_MAGIC) {
        err = "io_magic mismatch — buffer not from llama_state_seq_get_data_ext";
        return false;
    }
    size_t off = IO_PREAMBLE_BYTES;
    out.n_stream = rd_u32(buf + off); off += 4;

    bool found_saved = false;
    for (uint32_t s = 0; s < out.n_stream; ++s) {
        if (off + 4 > size) { err = "truncated cell_count"; return false; }
        uint32_t cell_count = rd_u32(buf + off); off += 4;
        if (cell_count == 0) {
            continue;
        }
        if (found_saved) {
            err = "multiple non-empty streams not supported";
            return false;
        }
        found_saved = true;
        out.saved_stream = s;
        out.cell_count = cell_count;

        // Parse meta + layer headers. Meta size depends on whether the model
        // emits the per-cell ext block; we try ext=false first and validate
        // by checking that v_trans/n_layer come out sane. If not, retry
        // ext=true.
        for (int try_ext = 0; try_ext < 2; ++try_ext) {
            const bool has_ext = (try_ext == 1);
            size_t meta_off = off;
            size_t cur = off;
            bool ok = true;
            for (uint32_t i = 0; i < cell_count; ++i) {
                if (cur + 4 + 4 > size) { ok = false; break; }
                cur += 4; // pos
                uint32_t n_seq_id = rd_u32(buf + cur); cur += 4;
                if (has_ext) {
                    if (cur + 16 > size) { ok = false; break; }
                    cur += 16;
                }
                if (cur + (size_t) n_seq_id * 4 > size) { ok = false; break; }
                cur += (size_t) n_seq_id * 4;
            }
            if (!ok) {
                if (try_ext == 1) { err = "meta walk overran buffer"; return false; }
                continue;
            }
            if (cur + 8 > size) {
                if (try_ext == 1) { err = "no room for v_trans/n_layer"; return false; }
                continue;
            }
            uint32_t v_trans = rd_u32(buf + cur);
            uint32_t n_layer = rd_u32(buf + cur + 4);
            if (v_trans > 1 || (expected_n_layer != 0 && n_layer != expected_n_layer)) {
                if (try_ext == 1) {
                    err = "v_trans/n_layer validation failed";
                    return false;
                }
                continue;
            }

            out.meta_offset = meta_off;
            out.meta_size   = cur - meta_off;
            out.v_trans = (v_trans != 0);
            out.n_layer = n_layer;
            cur += 8;

            if (cur + 4 + 8 > size) { err = "no room for layer 0 K header"; return false; }
            out.k_type     = (int32_t) rd_u32(buf + cur); cur += 4;
            out.k_size_row = rd_u64(buf + cur);          cur += 8;
            out.k_layer_header = 12;
            out.k_slab_size = (size_t) cell_count * out.k_size_row;
            out.k_data_offset = cur;
            cur = out.k_data_offset + out.k_slab_size;
            // For layers 1..n_layer-1 K, we read header+data per layer to verify uniformity.
            for (uint32_t l = 1; l < out.n_layer; ++l) {
                if (cur + 12 > size) { err = "K layer header out of range"; return false; }
                int32_t k_type_l = (int32_t) rd_u32(buf + cur); cur += 4;
                uint64_t k_sr_l  = rd_u64(buf + cur);          cur += 8;
                if (k_type_l != out.k_type || k_sr_l != out.k_size_row) {
                    err = "non-uniform K layers — fall back to v1";
                    return false;
                }
                cur += out.k_slab_size;
            }
            // Now positioned at start of layer 0 V header.
            if (cur + 4 + 8 > size) { err = "no room for layer 0 V header"; return false; }
            out.v_type = (int32_t) rd_u32(buf + cur); cur += 4;
            if (!out.v_trans) {
                out.v_size_row = rd_u64(buf + cur); cur += 8;
                out.v_layer_header = 12;
                out.v_slab_size = (size_t) cell_count * out.v_size_row;
            } else {
                out.v_size_el     = rd_u32(buf + cur); cur += 4;
                out.n_embd_v_gqa  = rd_u32(buf + cur); cur += 4;
                out.v_layer_header = 12;
                out.v_slab_size = (size_t) cell_count * out.v_size_el * out.n_embd_v_gqa;
                out.v_size_row = (uint64_t) out.v_size_el * out.n_embd_v_gqa;
            }
            out.v_data_offset = cur;
            cur += out.v_slab_size;
            for (uint32_t l = 1; l < out.n_layer; ++l) {
                if (cur + out.v_layer_header > size) { err = "V layer header out of range"; return false; }
                int32_t v_type_l = (int32_t) rd_u32(buf + cur); cur += 4;
                if (!out.v_trans) {
                    uint64_t v_sr_l = rd_u64(buf + cur); cur += 8;
                    if (v_type_l != out.v_type || v_sr_l != out.v_size_row) {
                        err = "non-uniform V layers — fall back to v1";
                        return false;
                    }
                } else {
                    uint32_t v_se_l = rd_u32(buf + cur); cur += 4;
                    uint32_t v_ne_l = rd_u32(buf + cur); cur += 4;
                    if (v_type_l != out.v_type || v_se_l != out.v_size_el || v_ne_l != out.n_embd_v_gqa) {
                        err = "non-uniform V layers — fall back to v1";
                        return false;
                    }
                }
                cur += out.v_slab_size;
            }
            if (cur != size) {
                // Some streams may follow as empty preambles; if so cur < size
                // and the remainder is (n_stream - s - 1) × 4 bytes of zeros.
                const size_t expected = size - ((size_t) (out.n_stream - s - 1) * 4);
                if (cur != expected) {
                    err = "trailing bytes after V — layout mismatch";
                    return false;
                }
            }

            out.k_layer_stride = out.k_layer_header + out.k_slab_size;
            out.v_layer_stride = out.v_layer_header + out.v_slab_size;
            return true;
        }
    }
    if (!found_saved) {
        err = "no non-empty stream found";
        return false;
    }
    return false;
}

inline std::string hex_bytes(const uint8_t * p, size_t n) {
    std::string s; s.reserve(n * 2);
    static const char h[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        s.push_back(h[p[i] >> 4]);
        s.push_back(h[p[i] & 0xF]);
    }
    return s;
}

// Backend-agnostic interface used by save/load. Returns "" on success or
// an error description; methods do not throw.
struct kv_store {
    virtual ~kv_store() = default;
    virtual std::string put_chunk(const uint8_t * hash, size_t hash_len,
                                  const uint8_t * data, size_t data_len) = 0;
    virtual std::string get_chunk(const uint8_t * hash, size_t hash_len,
                                  std::vector<uint8_t> & out) = 0;
    virtual std::string put_manifest(const char * name,
                                     const uint8_t * data, size_t data_len) = 0;
    virtual std::string get_manifest(const char * name,
                                     std::vector<uint8_t> & out) = 0;
    // Hint to fetch a known-in-advance set of chunks. Default no-op so
    // backends that don't benefit from batching ignore it.
    virtual std::string prefetch(const uint8_t * /*hashes*/,
                                 size_t /*hash_len*/,
                                 size_t /*n_hashes*/) { return ""; }
};

class local_fs_store final : public kv_store {
public:
    explicit local_fs_store(fs::path dir)
        : dir_(std::move(dir)), chunks_dir_(dir_ / "chunks") {}

    std::string put_chunk(const uint8_t * hash, size_t hash_len,
                          const uint8_t * data, size_t data_len) override {
        const std::string h = hex_bytes(hash, hash_len);
        const fs::path subdir = chunks_dir_ / h.substr(0, 1);
        std::error_code ec;
        fs::create_directories(subdir, ec);
        if (ec) return "create_directories: " + ec.message();

        const fs::path final_path = subdir / h;
        if (fs::exists(final_path)) return ""; // dedup hit

        const fs::path tmp_path = subdir / (h + ".tmp");
        {
            std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
            if (!f) return "open chunk tmp: " + tmp_path.string();
            f.write((const char *) data, (std::streamsize) data_len);
            if (!f) return "write chunk tmp";
        }
        fs::rename(tmp_path, final_path, ec);
        if (ec) {
            if (fs::exists(final_path)) { fs::remove(tmp_path, ec); return ""; }
            return "rename chunk: " + ec.message();
        }
        return "";
    }

    std::string get_chunk(const uint8_t * hash, size_t hash_len,
                          std::vector<uint8_t> & out) override {
        const std::string h = hex_bytes(hash, hash_len);
        const fs::path path = chunks_dir_ / h.substr(0, 1) / h;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return "missing chunk: " + path.string();
        const std::streamsize sz = f.tellg();
        f.seekg(0);
        out.resize((size_t) sz);
        f.read((char *) out.data(), sz);
        if (!f) return "short read on chunk: " + path.string();
        return "";
    }

    std::string put_manifest(const char * name,
                             const uint8_t * data, size_t data_len) override {
        const fs::path path = dir_ / name;
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        if (ec) return "create_directories: " + ec.message();
        const fs::path tmp = path.string() + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return "open manifest tmp: " + tmp.string();
            f.write((const char *) data, (std::streamsize) data_len);
            if (!f) return "write manifest tmp";
        }
        fs::rename(tmp, path, ec);
        if (ec) return "rename manifest: " + ec.message();
        return "";
    }

    std::string get_manifest(const char * name,
                             std::vector<uint8_t> & out) override {
        const fs::path path = dir_ / name;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return "open manifest: " + path.string();
        const std::streamsize sz = f.tellg();
        if (sz < 0) return "stat manifest: " + path.string();
        f.seekg(0);
        out.resize((size_t) sz);
        f.read((char *) out.data(), sz);
        if (!f) return "short read on manifest: " + path.string();
        return "";
    }

private:
    fs::path dir_;
    fs::path chunks_dir_;
};

class dlopen_store final : public kv_store {
public:
    dlopen_store(void * handle, const kv_store_vtable * vt, kv_store_v1 * inst)
        : handle_(handle), vt_(vt), inst_(inst) {}

    ~dlopen_store() override {
        if (vt_ && inst_ && vt_->close) vt_->close(inst_);
        if (handle_) dlclose(handle_);
    }

    dlopen_store(const dlopen_store &) = delete;
    dlopen_store & operator=(const dlopen_store &) = delete;

    std::string put_chunk(const uint8_t * hash, size_t hash_len,
                          const uint8_t * data, size_t data_len) override {
        const int rc = vt_->put_chunk(inst_, hash, hash_len, data, data_len);
        if (rc < 0) return "backend put_chunk failed (rc=" + std::to_string(rc) + ")";
        return "";
    }

    std::string get_chunk(const uint8_t * hash, size_t hash_len,
                          std::vector<uint8_t> & out) override {
        uint8_t * buf = nullptr;
        size_t len = 0;
        const int rc = vt_->get_chunk(inst_, hash, hash_len, &buf, &len);
        if (rc < 0 || !buf) return "backend get_chunk failed (rc=" + std::to_string(rc) + ")";
        out.assign(buf, buf + len);
        free(buf);
        return "";
    }

    std::string put_manifest(const char * name,
                             const uint8_t * data, size_t data_len) override {
        const int rc = vt_->put_manifest(inst_, name, data, data_len);
        if (rc < 0) return "backend put_manifest failed (rc=" + std::to_string(rc) + ")";
        return "";
    }

    std::string get_manifest(const char * name,
                             std::vector<uint8_t> & out) override {
        uint8_t * buf = nullptr;
        size_t len = 0;
        const int rc = vt_->get_manifest(inst_, name, &buf, &len);
        if (rc < 0 || !buf) return "backend get_manifest failed (rc=" + std::to_string(rc) + ")";
        out.assign(buf, buf + len);
        free(buf);
        return "";
    }

    std::string prefetch(const uint8_t * hashes, size_t hash_len, size_t n_hashes) override {
        if (vt_->version < 2 || !vt_->prefetch_chunks) return "";
        const int rc = vt_->prefetch_chunks(inst_, hashes, hash_len, n_hashes);
        if (rc < 0) return "backend prefetch_chunks failed (rc=" + std::to_string(rc) + ")";
        return "";
    }

private:
    void * handle_ = nullptr;
    const kv_store_vtable * vt_ = nullptr;
    kv_store_v1 * inst_ = nullptr;
};

// Parse `<scheme>://...` out of a path-like string. Returns the empty
// string for a non-URI path.
std::string uri_scheme(const std::string & p) {
    const auto pos = p.find("://");
    if (pos == std::string::npos) return "";
    for (size_t i = 0; i < pos; ++i) {
        const char c = p[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                        c == '+' || c == '.' || c == '-';
        if (!ok) return "";
    }
    return p.substr(0, pos);
}

#if defined(__APPLE__)
constexpr const char * SHLIB_EXT = ".dylib";
#else
constexpr const char * SHLIB_EXT = ".so";
#endif

// Splits path into (namespace_uri, manifest_name). The manifest_name is the
// last path component (everything after the final '/'). The namespace_uri
// is everything before it, with one trailing '/' stripped.
struct path_split {
    std::string namespace_uri;
    std::string manifest_name;
};

path_split split_manifest_path(const std::string & path) {
    path_split out;
    const auto slash = path.find_last_of('/');
    if (slash == std::string::npos) {
        out.namespace_uri = ".";
        out.manifest_name = path;
    } else {
        out.namespace_uri = path.substr(0, slash);
        out.manifest_name = path.substr(slash + 1);
        if (out.namespace_uri.empty()) out.namespace_uri = "/";
    }
    return out;
}

// Process-wide cache of opened stores keyed by namespace URI (the path
// argument with the manifest filename stripped). Lets a long-running
// server pay TCP-connect / dlopen cost once per backend instead of once
// per save/restore call.
std::mutex g_store_mu;
std::unordered_map<std::string, std::unique_ptr<kv_store>> g_store_cache;

// Returns null on failure. On success the manifest_name out-param is
// populated with the basename of `path`. The returned pointer is owned
// by g_store_cache; callers must not delete it.
kv_store * open_store(const std::string & path,
                        std::string & manifest_name,
                        std::string & err) {
    const std::string scheme = uri_scheme(path);
    const path_split sp = split_manifest_path(path);
    manifest_name = sp.manifest_name;

    {
        std::lock_guard<std::mutex> lock(g_store_mu);
        auto it = g_store_cache.find(sp.namespace_uri);
        if (it != g_store_cache.end()) {
            return it->second.get();
        }
    }

    std::unique_ptr<kv_store> fresh;
    if (scheme.empty()) {
        fresh = std::make_unique<local_fs_store>(fs::path(sp.namespace_uri));
    } else {
        // dlopen the backend .so by convention name. If
        // KV_STORE_LIBRARY_PATH is set, try absolute paths there before
        // falling back to the system resolver — macOS strips
        // DYLD_LIBRARY_PATH from many child processes.
        const std::string libname = "libkv_store_" + scheme + SHLIB_EXT;
        void * handle = nullptr;
        if (const char * dir = std::getenv("KV_STORE_LIBRARY_PATH")) {
            const std::string abs = std::string(dir) + "/" + libname;
            handle = dlopen(abs.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!handle) {
                LOG_WRN("slot_v2: dlopen(%s) failed: %s — falling back to system search\n",
                        abs.c_str(), dlerror() ? dlerror() : "unknown");
            }
        }
        if (!handle) {
            handle = dlopen(libname.c_str(), RTLD_NOW | RTLD_LOCAL);
        }
        if (!handle) {
            err = "dlopen(" + libname + ") failed: " + std::string(dlerror() ? dlerror() : "unknown");
            return nullptr;
        }

        using vtable_getter = const kv_store_vtable * (*)(void);
        auto getter = (vtable_getter) dlsym(handle, "kv_store_get_vtable");
        if (!getter) {
            err = "dlsym(kv_store_get_vtable) failed in " + libname;
            dlclose(handle);
            return nullptr;
        }

        const kv_store_vtable * vt = getter();
        if (!vt || vt->version < 1 || !vt->open || !vt->close ||
            !vt->put_chunk || !vt->get_chunk ||
            !vt->put_manifest || !vt->get_manifest) {
            err = libname + " returned an invalid vtable";
            dlclose(handle);
            return nullptr;
        }

        kv_store_v1 * inst = vt->open(sp.namespace_uri.c_str());
        if (!inst) {
            err = libname + ": open(\"" + sp.namespace_uri + "\") returned NULL";
            dlclose(handle);
            return nullptr;
        }

        fresh = std::make_unique<dlopen_store>(handle, vt, inst);
    }

    std::lock_guard<std::mutex> lock(g_store_mu);
    auto it = g_store_cache.find(sp.namespace_uri);
    if (it != g_store_cache.end()) {
        // Lost the race — discard ours, return the cached one.
        return it->second.get();
    }
    kv_store * raw = fresh.get();
    g_store_cache.emplace(sp.namespace_uri, std::move(fresh));
    return raw;
}

} // namespace

int llama_state_seq_detect_format(const char * path) {
    if (!path) return 0;
    if (!uri_scheme(path).empty()) {
        // For dlopen backends we have no way to peek at the manifest's
        // first 4 bytes without opening the store. Treat any URI path as
        // v2 — v1 has no concept of remote storage.
        return 2;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) return 0;
    uint8_t b[4] = {0};
    f.read((char *) b, 4);
    if (!f) return 0;
    const uint32_t m = rd_u32(b);
    if (m == V1_MAGIC)   return 1;
    if (m == QSV2_MAGIC) return 2;
    return 0;
}

size_t llama_state_seq_save_file_v2(struct llama_context * ctx,
                         const char * path,
                         int32_t seq_id,
                         const llama_token * tokens, size_t n_tokens,
                         uint32_t chunk_size_tokens) {
    if (!ctx || !path || chunk_size_tokens == 0) return 0;

    const struct llama_model * model = llama_get_model(ctx);
    const uint32_t expected_n_layer = (uint32_t) llama_model_n_layer(model);

    const size_t need = llama_state_seq_get_size_ext(ctx, seq_id, 0);
    if (need == 0) {
        LOG_ERR("llama_state_seq_save_file_v2: state_seq_get_size_ext returned 0\n");
        return 0;
    }

    std::vector<uint8_t> buf(need);
    const size_t got = llama_state_seq_get_data_ext(ctx, buf.data(), buf.size(), seq_id, 0);
    if (got == 0 || got > buf.size()) {
        LOG_ERR("llama_state_seq_save_file_v2: state_seq_get_data_ext failed: got=%zu size=%zu\n", got, buf.size());
        return 0;
    }
    buf.resize(got);

    v1_layout L;
    std::string err;
    if (!parse_v1_layout(buf.data(), buf.size(), expected_n_layer, L, err)) {
        LOG_WRN("llama_state_seq_save_file_v2: parse failed (%s) — caller should fall back to v1\n", err.c_str());
        return 0;
    }

    std::string manifest_name;
    std::string oerr;
    kv_store * store = open_store(path, manifest_name, oerr);
    if (!store) {
        LOG_ERR("llama_state_seq_save_file_v2: %s\n", oerr.c_str());
        return 0;
    }

    const uint32_t W = chunk_size_tokens;
    const uint32_t n_windows = (L.cell_count + W - 1) / W;

    // Walk K and V slabs, hash each window, emit chunks. Tables are stored
    // as flat hash sequences in the manifest.
    std::vector<uint8_t> k_table; k_table.reserve((size_t) L.n_layer * n_windows * HASH_BYTES_XXH3_64);
    std::vector<uint8_t> v_table; v_table.reserve((size_t) L.n_layer * n_windows * HASH_BYTES_XXH3_64);

    auto emit_chunks = [&](size_t base_off, size_t layer_stride,
                           uint64_t row_size, uint32_t cells_per_window,
                           std::vector<uint8_t> & table) -> bool {
        for (uint32_t l = 0; l < L.n_layer; ++l) {
            const size_t slab_off = base_off + (size_t) l * layer_stride;
            for (uint32_t w = 0; w < n_windows; ++w) {
                const uint32_t lo_cells = w * cells_per_window;
                const uint32_t hi_cells = std::min(lo_cells + cells_per_window, L.cell_count);
                const size_t off = slab_off + (size_t) lo_cells * row_size;
                const size_t len = (size_t) (hi_cells - lo_cells) * row_size;
                const XXH64_hash_t h = XXH3_64bits(buf.data() + off, len);
                uint8_t hb[8]; std::memcpy(hb, &h, 8);
                std::string e = store->put_chunk(hb, 8, buf.data() + off, len);
                if (!e.empty()) {
                    LOG_ERR("llama_state_seq_save_file_v2: put chunk failed: %s\n", e.c_str());
                    return false;
                }
                table.insert(table.end(), hb, hb + 8);
            }
        }
        return true;
    };

    // For v_trans=true, a layer's V slab is per-row interleaved; chunking by
    // token-window does not preserve per-token byte ranges, so dedup along
    // the token axis won't fire. We still emit one big chunk per layer to
    // capture cross-session same-token-set dedup.
    if (L.v_trans) {
        // K: chunk normally by token window
        if (!emit_chunks(L.k_data_offset, L.k_layer_stride,
                         L.k_size_row, W, k_table)) return 0;
        // V: emit one chunk per layer (window count = 1)
        for (uint32_t l = 0; l < L.n_layer; ++l) {
            const size_t off = L.v_data_offset + (size_t) l * L.v_layer_stride;
            const XXH64_hash_t h = XXH3_64bits(buf.data() + off, L.v_slab_size);
            uint8_t hb[8]; std::memcpy(hb, &h, 8);
            std::string e = store->put_chunk(hb, 8, buf.data() + off, L.v_slab_size);
            if (!e.empty()) {
                LOG_ERR("llama_state_seq_save_file_v2: put V chunk failed: %s\n", e.c_str());
                return 0;
            }
            v_table.insert(v_table.end(), hb, hb + 8);
        }
    } else {
        if (!emit_chunks(L.k_data_offset, L.k_layer_stride,
                         L.k_size_row, W, k_table)) return 0;
        if (!emit_chunks(L.v_data_offset, L.v_layer_stride,
                         L.v_size_row, W, v_table)) return 0;
    }

    // Build the manifest in memory.
    manifest_header H{};
    H.magic              = QSV2_MAGIC;
    H.version            = QSV2_VERSION;
    H.flags              = (uint16_t) ((L.v_trans ? FLAG_V_TRANS : 0));
    H.chunk_size_tokens  = W;
    H.n_layers           = L.n_layer;
    H.n_tokens           = L.cell_count;
    H.n_streams          = L.n_stream;
    H.saved_stream       = L.saved_stream;
    H.hash_alg           = HASH_ALG_XXH3_64;
    H.k_type             = L.k_type;
    H.v_type             = L.v_type;
    H.k_size_row         = L.k_size_row;
    H.v_size_row         = L.v_size_row;
    H.v_size_el          = L.v_size_el;
    H.n_embd_v_gqa       = L.n_embd_v_gqa;
    H.chunk_table_entry_size = HASH_BYTES_XXH3_64;

    const uint32_t header_size = (uint32_t) sizeof(manifest_header);
    H.tokens_offset      = header_size;
    H.tokens_count       = (uint32_t) n_tokens;
    H.meta_offset        = H.tokens_offset + (uint32_t) (n_tokens * sizeof(llama_token));
    H.meta_size          = (uint32_t) L.meta_size;
    H.k_chunk_table_offset = H.meta_offset + H.meta_size;
    H.v_chunk_table_offset = H.k_chunk_table_offset + (uint32_t) k_table.size();

    std::vector<uint8_t> manifest;
    manifest.resize(H.v_chunk_table_offset + v_table.size());
    std::memcpy(manifest.data(), &H, sizeof(H));
    if (n_tokens > 0) {
        std::memcpy(manifest.data() + H.tokens_offset, tokens, n_tokens * sizeof(llama_token));
    }
    if (L.meta_size > 0) {
        std::memcpy(manifest.data() + H.meta_offset, buf.data() + L.meta_offset, L.meta_size);
    }
    std::memcpy(manifest.data() + H.k_chunk_table_offset, k_table.data(), k_table.size());
    std::memcpy(manifest.data() + H.v_chunk_table_offset, v_table.data(), v_table.size());

    std::string werr = store->put_manifest(manifest_name.c_str(), manifest.data(), manifest.size());
    if (!werr.empty()) {
        LOG_ERR("llama_state_seq_save_file_v2: write manifest failed: %s\n", werr.c_str());
        return 0;
    }

    return manifest.size();
}

size_t llama_state_seq_load_file_v2(struct llama_context * ctx,
                         const char * path,
                         int32_t seq_id,
                         llama_token * tokens_out, size_t n_token_capacity,
                         size_t * n_token_count_out) {
    if (!ctx || !path || !tokens_out || !n_token_count_out) return 0;

    std::string manifest_name;
    std::string oerr;
    kv_store * store = open_store(path, manifest_name, oerr);
    if (!store) {
        LOG_ERR("llama_state_seq_load_file_v2: %s\n", oerr.c_str());
        return 0;
    }

    std::vector<uint8_t> mf;
    {
        std::string e = store->get_manifest(manifest_name.c_str(), mf);
        if (!e.empty()) {
            LOG_ERR("llama_state_seq_load_file_v2: %s\n", e.c_str());
            return 0;
        }
    }
    if (mf.size() < sizeof(manifest_header)) {
        LOG_ERR("llama_state_seq_load_file_v2: manifest too small: %zu\n", mf.size());
        return 0;
    }

    manifest_header H{};
    std::memcpy(&H, mf.data(), sizeof(H));
    if (H.magic != QSV2_MAGIC || H.version != QSV2_VERSION) {
        LOG_ERR("llama_state_seq_load_file_v2: bad magic/version: %08x %u\n", H.magic, H.version);
        return 0;
    }
    if (H.hash_alg != HASH_ALG_XXH3_64 || H.chunk_table_entry_size != HASH_BYTES_XXH3_64) {
        LOG_ERR("llama_state_seq_load_file_v2: unsupported hash_alg=%u entry_size=%u\n", H.hash_alg, H.chunk_table_entry_size);
        return 0;
    }

    if ((size_t) H.tokens_count > n_token_capacity) {
        LOG_ERR("llama_state_seq_load_file_v2: token capacity exceeded: %u > %zu\n", H.tokens_count, n_token_capacity);
        return 0;
    }
    std::memcpy(tokens_out, mf.data() + H.tokens_offset, H.tokens_count * sizeof(llama_token));
    *n_token_count_out = H.tokens_count;

    const bool v_trans = (H.flags & FLAG_V_TRANS) != 0;
    const uint32_t W = H.chunk_size_tokens;
    const uint32_t n_windows = (H.n_tokens + W - 1) / W;
    const uint32_t v_windows = v_trans ? 1u : n_windows;

    const size_t k_table_bytes = (size_t) H.n_layers * n_windows * HASH_BYTES_XXH3_64;
    const size_t v_table_bytes = (size_t) H.n_layers * v_windows * HASH_BYTES_XXH3_64;
    if (H.k_chunk_table_offset + k_table_bytes > mf.size() ||
        H.v_chunk_table_offset + v_table_bytes > mf.size()) {
        LOG_ERR("llama_state_seq_load_file_v2: chunk table truncated\n");
        return 0;
    }
    const uint8_t * k_table = mf.data() + H.k_chunk_table_offset;
    const uint8_t * v_table = mf.data() + H.v_chunk_table_offset;

    // Prefetch hint: hand the backend the entire hash list so it can
    // batch-fetch in one round-trip. We pack K + V tables back-to-back
    // since they're already content-addressed and the backend treats the
    // stream as opaque hashes.
    {
        std::vector<uint8_t> all_hashes;
        all_hashes.reserve(k_table_bytes + v_table_bytes);
        all_hashes.insert(all_hashes.end(), k_table, k_table + k_table_bytes);
        all_hashes.insert(all_hashes.end(), v_table, v_table + v_table_bytes);
        const size_t n_hashes = (k_table_bytes + v_table_bytes) / HASH_BYTES_XXH3_64;
        std::string e = store->prefetch(all_hashes.data(), HASH_BYTES_XXH3_64, n_hashes);
        if (!e.empty()) {
            LOG_WRN("llama_state_seq_load_file_v2: prefetch hint failed: %s\n", e.c_str());
            // Non-fatal — get_chunk will fall back to single fetches.
        }
    }

    // Reconstruct the buffer expected by llama_state_seq_set_data_ext:
    // (io_magic, seq_id) preamble + v1 byte stream.
    std::vector<uint8_t> stream;
    put_u32(stream, IO_MAGIC);
    put_u32(stream, (uint32_t) seq_id);
    put_u32(stream, H.n_streams);
    for (uint32_t s = 0; s < H.n_streams; ++s) {
        if (s == H.saved_stream) {
            put_u32(stream, H.n_tokens);
            if (H.meta_size > 0) {
                stream.insert(stream.end(),
                              mf.data() + H.meta_offset,
                              mf.data() + H.meta_offset + H.meta_size);
            }
            put_u32(stream, v_trans ? 1u : 0u);
            put_u32(stream, H.n_layers);
            // Per-layer K
            for (uint32_t l = 0; l < H.n_layers; ++l) {
                put_u32(stream, (uint32_t) H.k_type);
                put_u64(stream, H.k_size_row);
                for (uint32_t w = 0; w < n_windows; ++w) {
                    const uint8_t * h = k_table + ((size_t) l * n_windows + w) * HASH_BYTES_XXH3_64;
                    std::vector<uint8_t> chunk;
                    std::string e = store->get_chunk(h, HASH_BYTES_XXH3_64, chunk);
                    if (!e.empty()) {
                        LOG_ERR("llama_state_seq_load_file_v2: K chunk fetch failed: %s\n", e.c_str());
                        return 0;
                    }
                    stream.insert(stream.end(), chunk.begin(), chunk.end());
                }
            }
            // Per-layer V
            for (uint32_t l = 0; l < H.n_layers; ++l) {
                put_u32(stream, (uint32_t) H.v_type);
                if (!v_trans) {
                    put_u64(stream, H.v_size_row);
                } else {
                    put_u32(stream, H.v_size_el);
                    put_u32(stream, H.n_embd_v_gqa);
                }
                for (uint32_t w = 0; w < v_windows; ++w) {
                    const uint8_t * h = v_table + ((size_t) l * v_windows + w) * HASH_BYTES_XXH3_64;
                    std::vector<uint8_t> chunk;
                    std::string e = store->get_chunk(h, HASH_BYTES_XXH3_64, chunk);
                    if (!e.empty()) {
                        LOG_ERR("llama_state_seq_load_file_v2: V chunk fetch failed: %s\n", e.c_str());
                        return 0;
                    }
                    stream.insert(stream.end(), chunk.begin(), chunk.end());
                }
            }
        } else {
            put_u32(stream, 0); // empty stream preamble
        }
    }

    const size_t nset = llama_state_seq_set_data_ext(ctx, stream.data(), stream.size(), seq_id, 0);
    if (nset == 0) {
        LOG_ERR("llama_state_seq_load_file_v2: state_seq_set_data_ext failed (stream=%zu B)\n", stream.size());
        return 0;
    }
    return mf.size();
}
