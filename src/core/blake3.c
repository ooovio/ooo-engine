#include "ue/Hash/Blake3.h"

#include <string.h>

enum {
    CHUNK_START         = 1u << 0,
    CHUNK_END           = 1u << 1,
    PARENT              = 1u << 2,
    ROOT                = 1u << 3,
};

static const uint32_t BLAKE3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};

static const uint8_t MSG_PERMUTATION[16] = {
    2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8
};

static inline uint32_t rotr32(uint32_t w, unsigned c) {
    return (w >> c) | (w << (32 - c));
}

static inline uint32_t load_le32(const uint8_t* p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline void store_le32(uint8_t* p, uint32_t w) {
    p[0] = (uint8_t)(w & 0xFFu);
    p[1] = (uint8_t)((w >> 8) & 0xFFu);
    p[2] = (uint8_t)((w >> 16) & 0xFFu);
    p[3] = (uint8_t)((w >> 24) & 0xFFu);
}

static inline void g_fn(uint32_t state[16], size_t a, size_t b, size_t c, size_t d, uint32_t mx, uint32_t my) {
    state[a] = state[a] + state[b] + mx;
    state[d] = rotr32(state[d] ^ state[a], 16);
    state[c] = state[c] + state[d];
    state[b] = rotr32(state[b] ^ state[c], 12);
    state[a] = state[a] + state[b] + my;
    state[d] = rotr32(state[d] ^ state[a], 8);
    state[c] = state[c] + state[d];
    state[b] = rotr32(state[b] ^ state[c], 7);
}

static void blake3_round(uint32_t state[16], const uint32_t m[16]) {
    g_fn(state, 0, 4, 8,  12, m[0],  m[1]);
    g_fn(state, 1, 5, 9,  13, m[2],  m[3]);
    g_fn(state, 2, 6, 10, 14, m[4],  m[5]);
    g_fn(state, 3, 7, 11, 15, m[6],  m[7]);
    g_fn(state, 0, 5, 10, 15, m[8],  m[9]);
    g_fn(state, 1, 6, 11, 12, m[10], m[11]);
    g_fn(state, 2, 7, 8,  13, m[12], m[13]);
    g_fn(state, 3, 4, 9,  14, m[14], m[15]);
}

static void permute(uint32_t m[16]) {
    uint32_t permuted[16];
    for (int i = 0; i < 16; ++i) permuted[i] = m[MSG_PERMUTATION[i]];
    memcpy(m, permuted, sizeof(permuted));
}

static void compress(const uint32_t cv[8], const uint8_t block[64], uint8_t block_len,
                     uint64_t counter, uint32_t flags, uint32_t out[16]) {
    uint32_t m[16];
    for (int i = 0; i < 16; ++i) m[i] = load_le32(block + i * 4);

    uint32_t state[16] = {
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        BLAKE3_IV[0], BLAKE3_IV[1], BLAKE3_IV[2], BLAKE3_IV[3],
        (uint32_t)counter, (uint32_t)(counter >> 32),
        (uint32_t)block_len, flags
    };

    blake3_round(state, m); permute(m);
    blake3_round(state, m); permute(m);
    blake3_round(state, m); permute(m);
    blake3_round(state, m); permute(m);
    blake3_round(state, m); permute(m);
    blake3_round(state, m); permute(m);
    blake3_round(state, m);

    for (int i = 0; i < 8; ++i) {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    memcpy(out, state, sizeof(state));
}

typedef struct Blake3Output {
    uint32_t input_cv[8];
    uint8_t block[64];
    uint8_t block_len;
    uint64_t counter;
    uint32_t flags;
} Blake3Output;

static void output_chaining_value(const Blake3Output* o, uint8_t out[32]) {
    uint32_t words[16];
    compress(o->input_cv, o->block, o->block_len, o->counter, o->flags, words);
    for (int i = 0; i < 8; ++i) store_le32(out + i * 4, words[i]);
}

static void output_root_bytes(const Blake3Output* o, uint8_t* out, size_t out_len) {
    uint64_t output_block_counter = 0;
    size_t offset = 0;
    while (offset < out_len) {
        uint32_t words[16];
        compress(o->input_cv, o->block, o->block_len, output_block_counter, o->flags | ROOT, words);
        uint8_t block_bytes[64];
        for (int i = 0; i < 16; ++i) store_le32(block_bytes + i * 4, words[i]);
        size_t take = out_len - offset;
        if (take > 64) take = 64;
        memcpy(out + offset, block_bytes, take);
        offset += take;
        output_block_counter++;
    }
}

static void chunk_state_init(OoovioBlake3ChunkState* cs, const uint32_t key[8], uint64_t chunk_counter, uint32_t flags) {
    memcpy(cs->cv, key, 32);
    cs->chunk_counter = chunk_counter;
    memset(cs->buf, 0, sizeof(cs->buf));
    cs->buf_len = 0;
    cs->blocks_compressed = 0;
    cs->flags = flags;
}

static size_t chunk_state_len(const OoovioBlake3ChunkState* cs) {
    return (size_t)OOOVIO_BLAKE3_BLOCK_LEN * cs->blocks_compressed + cs->buf_len;
}

static uint32_t chunk_state_start_flag(const OoovioBlake3ChunkState* cs) {
    return cs->blocks_compressed == 0 ? CHUNK_START : 0u;
}

static void chunk_state_update(OoovioBlake3ChunkState* cs, const uint8_t* input, size_t input_len) {
    while (input_len > 0) {
        if (cs->buf_len == OOOVIO_BLAKE3_BLOCK_LEN) {
            uint32_t out_words[16];
            compress(cs->cv, cs->buf, OOOVIO_BLAKE3_BLOCK_LEN, cs->chunk_counter,
                     cs->flags | chunk_state_start_flag(cs), out_words);
            memcpy(cs->cv, out_words, 32);
            cs->blocks_compressed++;
            cs->buf_len = 0;
            memset(cs->buf, 0, sizeof(cs->buf));
        }
        size_t want = OOOVIO_BLAKE3_BLOCK_LEN - cs->buf_len;
        size_t take = input_len < want ? input_len : want;
        memcpy(cs->buf + cs->buf_len, input, take);
        cs->buf_len = (uint8_t)(cs->buf_len + take);
        input += take;
        input_len -= take;
    }
}

static Blake3Output chunk_state_output(const OoovioBlake3ChunkState* cs) {
    Blake3Output o;
    memcpy(o.input_cv, cs->cv, 32);
    memcpy(o.block, cs->buf, 64);
    o.block_len = cs->buf_len;
    o.counter = cs->chunk_counter;
    o.flags = cs->flags | chunk_state_start_flag(cs) | CHUNK_END;
    return o;
}

static Blake3Output parent_output(const uint8_t left_cv[32], const uint8_t right_cv[32],
                                  const uint32_t key[8], uint32_t flags) {
    Blake3Output o;
    memcpy(o.input_cv, key, 32);
    memcpy(o.block, left_cv, 32);
    memcpy(o.block + 32, right_cv, 32);
    o.block_len = 64;
    o.counter = 0;
    o.flags = flags | PARENT;
    return o;
}

static void hasher_push_cv(OoovioBlake3Hasher* self, const uint8_t cv[32]) {
    memcpy(&self->cv_stack[self->cv_stack_len * 32], cv, 32);
    self->cv_stack_len++;
}

static void hasher_pop_cv(OoovioBlake3Hasher* self, uint8_t cv[32]) {
    self->cv_stack_len--;
    memcpy(cv, &self->cv_stack[self->cv_stack_len * 32], 32);
}

static void hasher_add_chunk_cv(OoovioBlake3Hasher* self, uint8_t new_cv[32], uint64_t total_chunks) {
    while ((total_chunks & 1ULL) == 0) {
        uint8_t left[32];
        hasher_pop_cv(self, left);
        Blake3Output po = parent_output(left, new_cv, self->key, self->chunk.flags);
        output_chaining_value(&po, new_cv);
        total_chunks >>= 1;
    }
    hasher_push_cv(self, new_cv);
}

void ooovio_blake3_init(OoovioBlake3Hasher* self) {
    memcpy(self->key, BLAKE3_IV, sizeof(BLAKE3_IV));
    chunk_state_init(&self->chunk, self->key, 0, 0);
    self->cv_stack_len = 0;
}

void ooovio_blake3_update(OoovioBlake3Hasher* self, const void* input_ptr, size_t input_len) {
    const uint8_t* input = (const uint8_t*)input_ptr;
    while (input_len > 0) {
        if (chunk_state_len(&self->chunk) == OOOVIO_BLAKE3_CHUNK_LEN) {
            Blake3Output out = chunk_state_output(&self->chunk);
            uint8_t chunk_cv[32];
            output_chaining_value(&out, chunk_cv);
            uint64_t total_chunks = self->chunk.chunk_counter + 1;
            hasher_add_chunk_cv(self, chunk_cv, total_chunks);
            chunk_state_init(&self->chunk, self->key, total_chunks, self->chunk.flags);
        }
        size_t want = OOOVIO_BLAKE3_CHUNK_LEN - chunk_state_len(&self->chunk);
        size_t take = input_len < want ? input_len : want;
        chunk_state_update(&self->chunk, input, take);
        input += take;
        input_len -= take;
    }
}

void ooovio_blake3_finalize(const OoovioBlake3Hasher* self, uint8_t* out, size_t out_len) {
    Blake3Output current = chunk_state_output(&self->chunk);
    size_t parent_nodes_remaining = self->cv_stack_len;
    while (parent_nodes_remaining > 0) {
        parent_nodes_remaining--;
        uint8_t current_cv[32];
        output_chaining_value(&current, current_cv);
        const uint8_t* left = &self->cv_stack[parent_nodes_remaining * 32];
        current = parent_output(left, current_cv, self->key, self->chunk.flags);
    }
    output_root_bytes(&current, out, out_len);
}

void ooovio_blake3_hash(const void* input, size_t input_len, uint8_t out[32]) {
    OoovioBlake3Hasher h;
    ooovio_blake3_init(&h);
    if (input && input_len > 0) ooovio_blake3_update(&h, input, input_len);
    ooovio_blake3_finalize(&h, out, 32);
}
