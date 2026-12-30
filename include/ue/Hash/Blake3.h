#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OOOVIO_BLAKE3_OUT_LEN 32
#define OOOVIO_BLAKE3_BLOCK_LEN 64
#define OOOVIO_BLAKE3_CHUNK_LEN 1024
#define OOOVIO_BLAKE3_MAX_DEPTH 54

typedef struct OoovioBlake3ChunkState {
    uint32_t cv[8];
    uint64_t chunk_counter;
    uint8_t buf[OOOVIO_BLAKE3_BLOCK_LEN];
    uint8_t buf_len;
    uint8_t blocks_compressed;
    uint32_t flags;
} OoovioBlake3ChunkState;

typedef struct OoovioBlake3Hasher {
    uint32_t key[8];
    OoovioBlake3ChunkState chunk;
    uint8_t cv_stack_len;
    uint8_t cv_stack[(OOOVIO_BLAKE3_MAX_DEPTH + 1) * 32];
} OoovioBlake3Hasher;

void ooovio_blake3_init(OoovioBlake3Hasher* self);
void ooovio_blake3_update(OoovioBlake3Hasher* self, const void* input, size_t input_len);
void ooovio_blake3_finalize(const OoovioBlake3Hasher* self, uint8_t* out, size_t out_len);
void ooovio_blake3_hash(const void* input, size_t input_len, uint8_t out[32]);

#ifdef __cplusplus
}

#include <string>

struct FBlake3Hash {
    uint8_t Bytes[32]{};

    FBlake3Hash() = default;
    explicit FBlake3Hash(const uint8_t InBytes[32]) { memcpy(Bytes, InBytes, 32); }

    const uint8_t* GetBytes() const { return Bytes; }
    uint8_t* GetBytes() { return Bytes; }

    bool IsZero() const {
        uint8_t acc = 0;
        for (int i = 0; i < 32; ++i) acc |= Bytes[i];
        return acc == 0;
    }

    bool operator==(const FBlake3Hash& Other) const {
        return memcmp(Bytes, Other.Bytes, 32) == 0;
    }
    bool operator!=(const FBlake3Hash& Other) const {
        return !(*this == Other);
    }

    std::string ToHexStd() const {
        static const char kHex[] = "0123456789abcdef";
        std::string s(64, '0');
        for (int i = 0; i < 32; ++i) {
            s[i * 2] = kHex[(Bytes[i] >> 4) & 0xF];
            s[i * 2 + 1] = kHex[Bytes[i] & 0xF];
        }
        return s;
    }
};

class FBlake3 {
public:
    FBlake3() { Reset(); }

    void Reset() { ooovio_blake3_init(&Hasher); }

    void Update(const void* Data, uint64_t Size) {
        if (Data && Size > 0) ooovio_blake3_update(&Hasher, Data, static_cast<size_t>(Size));
    }

    FBlake3Hash Finalize() const {
        FBlake3Hash Out;
        ooovio_blake3_finalize(&Hasher, Out.Bytes, 32);
        return Out;
    }

    static FBlake3Hash HashBuffer(const void* Data, uint64_t Size) {
        FBlake3Hash Out;
        ooovio_blake3_hash(Data, static_cast<size_t>(Size), Out.Bytes);
        return Out;
    }

private:
    OoovioBlake3Hasher Hasher{};
};
#endif
