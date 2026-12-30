#include "ooovio/uuid7.h"

#include <string.h>
#include <time.h>
#include <stdlib.h>

#if defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__)
#include <pthread.h>
static void fill_random_bytes(uint8_t* dst, size_t n) {
    arc4random_buf(dst, n);
}
#elif defined(__linux__)
#include <pthread.h>
#include <sys/random.h>
static void fill_random_bytes(uint8_t* dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        ssize_t r = getrandom(dst + got, n - got, 0);
        if (r > 0) got += (size_t)r;
    }
}
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>
static void fill_random_bytes(uint8_t* dst, size_t n) {
    if (BCryptGenRandom(NULL, dst, (ULONG)n, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
        for (size_t i = 0; i < n; ++i) dst[i] = (uint8_t)(rand() & 0xFF);
    }
}
#else
#include <pthread.h>
static void fill_random_bytes(uint8_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = (uint8_t)(rand() & 0xFF);
}
#endif

#if defined(_WIN32)
static SRWLOCK g_uuid7_lock = SRWLOCK_INIT;
static void uuid7_lock(void) { AcquireSRWLockExclusive(&g_uuid7_lock); }
static void uuid7_unlock(void) { ReleaseSRWLockExclusive(&g_uuid7_lock); }
#else
static pthread_mutex_t g_uuid7_mutex = PTHREAD_MUTEX_INITIALIZER;
static void uuid7_lock(void) { pthread_mutex_lock(&g_uuid7_mutex); }
static void uuid7_unlock(void) { pthread_mutex_unlock(&g_uuid7_mutex); }
#endif

static uint64_t g_last_ms = 0;
static uint16_t g_seq = 0; // 12-bit monotonic counter in rand_a

static uint64_t current_unix_ms(void) {
#if defined(_WIN32)
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    uint64_t ticks = ((uint64_t)ft.dwHighDateTime << 32) | (uint64_t)ft.dwLowDateTime;
    const uint64_t kEpochDiff100ns = 116444736000000000ULL;
    return (ticks > kEpochDiff100ns) ? ((ticks - kEpochDiff100ns) / 10000ULL) : 0ULL;
#else
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
#endif
}

OoovioUuid7 ooovio_uuid7_nil(void) {
    OoovioUuid7 u;
    memset(&u, 0, sizeof(u));
    return u;
}

OoovioUuid7 ooovio_uuid7_new(void) {
    OoovioUuid7 u;
    uint8_t rnd[10];
    fill_random_bytes(rnd, sizeof(rnd));

    uuid7_lock();
    uint64_t ms = current_unix_ms();
    if (ms > g_last_ms) {
        g_last_ms = ms;
        // Seed top 11 bits randomly so collisions across processes are rare, keep headroom for monotonicity
        g_seq = (uint16_t)(((uint16_t)rnd[0] << 4 | (rnd[1] >> 4)) & 0x07FFu);
    } else {
        // Clock same or stepped backward: advance monotonic sequence
        g_seq = (uint16_t)((g_seq + 1u) & 0x0FFFu);
        if (g_seq == 0) {
            g_last_ms += 1;
        }
        ms = g_last_ms;
    }
    uint16_t seq = g_seq;
    uuid7_unlock();

    // 48-bit big-endian Unix timestamp in milliseconds
    u.bytes[0] = (uint8_t)((ms >> 40) & 0xFFu);
    u.bytes[1] = (uint8_t)((ms >> 32) & 0xFFu);
    u.bytes[2] = (uint8_t)((ms >> 24) & 0xFFu);
    u.bytes[3] = (uint8_t)((ms >> 16) & 0xFFu);
    u.bytes[4] = (uint8_t)((ms >> 8) & 0xFFu);
    u.bytes[5] = (uint8_t)(ms & 0xFFu);

    // Version 7 (0111) + 12-bit monotonic rand_a
    u.bytes[6] = (uint8_t)(0x70u | ((seq >> 8) & 0x0Fu));
    u.bytes[7] = (uint8_t)(seq & 0xFFu);

    // Variant RFC 9562 (10xxxxxx) + 62-bit random rand_b
    u.bytes[8] = (uint8_t)(0x80u | (rnd[2] & 0x3Fu));
    memcpy(&u.bytes[9], &rnd[3], 7);
    return u;
}

bool ooovio_uuid7_is_nil(OoovioUuid7 id) {
    uint8_t acc = 0;
    for (int i = 0; i < 16; ++i) acc |= id.bytes[i];
    return acc == 0;
}

bool ooovio_uuid7_is_rfc9562_v7(OoovioUuid7 id) {
    return ((id.bytes[6] >> 4) == 7u) && ((id.bytes[8] >> 6) == 2u);
}

int ooovio_uuid7_compare(OoovioUuid7 a, OoovioUuid7 b) {
    return memcmp(a.bytes, b.bytes, 16);
}

bool ooovio_uuid7_equal(OoovioUuid7 a, OoovioUuid7 b) {
    return memcmp(a.bytes, b.bytes, 16) == 0;
}

uint64_t ooovio_uuid7_hash(OoovioUuid7 id) {
    uint64_t lo = 0, hi = 0;
    memcpy(&lo, id.bytes, 8);
    memcpy(&hi, id.bytes + 8, 8);
    // SplitMix64 mixing
    uint64_t x = lo ^ (hi * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

uint64_t ooovio_uuid7_timestamp_ms(OoovioUuid7 id) {
    return ((uint64_t)id.bytes[0] << 40) |
           ((uint64_t)id.bytes[1] << 32) |
           ((uint64_t)id.bytes[2] << 24) |
           ((uint64_t)id.bytes[3] << 16) |
           ((uint64_t)id.bytes[4] << 8)  |
           ((uint64_t)id.bytes[5]);
}

static const char HEX_DIGITS[16] = {
    '0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f'
};

void ooovio_uuid7_to_string(OoovioUuid7 id, char out[37]) {
    int p = 0;
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) out[p++] = '-';
        out[p++] = HEX_DIGITS[(id.bytes[i] >> 4) & 0x0Fu];
        out[p++] = HEX_DIGITS[id.bytes[i] & 0x0Fu];
    }
    out[36] = '\0';
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool ooovio_uuid7_from_string(const char* str, OoovioUuid7* out) {
    if (!str || !out) return false;
    const size_t len = strlen(str);
    OoovioUuid7 tmp;
    if (len == 36u) {
        if (str[8] != '-' || str[13] != '-' || str[18] != '-' || str[23] != '-') {
            return false;
        }
        size_t pos = 0;
        for (int bi = 0; bi < 16; ++bi) {
            if (pos == 8u || pos == 13u || pos == 18u || pos == 23u) {
                ++pos;
            }
            const int hi = hex_val(str[pos]);
            const int lo = hex_val(str[pos + 1u]);
            if (hi < 0 || lo < 0) return false;
            tmp.bytes[bi] = (uint8_t)((hi << 4) | lo);
            pos += 2u;
        }
        if (pos != 36u) return false;
    } else if (len == 32u) {
        for (int bi = 0; bi < 16; ++bi) {
            const size_t pos = (size_t)bi * 2u;
            const int hi = hex_val(str[pos]);
            const int lo = hex_val(str[pos + 1u]);
            if (hi < 0 || lo < 0) return false;
            tmp.bytes[bi] = (uint8_t)((hi << 4) | lo);
        }
    } else {
        return false;
    }
    *out = tmp;
    return true;
}
