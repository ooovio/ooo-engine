#ifndef OOOVIO_UUID7_H
#define OOOVIO_UUID7_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct OoovioUuid7 {
    uint8_t bytes[16];
} OoovioUuid7;

OoovioUuid7 ooovio_uuid7_nil(void);
OoovioUuid7 ooovio_uuid7_new(void);
bool ooovio_uuid7_is_nil(OoovioUuid7 id);
bool ooovio_uuid7_is_rfc9562_v7(OoovioUuid7 id);
int ooovio_uuid7_compare(OoovioUuid7 a, OoovioUuid7 b);
bool ooovio_uuid7_equal(OoovioUuid7 a, OoovioUuid7 b);
uint64_t ooovio_uuid7_hash(OoovioUuid7 id);
uint64_t ooovio_uuid7_timestamp_ms(OoovioUuid7 id);
void ooovio_uuid7_to_string(OoovioUuid7 id, char out[37]);
/*
 * Parses a full-string UUID in either:
 *   - canonical RFC 9562 36-char 8-4-4-4-12 form (xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx), or
 *   - compact 32-char hex form (xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx).
 * Accepts ASCII hex digits only; rejects misplaced hyphens, whitespace, trailing text,
 * and invalid lengths. Leaves *out unmodified on failure. Allows nil UUID bytes.
 */
bool ooovio_uuid7_from_string(const char* str, OoovioUuid7* out);

#ifdef __cplusplus
}

#include <functional>
#include <string>

namespace ooovio {

struct Uuid7 {
    OoovioUuid7 raw{};

    Uuid7() = default;
    explicit Uuid7(OoovioUuid7 r) : raw(r) {}

    static Uuid7 Nil() { return Uuid7{ooovio_uuid7_nil()}; }
    static Uuid7 New() { return Uuid7{ooovio_uuid7_new()}; }

    bool IsNil() const { return ooovio_uuid7_is_nil(raw); }
    bool IsValid() const { return !IsNil(); }
    bool IsRfc9562V7() const { return ooovio_uuid7_is_rfc9562_v7(raw); }
    uint64_t TimestampMs() const { return ooovio_uuid7_timestamp_ms(raw); }
    uint64_t Hash() const { return ooovio_uuid7_hash(raw); }

    std::string ToString() const {
        char buf[37];
        ooovio_uuid7_to_string(raw, buf);
        return std::string(buf, 36);
    }

    static bool FromString(const std::string& s, Uuid7& out) {
        return ooovio_uuid7_from_string(s.c_str(), &out.raw);
    }

    bool operator==(const Uuid7& o) const { return ooovio_uuid7_equal(raw, o.raw); }
    bool operator!=(const Uuid7& o) const { return !(*this == o); }
    bool operator<(const Uuid7& o) const { return ooovio_uuid7_compare(raw, o.raw) < 0; }
    bool operator<=(const Uuid7& o) const { return ooovio_uuid7_compare(raw, o.raw) <= 0; }
    bool operator>(const Uuid7& o) const { return ooovio_uuid7_compare(raw, o.raw) > 0; }
    bool operator>=(const Uuid7& o) const { return ooovio_uuid7_compare(raw, o.raw) >= 0; }
};

} // namespace ooovio

namespace std {
template <>
struct hash<ooovio::Uuid7> {
    size_t operator()(const ooovio::Uuid7& id) const noexcept {
        return static_cast<size_t>(id.Hash());
    }
};
} // namespace std
#endif

#endif // OOOVIO_UUID7_H
