#pragma once

#include <stdint.h>
#include <stddef.h>

struct FCrc {
    static const uint32_t* GetTable() {
        static uint32_t Table[256];
        static bool Init = []() {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) {
                    c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
                }
                Table[i] = c;
            }
            return true;
        }();
        (void)Init;
        return Table;
    }

    static uint32_t MemCrc32(const void* Data, int32_t Length, uint32_t CRC = 0) {
        if (!Data || Length <= 0) return CRC;
        const uint32_t* T = GetTable();
        const uint8_t* Bytes = static_cast<const uint8_t*>(Data);
        uint32_t c = ~CRC;
        for (int32_t i = 0; i < Length; ++i) {
            c = T[(c ^ Bytes[i]) & 0xFFu] ^ (c >> 8);
        }
        return ~c;
    }

    static uint32_t StrCrc32(const char* Data, uint32_t CRC = 0) {
        if (!Data) return CRC;
        const uint32_t* T = GetTable();
        uint32_t c = ~CRC;
        while (*Data) {
            // UE StrCrc32 feeds 32-bit wchar/char values in 4 little-endian bytes for cross-platform consistency
            uint32_t ch = static_cast<uint8_t>(*Data++);
            c = T[(c ^ (ch & 0xFFu)) & 0xFFu] ^ (c >> 8);
            c = T[(c ^ ((ch >> 8) & 0xFFu)) & 0xFFu] ^ (c >> 8);
            c = T[(c ^ ((ch >> 16) & 0xFFu)) & 0xFFu] ^ (c >> 8);
            c = T[(c ^ ((ch >> 24) & 0xFFu)) & 0xFFu] ^ (c >> 8);
        }
        return ~c;
    }
};
