#include "ooo/vio_net_replay.h"
#include "ooo/rhi_cuda.h"
#include "../third_party/monocypher/monocypher.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace {

inline void WriteLE16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void WriteLE32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void WriteLE64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

inline void WriteBE24(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

inline uint16_t ReadLE16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t ReadLE32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t ReadLE64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

// ============================================================================
// Internal VioLZ (decoder type 0x06) bitstream encoder helpers
// ============================================================================
constexpr size_t kVioLzLargeBlock = 0x40000; // 256 KiB
constexpr size_t kVioLzHalfBlock = 0x20000;  // 128 KiB
constexpr size_t kHashBits = 15;
constexpr size_t kHashSize = 1u << kHashBits;

inline uint32_t Hash4(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return (v * 2654435761u) >> (32u - kHashBits);
}

struct MsbBitWriter {
    std::vector<uint8_t> bytes;
    uint8_t cur = 0;
    int bits_in_cur = 0;

    void WriteBits(uint32_t value, int count) {
        for (int i = count - 1; i >= 0; --i) {
            cur = static_cast<uint8_t>((cur << 1) | ((value >> i) & 1u));
            ++bits_in_cur;
            if (bits_in_cur == 8) {
                bytes.push_back(cur);
                cur = 0;
                bits_in_cur = 0;
            }
        }
    }

    void WriteLength(uint32_t val) {
        // Matches BitReader::ReadLength / ReadLengthB in src/assets/vio_lz.cpp
        const uint32_t x = val + 64u;
        const int topBit = 31 - std::countl_zero(x);
        const int n = topBit - 6;
        if (n > 0) WriteBits(0u, n);
        WriteBits(x, n + 7);
    }

    void Flush() {
        if (bits_in_cur > 0) {
            cur = static_cast<uint8_t>(cur << (8 - bits_in_cur));
            bytes.push_back(cur);
            cur = 0;
            bits_in_cur = 0;
        }
    }
};

// Emits a DecodeBytes type-0 raw stream with 3-byte BE24 header (top bit always 0)
void EmitRawSubstream(std::vector<uint8_t>& out, const uint8_t* data, size_t len) {
    WriteBE24(out, static_cast<uint32_t>(len));
    if (len > 0) {
        out.insert(out.end(), data, data + len);
    }
}

bool EncodeVioLzSubchunkMode1(const uint8_t* block_base,
                              size_t subchunk_offset,
                              size_t subchunk_len,
                              std::vector<uint8_t>& out_subchunk) {
    out_subchunk.clear();
    if (subchunk_len < 32) return false;

    const size_t start_pos = (subchunk_offset == 0) ? 8 : subchunk_offset;
    const size_t end_pos = subchunk_offset + subchunk_len;
    if (start_pos >= end_pos) return false;

    std::vector<int32_t> hash_head(kHashSize, -1);

    std::vector<uint8_t> lit_stream;
    std::vector<uint8_t> cmd_stream;
    std::vector<uint8_t> packed_offs;
    std::vector<uint32_t> offs_extra_val;
    std::vector<int> offs_extra_bits;
    std::vector<uint8_t> packed_len;
    std::vector<uint32_t> u32_lens;

    lit_stream.reserve(subchunk_len / 2);
    cmd_stream.reserve(subchunk_len / 4);

    // Seed hash table with initial 8 bytes when starting at block offset 0
    if (subchunk_offset == 0) {
        for (size_t i = 0; i + 4 <= 8; ++i) {
            hash_head[Hash4(block_base + i)] = static_cast<int32_t>(i);
        }
    } else {
        const size_t seed_start = (subchunk_offset > 4096) ? (subchunk_offset - 4096) : 0;
        for (size_t i = seed_start; i + 4 <= subchunk_offset; ++i) {
            hash_head[Hash4(block_base + i)] = static_cast<int32_t>(i);
        }
    }

    int32_t recent[3] = {-8, -8, -8};
    size_t lit_start = start_pos;
    size_t pos = start_pos;

    auto emitLen = [&](uint32_t v) -> bool {
        if (v < 255u) {
            packed_len.push_back(static_cast<uint8_t>(v));
            return true;
        }
        if (u32_lens.size() >= 512u) return false;
        packed_len.push_back(255u);
        u32_lens.push_back(v - 255u);
        return true;
    };

    while (pos + 4 <= end_pos) {
        size_t best_len = 0;
        int32_t best_off = 0; // negative offset
        int best_recent_idx = 3;

        // First check the 3 recent MRU offsets (zero extra offset bits!)
        for (int r = 0; r < 3; ++r) {
            const int32_t cand_pos = static_cast<int32_t>(pos) + recent[r];
            if (cand_pos >= 0 && static_cast<size_t>(cand_pos) < pos) {
                const uint8_t* ref = block_base + cand_pos;
                if (ref[0] == block_base[pos] && ref[1] == block_base[pos + 1] && ref[2] == block_base[pos + 2]) {
                    size_t mlen = 3;
                    const size_t max_len = end_pos - pos;
                    while (mlen < max_len && ref[mlen] == block_base[pos + mlen]) {
                        ++mlen;
                    }
                    if (mlen > best_len) {
                        best_len = mlen;
                        best_off = recent[r];
                        best_recent_idx = r;
                    }
                }
            }
        }

        // Check hash table match
        const uint32_t h = Hash4(block_base + pos);
        const int32_t prev = hash_head[h];
        hash_head[h] = static_cast<int32_t>(pos);

        if (prev >= 0 && static_cast<size_t>(prev) < pos) {
            const size_t dist = pos - static_cast<size_t>(prev);
            if (dist >= 1 && dist <= kVioLzLargeBlock) {
                const uint8_t* ref = block_base + prev;
                if (ref[0] == block_base[pos] && ref[1] == block_base[pos + 1] &&
                    ref[2] == block_base[pos + 2] && ref[3] == block_base[pos + 3]) {
                    size_t mlen = 4;
                    const size_t max_len = end_pos - pos;
                    while (mlen < max_len && ref[mlen] == block_base[pos + mlen]) {
                        ++mlen;
                    }
                    if (mlen > best_len + (best_recent_idx < 3 ? 1 : 0)) {
                        best_len = mlen;
                        best_off = -static_cast<int32_t>(dist);
                        best_recent_idx = 3;
                    }
                }
            }
        }

        if (best_len >= 4 || (best_recent_idx < 3 && best_len >= 3)) {
            const size_t litlen = pos - lit_start;

            // Check decoder packed_len capacity constraint (dst_size >> 2)
            const size_t extra_len_entries = (litlen >= 3 ? 1u : 0u) + (best_len >= 17 ? 1u : 0u);
            if (packed_len.size() + extra_len_entries > (subchunk_len >> 2)) {
                break;
            }
            if ((litlen >= 258 && u32_lens.size() >= 511) || (best_len >= 272 && u32_lens.size() >= 511)) {
                break;
            }

            if (litlen > 0) {
                lit_stream.insert(lit_stream.end(), block_base + lit_start, block_base + pos);
            }

            uint8_t lit_field = (litlen < 3) ? static_cast<uint8_t>(litlen) : 3u;
            if (litlen >= 3) {
                if (!emitLen(static_cast<uint32_t>(litlen - 3))) return false;
            }

            uint8_t match_field = (best_len < 17) ? static_cast<uint8_t>(best_len - 2) : 15u;
            if (best_len >= 17) {
                if (!emitLen(static_cast<uint32_t>(best_len - 17))) return false;
            }

            const uint8_t cmd = static_cast<uint8_t>((best_recent_idx << 6) | (match_field << 2) | lit_field);
            cmd_stream.push_back(cmd);

            if (best_recent_idx == 3) {
                const uint32_t dist = static_cast<uint32_t>(-best_off);
                const uint32_t offs = dist + 8u;
                const int nbits = (31 - std::countl_zero(offs)) - 3;
                const uint32_t top3 = (offs >> nbits) - 8u;
                const uint32_t extra = (nbits > 0) ? (offs & ((1u << nbits) - 1u)) : 0u;
                packed_offs.push_back(static_cast<uint8_t>((nbits << 3) | top3));
                offs_extra_val.push_back(extra);
                offs_extra_bits.push_back(nbits);

                recent[2] = recent[1];
                recent[1] = recent[0];
                recent[0] = best_off;
            } else if (best_recent_idx == 1) {
                std::swap(recent[0], recent[1]);
            } else if (best_recent_idx == 2) {
                const int32_t tmp = recent[2];
                recent[2] = recent[1];
                recent[1] = recent[0];
                recent[0] = tmp;
            }

            // Update hash entries for intermediate positions in short matches
            const size_t next_pos = pos + best_len;
            const size_t hash_limit = std::min(next_pos, end_pos - 4);
            for (size_t hp = pos + 1; hp < hash_limit && hp < pos + 8; ++hp) {
                hash_head[Hash4(block_base + hp)] = static_cast<int32_t>(hp);
            }
            pos = next_pos;
            lit_start = pos;
        } else {
            ++pos;
        }
    }

    if (cmd_stream.empty()) return false;

    // Emit trailing literals
    if (lit_start < end_pos) {
        lit_stream.insert(lit_stream.end(), block_base + lit_start, block_base + end_pos);
    }

    // Build forward (bits_a) and backward (bits_b) bitstreams for UnpackOffsets
    MsbBitWriter bits_a;
    MsbBitWriter bits_b;

    // bits_b starts with u32_len_count encoded as n zero bits + (n+1)-bit value (count + 1)
    {
        const uint32_t y = static_cast<uint32_t>(u32_lens.size()) + 1u;
        const int n = 31 - std::countl_zero(y);
        if (n > 0) bits_b.WriteBits(0u, n);
        bits_b.WriteBits(y, n + 1);
    }

    for (size_t i = 0; i < packed_offs.size(); i += 2) {
        if (offs_extra_bits[i] > 0) {
            bits_a.WriteBits(offs_extra_val[i], offs_extra_bits[i]);
        }
        if (i + 1 < packed_offs.size() && offs_extra_bits[i + 1] > 0) {
            bits_b.WriteBits(offs_extra_val[i + 1], offs_extra_bits[i + 1]);
        }
    }

    for (size_t i = 0; i < u32_lens.size(); ++i) {
        if ((i & 1u) == 0) {
            bits_a.WriteLength(u32_lens[i]);
        } else {
            bits_b.WriteLength(u32_lens[i]);
        }
    }

    bits_a.Flush();
    bits_b.Flush();

    // Assemble subchunk body
    if (subchunk_offset == 0) {
        out_subchunk.insert(out_subchunk.end(), block_base, block_base + 8);
    }
    EmitRawSubstream(out_subchunk, lit_stream.data(), lit_stream.size());
    EmitRawSubstream(out_subchunk, cmd_stream.data(), cmd_stream.size());
    out_subchunk.push_back(0x80u); // offs_scaling = 128 - 127 = 1 (no extra byte array)
    EmitRawSubstream(out_subchunk, packed_offs.data(), packed_offs.size());
    EmitRawSubstream(out_subchunk, packed_len.data(), packed_len.size());

    // Append forward bytes followed by reversed backward bytes
    out_subchunk.insert(out_subchunk.end(), bits_a.bytes.begin(), bits_a.bytes.end());
    for (auto it = bits_b.bytes.rbegin(); it != bits_b.bytes.rend(); ++it) {
        out_subchunk.push_back(*it);
    }

    return out_subchunk.size() >= 13 && out_subchunk.size() < subchunk_len;
}

} // namespace

namespace ooo {

bool VioLZCompress(const uint8_t* Src, size_t SrcLen, std::vector<uint8_t>& OutCompressed) {
    OutCompressed.clear();
    if (SrcLen == 0) return true;
    if (!Src) return false;

    size_t offset = 0;
    std::vector<uint8_t> quantum_buf;
    std::vector<uint8_t> sub_buf;

    while (offset < SrcLen) {
        const size_t chunk_out = std::min<size_t>(SrcLen - offset, kVioLzLargeBlock);
        const uint8_t* block = Src + offset;

        // Check if entire block is a single repeated byte (6-byte VioLZ fill quantum)
        bool all_same = true;
        const uint8_t first_byte = block[0];
        for (size_t i = 1; i < chunk_out; ++i) {
            if (block[i] != first_byte) {
                all_same = false;
                break;
            }
        }

        if (all_same && chunk_out > 6) {
            OutCompressed.push_back(0x8Cu); // restart_decoder=1, uncompressed=0, tag=0xC
            OutCompressed.push_back(0x06u); // decoder_type=0x06 (VioLZ)
            WriteBE24(OutCompressed, (1u << 18) | 0x3FFFFu);
            OutCompressed.push_back(first_byte);
            offset += chunk_out;
            continue;
        }

        // Attempt LZ77 Mode-1 encoding across the 1 or 2 half-blocks (128 KiB each)
        quantum_buf.clear();
        bool any_compressed = false;
        size_t sub_off = 0;
        while (sub_off < chunk_out) {
            const size_t sub_len = std::min<size_t>(chunk_out - sub_off, kVioLzHalfBlock);
            if (EncodeVioLzSubchunkMode1(block, sub_off, sub_len, sub_buf)) {
                const uint32_t hdr = 0x800000u | (1u << 19) | static_cast<uint32_t>(sub_buf.size());
                WriteBE24(quantum_buf, hdr);
                quantum_buf.insert(quantum_buf.end(), sub_buf.begin(), sub_buf.end());
                any_compressed = true;
            } else {
                // Raw stored subchunk (mode = 0, src_used == sub_len)
                const uint32_t hdr = 0x800000u | static_cast<uint32_t>(sub_len);
                WriteBE24(quantum_buf, hdr);
                quantum_buf.insert(quantum_buf.end(), block + sub_off, block + sub_off + sub_len);
            }
            sub_off += sub_len;
        }

        if (any_compressed && !quantum_buf.empty() &&
            quantum_buf.size() < chunk_out && quantum_buf.size() <= 0x3FFFEu) {
            OutCompressed.push_back(0x8Cu); // restart_decoder=1, uncompressed=0, tag=0xC
            OutCompressed.push_back(0x06u); // decoder_type=0x06
            WriteBE24(OutCompressed, static_cast<uint32_t>(quantum_buf.size() - 1u));
            OutCompressed.insert(OutCompressed.end(), quantum_buf.begin(), quantum_buf.end());
        } else {
            // Uncompressed VioLZ block fallback for incompressible / tiny blocks
            OutCompressed.push_back(0xCCu); // restart_decoder=1, uncompressed=1, tag=0xC
            OutCompressed.push_back(0x06u); // decoder_type=0x06
            OutCompressed.insert(OutCompressed.end(), block, block + chunk_out);
        }

        offset += chunk_out;
    }

    return true;
}

bool VioLZDecompress(const uint8_t* Src, size_t SrcLen, size_t ExpectedRawLen, std::vector<uint8_t>& OutRaw) {
    OutRaw.clear();
    if (ExpectedRawLen == 0) return SrcLen == 0;
    if (!Src || SrcLen == 0) return false;

    OutRaw.resize(ExpectedRawLen);
    const int64_t decoded = VioLzDecompress(Src, SrcLen, OutRaw.data(), ExpectedRawLen);
    if (decoded != static_cast<int64_t>(ExpectedRawLen)) {
        OutRaw.clear();
        return false;
    }
    return true;
}

} // namespace ooo

// ============================================================================
// 1. FVioPacketFragmenter
// ============================================================================
bool FVioPacketFragmenter::Fragment(const ooo::Uuid7& MessageId,
                                    const std::vector<uint8_t>& Payload,
                                    size_t MtuBytes,
                                    std::vector<std::vector<uint8_t>>& OutFragments) const {
    OutFragments.clear();
    if (!MessageId.IsValid() || MtuBytes <= kFragmentHeaderBytes) return false;

    const size_t maxChunk = MtuBytes - kFragmentHeaderBytes;
    const size_t fragCount = Payload.empty() ? 1u : ((Payload.size() + maxChunk - 1u) / maxChunk);
    if (fragCount > 65535u || Payload.size() > 0xFFFFFFFFull) return false;

    OutFragments.reserve(fragCount);
    for (size_t i = 0; i < fragCount; ++i) {
        const size_t chunkStart = i * maxChunk;
        const size_t chunkLen = Payload.empty() ? 0u : std::min<size_t>(maxChunk, Payload.size() - chunkStart);

        std::vector<uint8_t> frag;
        frag.reserve(kFragmentHeaderBytes + chunkLen);
        WriteLE32(frag, kFragmentMagic);
        frag.insert(frag.end(), MessageId.raw.bytes, MessageId.raw.bytes + 16);
        WriteLE16(frag, static_cast<uint16_t>(i));
        WriteLE16(frag, static_cast<uint16_t>(fragCount));
        WriteLE32(frag, static_cast<uint32_t>(Payload.size()));
        if (chunkLen > 0) {
            frag.insert(frag.end(), Payload.begin() + static_cast<ptrdiff_t>(chunkStart),
                        Payload.begin() + static_cast<ptrdiff_t>(chunkStart + chunkLen));
        }
        OutFragments.push_back(std::move(frag));
    }
    return true;
}

bool FVioPacketFragmenter::ReceiveFragment(const std::vector<uint8_t>& Fragment,
                                           double NowSeconds,
                                           ooo::Uuid7& OutMessageId,
                                           std::vector<uint8_t>& OutCompletePayload) {
    if (Fragment.size() < kFragmentHeaderBytes) return false;

    const uint8_t* p = Fragment.data();
    const uint32_t magic = ReadLE32(p);
    if (magic != kFragmentMagic) return false;

    ooo::Uuid7 msgId;
    std::memcpy(msgId.raw.bytes, p + 4, 16);
    if (!msgId.IsValid()) return false;

    const uint16_t fragIdx = ReadLE16(p + 20);
    const uint16_t fragCount = ReadLE16(p + 22);
    const uint32_t totalLen = ReadLE32(p + 24);
    const size_t chunkLen = Fragment.size() - kFragmentHeaderBytes;

    if (fragCount == 0 || fragIdx >= fragCount) return false;

    // Suppress duplicate fragments belonging to an already-completed message
    if (CompletedMessages_.find(msgId) != CompletedMessages_.end()) {
        return false;
    }

    // Fast path for single-fragment messages
    if (fragCount == 1) {
        if (chunkLen != totalLen) return false;
        OutMessageId = msgId;
        OutCompletePayload.assign(p + kFragmentHeaderBytes, p + Fragment.size());
        CompletedMessages_[msgId] = NowSeconds;
        return true;
    }

    auto& entry = Pending_[msgId];
    if (entry.FragmentCount == 0) {
        entry.MessageId = msgId;
        entry.FragmentCount = fragCount;
        entry.TotalPayloadBytes = totalLen;
        entry.ReceivedCount = 0;
        entry.ReceivedMask.assign(fragCount, false);
        entry.Chunks.resize(fragCount);
    } else if (entry.FragmentCount != fragCount || entry.TotalPayloadBytes != totalLen) {
        return false;
    }

    entry.LastUpdateTime = NowSeconds;

    // Duplicate fragment suppression for in-progress messages
    if (entry.ReceivedMask[fragIdx]) {
        return false;
    }

    entry.ReceivedMask[fragIdx] = true;
    entry.Chunks[fragIdx].assign(p + kFragmentHeaderBytes, p + Fragment.size());
    entry.ReceivedCount++;

    if (entry.ReceivedCount < entry.FragmentCount) {
        return false;
    }

    // Reassemble complete payload in fragment order
    std::vector<uint8_t> combined;
    combined.reserve(entry.TotalPayloadBytes);
    for (uint16_t i = 0; i < entry.FragmentCount; ++i) {
        combined.insert(combined.end(), entry.Chunks[i].begin(), entry.Chunks[i].end());
    }

    Pending_.erase(msgId);
    if (combined.size() != totalLen) {
        return false;
    }

    CompletedMessages_[msgId] = NowSeconds;
    OutMessageId = msgId;
    OutCompletePayload = std::move(combined);
    return true;
}

size_t FVioPacketFragmenter::PruneStale(double NowSeconds, double TimeoutSeconds) {
    size_t pruned = 0;
    for (auto it = Pending_.begin(); it != Pending_.end(); ) {
        if ((NowSeconds - it->second.LastUpdateTime) > TimeoutSeconds) {
            it = Pending_.erase(it);
            ++pruned;
        } else {
            ++it;
        }
    }
    for (auto it = CompletedMessages_.begin(); it != CompletedMessages_.end(); ) {
        if ((NowSeconds - it->second) > TimeoutSeconds) {
            it = CompletedMessages_.erase(it);
        } else {
            ++it;
        }
    }
    return pruned;
}

void FVioPacketFragmenter::Clear() {
    Pending_.clear();
    CompletedMessages_.clear();
}

// ============================================================================
// 2. FVioCongestionController
// ============================================================================
FVioCongestionController::FVioCongestionController()
    : TargetSendRateBytesPerSec_(InitialSendRateBytesPerSec) {}

void FVioCongestionController::Reset() {
    SmoothedRttMs_ = 0.0;
    RttVarianceMs_ = 0.0;
    bHasRttSample_ = false;
    PacketLossRatio_ = 0.0;
    TargetSendRateBytesPerSec_ = InitialSendRateBytesPerSec;
    BytesInFlight_ = 0;
    InFlight_.clear();
    OutcomeWindow_.clear();
    LostInWindow_ = 0;
}

void FVioCongestionController::RecordOutcome(bool bLost) {
    const size_t maxWin = std::max<size_t>(1, LossWindowSize);
    OutcomeWindow_.push_back(bLost);
    if (bLost) ++LostInWindow_;

    while (OutcomeWindow_.size() > maxWin) {
        if (OutcomeWindow_.front()) {
            --LostInWindow_;
        }
        OutcomeWindow_.pop_front();
    }

    PacketLossRatio_ = OutcomeWindow_.empty()
                           ? 0.0
                           : (static_cast<double>(LostInWindow_) / static_cast<double>(OutcomeWindow_.size()));
}

void FVioCongestionController::OnPacketSent(uint32_t Seq, double NowSeconds, size_t Bytes) {
    auto existing = InFlight_.find(Seq);
    if (existing != InFlight_.end()) {
        if (BytesInFlight_ >= existing->second.Bytes) {
            BytesInFlight_ -= existing->second.Bytes;
        }
    }
    InFlight_[Seq] = InFlightPacket{NowSeconds, Bytes};
    BytesInFlight_ += Bytes;
}

void FVioCongestionController::OnPacketAcked(uint32_t Seq, double NowSeconds) {
    auto it = InFlight_.find(Seq);
    if (it != InFlight_.end()) {
        const double rttMs = std::max(0.0, (NowSeconds - it->second.SentTime) * 1000.0);
        if (!bHasRttSample_) {
            SmoothedRttMs_ = rttMs;
            RttVarianceMs_ = rttMs * 0.5;
            bHasRttSample_ = true;
        } else {
            RttVarianceMs_ = 0.75 * RttVarianceMs_ + 0.25 * std::fabs(SmoothedRttMs_ - rttMs);
            SmoothedRttMs_ = 0.875 * SmoothedRttMs_ + 0.125 * rttMs;
        }
        if (BytesInFlight_ >= it->second.Bytes) {
            BytesInFlight_ -= it->second.Bytes;
        } else {
            BytesInFlight_ = 0;
        }
        InFlight_.erase(it);
    }

    RecordOutcome(false);

    // AIMD additive increase on healthy acknowledgments
    if (PacketLossRatio_ < 0.05) {
        TargetSendRateBytesPerSec_ =
            std::min(MaxSendRateBytesPerSec, TargetSendRateBytesPerSec_ + AdditiveIncreaseBytesPerAck);
    }
}

void FVioCongestionController::OnPacketLost(uint32_t Seq, double NowSeconds) {
    (void)NowSeconds;
    auto it = InFlight_.find(Seq);
    if (it != InFlight_.end()) {
        if (BytesInFlight_ >= it->second.Bytes) {
            BytesInFlight_ -= it->second.Bytes;
        } else {
            BytesInFlight_ = 0;
        }
        InFlight_.erase(it);
    }

    RecordOutcome(true);

    // AIMD multiplicative decrease (0.5x on loss)
    TargetSendRateBytesPerSec_ =
        std::max(MinSendRateBytesPerSec, TargetSendRateBytesPerSec_ * MultiplicativeDecreaseFactor);
}

// ============================================================================
// 3. UVioNetSession
// ============================================================================
UVioNetSession::UVioNetSession()
    : SessionId(ooo::Uuid7::New()) {}

UVioNetSession::~UVioNetSession() {
    Disconnect();
}

void UVioNetSession::DeriveHandshakeKey(const uint8_t SharedKey[VioNetCrypto::kKeyBytes],
                                        const ooo::Uuid7& ClientId,
                                        const uint8_t ConnectSalt[16],
                                        bool bServerToClient,
                                        uint8_t OutKey[VioNetCrypto::kKeyBytes]) {
    uint8_t ctx[1u + 16u + 16u]{};
    ctx[0] = kSessionProtocolVersion;
    std::memcpy(ctx + 1, ClientId.raw.bytes, 16);
    std::memcpy(ctx + 17, ConnectSalt, 16);
    const char* domain = bServerToClient ? "ooo-vionet-hs-s2c-v3" : "ooo-vionet-hs-c2s-v3";
    (void)VioNetCrypto::DeriveSubkey(SharedKey, domain, ctx, sizeof(ctx), OutKey);
}

void UVioNetSession::DeriveDirectionalSessionKeys(const uint8_t SharedKey[VioNetCrypto::kKeyBytes],
                                                  const uint8_t SharedDh[32],
                                                  const ooo::Uuid7& ServerSessionId,
                                                  const ooo::Uuid7& ClientId,
                                                  const uint8_t ConnectSalt[16],
                                                  const uint8_t ClientEphPublic[32],
                                                  const uint8_t ServerEphPublic[32],
                                                  uint64_t ClientNonce,
                                                  uint64_t ServerNonce,
                                                  uint8_t OutClientToServerKey[VioNetCrypto::kKeyBytes],
                                                  uint8_t OutServerToClientKey[VioNetCrypto::kKeyBytes]) {
    // Combine PSK + X25519 ephemeral DH + full handshake transcript (including ConnectSalt)
    uint8_t transcript[1u + 32u + 16u + 16u + 16u + 32u + 32u + 8u + 8u]{};
    size_t off = 0;
    transcript[off++] = kSessionProtocolVersion;
    std::memcpy(transcript + off, SharedDh, 32); off += 32;
    std::memcpy(transcript + off, ServerSessionId.raw.bytes, 16); off += 16;
    std::memcpy(transcript + off, ClientId.raw.bytes, 16); off += 16;
    std::memcpy(transcript + off, ConnectSalt, 16); off += 16;
    std::memcpy(transcript + off, ClientEphPublic, 32); off += 32;
    std::memcpy(transcript + off, ServerEphPublic, 32); off += 32;
    for (int i = 0; i < 8; ++i) transcript[off++] = static_cast<uint8_t>((ClientNonce >> (i * 8)) & 0xFFu);
    for (int i = 0; i < 8; ++i) transcript[off++] = static_cast<uint8_t>((ServerNonce >> (i * 8)) & 0xFFu);

    uint8_t root_secret[VioNetCrypto::kKeyBytes]{};
    (void)VioNetCrypto::DeriveSubkey(SharedKey, "ooo-vionet-session-root-v3", transcript, off, root_secret);
    (void)VioNetCrypto::DeriveSubkey(root_secret, "ooo-vionet-traffic-c2s-v3", transcript, off, OutClientToServerKey);
    (void)VioNetCrypto::DeriveSubkey(root_secret, "ooo-vionet-traffic-s2c-v3", transcript, off, OutServerToClientKey);
    VioNetCrypto::WipeMemory(root_secret, sizeof(root_secret));
    VioNetCrypto::WipeMemory(transcript, sizeof(transcript));
}

void UVioNetSession::ComputeChallengeProof(uint64_t ServerNonce,
                                           const ooo::Uuid7& ServerSessionId,
                                           const ooo::Uuid7& ClientId,
                                           const uint8_t ConnectSalt[16],
                                           const uint8_t ClientEphPublic[32],
                                           const uint8_t ServerEphPublic[32],
                                           const uint8_t ClientToServerKey[VioNetCrypto::kKeyBytes],
                                           uint8_t OutProof[32]) {
    uint8_t ctx[1u + 8u + 16u + 16u + 16u + 32u + 32u]{};
    size_t off = 0;
    ctx[off++] = kSessionProtocolVersion;
    for (int i = 0; i < 8; ++i) ctx[off++] = static_cast<uint8_t>((ServerNonce >> (i * 8)) & 0xFFu);
    std::memcpy(ctx + off, ServerSessionId.raw.bytes, 16); off += 16;
    std::memcpy(ctx + off, ClientId.raw.bytes, 16); off += 16;
    std::memcpy(ctx + off, ConnectSalt, 16); off += 16;
    std::memcpy(ctx + off, ClientEphPublic, 32); off += 32;
    std::memcpy(ctx + off, ServerEphPublic, 32); off += 32;
    (void)VioNetCrypto::DeriveSubkey(ClientToServerKey, "ooo-vionet-challenge-proof-v3", ctx, off, OutProof);
    VioNetCrypto::WipeMemory(ctx, sizeof(ctx));
}

void UVioNetSession::ComputeServerAcceptProof(uint64_t ServerNonce,
                                              const ooo::Uuid7& ServerSessionId,
                                              const ooo::Uuid7& ClientId,
                                              const uint8_t ConnectSalt[16],
                                              const uint8_t ClientEphPublic[32],
                                              const uint8_t ServerEphPublic[32],
                                              const uint8_t ServerToClientKey[VioNetCrypto::kKeyBytes],
                                              uint8_t OutProof[32]) {
    uint8_t ctx[1u + 8u + 16u + 16u + 16u + 32u + 32u]{};
    size_t off = 0;
    ctx[off++] = kSessionProtocolVersion;
    for (int i = 0; i < 8; ++i) ctx[off++] = static_cast<uint8_t>((ServerNonce >> (i * 8)) & 0xFFu);
    std::memcpy(ctx + off, ServerSessionId.raw.bytes, 16); off += 16;
    std::memcpy(ctx + off, ClientId.raw.bytes, 16); off += 16;
    std::memcpy(ctx + off, ConnectSalt, 16); off += 16;
    std::memcpy(ctx + off, ClientEphPublic, 32); off += 32;
    std::memcpy(ctx + off, ServerEphPublic, 32); off += 32;
    (void)VioNetCrypto::DeriveSubkey(ServerToClientKey, "ooo-vionet-accept-proof-v3", ctx, off, OutProof);
    VioNetCrypto::WipeMemory(ctx, sizeof(ctx));
}

void UVioNetSession::Disconnect() {
    for (auto& kv : Clients_) {
        kv.second.HandshakeSendCrypto.Clear();
        kv.second.HandshakeRecvCrypto.Clear();
        kv.second.SendCrypto.Clear();
        kv.second.RecvCrypto.Clear();
        VioNetCrypto::WipeMemory(kv.second.ExpectedChallengeProof.data(), kv.second.ExpectedChallengeProof.size());
        VioNetCrypto::WipeMemory(kv.second.ServerAcceptProof.data(), kv.second.ServerAcceptProof.size());
        if (!kv.second.CachedChallengeBody.empty()) {
            VioNetCrypto::WipeMemory(kv.second.CachedChallengeBody.data(), kv.second.CachedChallengeBody.size());
            kv.second.CachedChallengeBody.clear();
        }
        kv.second.PendingRekeyWireFrame.clear();
        if (kv.second.bOwnsDriver && kv.second.Driver) {
            kv.second.Driver->DisconnectLoopback();
            kv.second.Driver->CloseUdp();
            delete kv.second.Driver;
        }
    }
    Clients_.clear();
    TimedOutClientIds_.clear();
    RecentConnectSaltSet_.clear();

    for (UVioNetDriver* d : ServerLoopbackDrivers_) {
        if (d) {
            d->DisconnectLoopback();
            delete d;
        }
    }
    ServerLoopbackDrivers_.clear();

    if (ServerUdpDriver_) {
        ServerUdpDriver_->CloseUdp();
        delete ServerUdpDriver_;
        ServerUdpDriver_ = nullptr;
    }

    if (ClientDriver_) {
        ClientDriver_->DisconnectLoopback();
        ClientDriver_->CloseUdp();
        delete ClientDriver_;
        ClientDriver_ = nullptr;
    }

    VioNetCrypto::WipeMemory(SharedKey_.data(), SharedKey_.size());
    bHasSharedKey_ = false;
    VioNetCrypto::WipeMemory(ClientEphSecret_.data(), ClientEphSecret_.size());
    VioNetCrypto::WipeMemory(ClientEphPublic_.data(), ClientEphPublic_.size());
    VioNetCrypto::WipeMemory(ClientConnectSalt_.data(), ClientConnectSalt_.size());
    VioNetCrypto::WipeMemory(ExpectedServerAcceptProof_.data(), ExpectedServerAcceptProof_.size());
    ClientHandshakeSendCrypto_.Clear();
    ClientHandshakeRecvCrypto_.Clear();
    ClientSessionSendCrypto_.Clear();
    ClientSessionRecvCrypto_.Clear();
    // Fresh session contexts for any future reconnect (which uses a fresh ClientId,
    // fresh 128-bit ConnectSalt, and fresh X25519 ephemeral keypair).
    ClientHandshakeSendCrypto_ = VioNetCrypto();
    ClientHandshakeRecvCrypto_ = VioNetCrypto();
    ClientSessionSendCrypto_ = VioNetCrypto();
    ClientSessionRecvCrypto_ = VioNetCrypto();

    Role_ = EVioNetSessionRole::None;
    ClientHandshakeState_ = EVioHandshakeState::Disconnected;
    ClientNonce_ = 0;
    LastServerTickTime_ = 0.0;
    bClientConnectSent_ = false;
    ClientActorsByServerId_.clear();
    ActorDormancy_.clear();
    ActorRelevancyOverrides_.clear();
    ActorReplicationSendCounts_.clear();
    ReceivedMessages_.clear();
    ClientFragmenter_.Clear();
    LocalCongestion_.Reset();
}

static bool IsAllZeroSessionKey32(const uint8_t* Key) {
    if (!Key) return true;
    uint8_t acc = 0;
    for (size_t i = 0; i < VioNetCrypto::kKeyBytes; ++i) acc |= Key[i];
    return acc == 0;
}

bool UVioNetSession::StartServer(const uint8_t SharedKey[VioNetCrypto::kKeyBytes], double CellSizeCm) {
    if (!SharedKey || IsAllZeroSessionKey32(SharedKey)) {
        return false;
    }
    Disconnect();
    Role_ = EVioNetSessionRole::Server;
    std::memcpy(SharedKey_.data(), SharedKey, VioNetCrypto::kKeyBytes);
    bHasSharedKey_ = true;
    ReplicationGraph_ = FVioReplicationGraph(CellSizeCm);
    ServerFrame_ = 0;
    RejectedFrameCount_ = 0;
    return true;
}

bool UVioNetSession::StartServerUdp(uint16_t Port, const uint8_t SharedKey[VioNetCrypto::kKeyBytes], double CellSizeCm) {
    if (bRequireProductionApprovedTransport_ && !VioNetCrypto::IsProductionTransportApproved()) {
        return false;
    }
    if (!StartServer(SharedKey, CellSizeCm)) {
        return false;
    }
    ServerUdpDriver_ = NewObject<UVioNetDriver>(this);
    // UVioNetSession performs its own end-to-end VioNetCrypto v3 AEAD framing inside VioNetFrame RPCs.
    ServerUdpDriver_->SetRequireProductionApprovedTransport(bRequireProductionApprovedTransport_);
    ServerUdpDriver_->SetAllowInsecurePlaintextForDevelopment(true);
    if (!ServerUdpDriver_->BindUdp(Port)) {
        delete ServerUdpDriver_;
        ServerUdpDriver_ = nullptr;
        Role_ = EVioNetSessionRole::None;
        return false;
    }
    return true;
}

bool UVioNetSession::ConnectLoopbackToServer(UVioNetSession* Server, const uint8_t SharedKey[VioNetCrypto::kKeyBytes]) {
    if (!Server || Server->Role_ != EVioNetSessionRole::Server ||
        !SharedKey || IsAllZeroSessionKey32(SharedKey)) {
        return false;
    }
    Disconnect();

    Role_ = EVioNetSessionRole::Client;
    std::memcpy(SharedKey_.data(), SharedKey, VioNetCrypto::kKeyBytes);
    bHasSharedKey_ = true;
    LocalClientId_ = ooo::Uuid7::New();

    if (!ooo::FillCryptoRandomBytes(ClientConnectSalt_.data(), ClientConnectSalt_.size()) ||
        !ooo::FillCryptoRandomBytes(reinterpret_cast<uint8_t*>(&ClientNonce_), sizeof(ClientNonce_)) ||
        !VioNetCrypto::GenerateX25519Keypair(ClientEphSecret_.data(), ClientEphPublic_.data())) {
        Disconnect();
        return false;
    }
    if (ClientNonce_ == 0) ClientNonce_ = 1;

    uint8_t hs_c2s[VioNetCrypto::kKeyBytes]{};
    uint8_t hs_s2c[VioNetCrypto::kKeyBytes]{};
    DeriveHandshakeKey(SharedKey_.data(), LocalClientId_, ClientConnectSalt_.data(), false, hs_c2s);
    DeriveHandshakeKey(SharedKey_.data(), LocalClientId_, ClientConnectSalt_.data(), true, hs_s2c);
    (void)ClientHandshakeSendCrypto_.SetTrafficKey(hs_c2s, 1u, EVioNetCryptoDirection::ClientToServer);
    (void)ClientHandshakeRecvCrypto_.SetTrafficKey(hs_s2c, 1u, EVioNetCryptoDirection::ServerToClient);
    VioNetCrypto::WipeMemory(hs_c2s, sizeof(hs_c2s));
    VioNetCrypto::WipeMemory(hs_s2c, sizeof(hs_s2c));

    ClientDriver_ = NewObject<UVioNetDriver>(this);
    UVioNetDriver* serverSideDriver = NewObject<UVioNetDriver>(Server);
    serverSideDriver->ConnectLoopback(ClientDriver_);
    Server->ServerLoopbackDrivers_.push_back(serverSideDriver);

    ClientHandshakeState_ = EVioHandshakeState::Disconnected;
    bClientConnectSent_ = false;
    LastConnectSentTime_ = -1e9;
    LastHeartbeatSentTime_ = -1e9;
    RejectedFrameCount_ = 0;
    return true;
}

bool UVioNetSession::ConnectUdp(const std::string& Host, uint16_t ServerPort, const uint8_t SharedKey[VioNetCrypto::kKeyBytes]) {
    if (bRequireProductionApprovedTransport_ && !VioNetCrypto::IsProductionTransportApproved()) {
        return false;
    }
    if (!SharedKey || IsAllZeroSessionKey32(SharedKey)) {
        return false;
    }
    Disconnect();
    Role_ = EVioNetSessionRole::Client;
    std::memcpy(SharedKey_.data(), SharedKey, VioNetCrypto::kKeyBytes);
    bHasSharedKey_ = true;
    LocalClientId_ = ooo::Uuid7::New();

    if (!ooo::FillCryptoRandomBytes(ClientConnectSalt_.data(), ClientConnectSalt_.size()) ||
        !ooo::FillCryptoRandomBytes(reinterpret_cast<uint8_t*>(&ClientNonce_), sizeof(ClientNonce_)) ||
        !VioNetCrypto::GenerateX25519Keypair(ClientEphSecret_.data(), ClientEphPublic_.data())) {
        Disconnect();
        return false;
    }
    if (ClientNonce_ == 0) ClientNonce_ = 1;

    uint8_t hs_c2s[VioNetCrypto::kKeyBytes]{};
    uint8_t hs_s2c[VioNetCrypto::kKeyBytes]{};
    DeriveHandshakeKey(SharedKey_.data(), LocalClientId_, ClientConnectSalt_.data(), false, hs_c2s);
    DeriveHandshakeKey(SharedKey_.data(), LocalClientId_, ClientConnectSalt_.data(), true, hs_s2c);
    (void)ClientHandshakeSendCrypto_.SetTrafficKey(hs_c2s, 1u, EVioNetCryptoDirection::ClientToServer);
    (void)ClientHandshakeRecvCrypto_.SetTrafficKey(hs_s2c, 1u, EVioNetCryptoDirection::ServerToClient);
    VioNetCrypto::WipeMemory(hs_c2s, sizeof(hs_c2s));
    VioNetCrypto::WipeMemory(hs_s2c, sizeof(hs_s2c));

    ClientDriver_ = NewObject<UVioNetDriver>(this);
    ClientDriver_->SetRequireProductionApprovedTransport(bRequireProductionApprovedTransport_);
    ClientDriver_->SetAllowInsecurePlaintextForDevelopment(true);
    if (!ClientDriver_->BindUdp(0) || !ClientDriver_->SetRemoteUdp(Host, ServerPort)) {
        Disconnect();
        return false;
    }

    ClientHandshakeState_ = EVioHandshakeState::Disconnected;
    bClientConnectSent_ = false;
    LastConnectSentTime_ = -1e9;
    LastHeartbeatSentTime_ = -1e9;
    RejectedFrameCount_ = 0;
    return true;
}

bool UVioNetSession::RekeyClientSession(const ooo::Uuid7& ClientId) {
    if (Role_ != EVioNetSessionRole::Server) return false;
    auto it = Clients_.find(ClientId);
    if (it == Clients_.end() || it->second.State != EVioHandshakeState::Connected || !it->second.Driver) {
        return false;
    }
    ServerClientPeer& peer = it->second;
    // Refuse overlapping rekeys until the peer confirms the in-flight epoch rollover
    if (peer.PendingRekeyEpoch != 0u) {
        return false;
    }
    uint8_t rekey_entropy[16]{};
    if (!ooo::FillCryptoRandomBytes(rekey_entropy, sizeof(rekey_entropy))) return false;
    const uint32_t next_epoch = peer.SendCrypto.GetKeyEpoch() + 1u;

    std::vector<uint8_t> body;
    body.reserve(4u + sizeof(rekey_entropy));
    WriteLE32(body, next_epoch);
    body.insert(body.end(), rekey_entropy, rekey_entropy + sizeof(rekey_entropy));

    // Encrypt Rekey notification under current epoch and cache the exact wire frame so
    // retransmits on packet loss are idempotent and never reuse a nonce.
    std::vector<uint8_t> rekey_wire;
    if (!BuildEncryptedWireFrame(peer.SendCrypto, ControlMsgType::Rekey, ClientId, body, rekey_wire)) {
        VioNetCrypto::WipeMemory(rekey_entropy, sizeof(rekey_entropy));
        return false;
    }

    const bool ok_tx = peer.SendCrypto.Rekey(rekey_entropy, sizeof(rekey_entropy));
    const bool ok_rx = peer.RecvCrypto.Rekey(rekey_entropy, sizeof(rekey_entropy));
    VioNetCrypto::WipeMemory(rekey_entropy, sizeof(rekey_entropy));
    if (!ok_tx || !ok_rx) return false;

    peer.PendingRekeyEpoch = next_epoch;
    peer.PendingRekeyWireFrame = rekey_wire;
    peer.PendingRekeyLastSent = LastServerTickTime_;
    peer.Driver->SendRpc(SessionId, "VioNetFrame", rekey_wire, /*reliable=*/false);
    return true;
}

uint32_t UVioNetSession::GetClientKeyEpoch(const ooo::Uuid7& ClientId) const {
    auto it = Clients_.find(ClientId);
    return it != Clients_.end() ? it->second.SendCrypto.GetKeyEpoch() : 0u;
}

bool UVioNetSession::HasPendingClientRekey(const ooo::Uuid7& ClientId) const {
    auto it = Clients_.find(ClientId);
    return it != Clients_.end() && it->second.PendingRekeyEpoch != 0u;
}

bool UVioNetSession::HasClientPreviousEpochKey(const ooo::Uuid7& ClientId) const {
    auto it = Clients_.find(ClientId);
    if (it == Clients_.end()) return false;
    return it->second.RecvCrypto.HasPreviousEpochKey() || it->second.SendCrypto.HasPreviousEpochKey();
}

uint16_t UVioNetSession::GetBoundUdpPort() const {
    if (Role_ == EVioNetSessionRole::Server && ServerUdpDriver_) {
        return ServerUdpDriver_->GetBoundUdpPort();
    }
    if (Role_ == EVioNetSessionRole::Client && ClientDriver_) {
        return ClientDriver_->GetBoundUdpPort();
    }
    return 0;
}

std::string UVioNetSession::GetServerClientReplyHost(const ooo::Uuid7& ClientId) const {
    auto it = Clients_.find(ClientId);
    if (it == Clients_.end() || !it->second.Driver) return {};
    return it->second.Driver->GetRemoteUdpHost();
}

uint16_t UVioNetSession::GetServerClientReplyPort(const ooo::Uuid7& ClientId) const {
    auto it = Clients_.find(ClientId);
    if (it == Clients_.end() || !it->second.Driver) return 0;
    return it->second.Driver->GetRemoteUdpPort();
}

bool UVioNetSession::SetClientImpairmentConfig(const FVioNetImpairmentConfig& Cfg) {
    if (!ClientDriver_) return false;
    ClientDriver_->SetImpairmentConfig(Cfg);
    return true;
}

bool UVioNetSession::SetServerClientImpairmentConfig(const ooo::Uuid7& ClientId,
                                                     const FVioNetImpairmentConfig& Cfg) {
    auto it = Clients_.find(ClientId);
    if (it == Clients_.end() || !it->second.Driver) return false;
    it->second.Driver->SetImpairmentConfig(Cfg);
    return true;
}

bool UVioNetSession::SetServerClientViewPosition(const ooo::Uuid7& ClientId, const FVector& Pos) {
    auto it = Clients_.find(ClientId);
    if (it == Clients_.end()) return false;
    it->second.ViewPosition = Pos;
    return true;
}

void UVioNetSession::SetActorRelevancy(const ooo::Uuid7& ActorId, float RelevancyRadiusCm, float NetPriority) {
    if (!ActorId.IsValid()) return;
    ActorRelevancyOverrides_[ActorId] = {RelevancyRadiusCm, NetPriority};
    if (const FVioRepNode* existing = ReplicationGraph_.FindNode(ActorId)) {
        FVioRepNode updated = *existing;
        updated.relevancy_radius_cm = RelevancyRadiusCm;
        updated.net_priority = NetPriority;
        ReplicationGraph_.RegisterActor(updated);
    }
}

void UVioNetSession::SetActorDormancy(const ooo::Uuid7& ActorId, EVioNetDormancy Dormancy) {
    if (!ActorId.IsValid()) return;
    ActorDormancy_[ActorId] = Dormancy;
}

EVioNetDormancy UVioNetSession::GetActorDormancy(const ooo::Uuid7& ActorId) const {
    auto it = ActorDormancy_.find(ActorId);
    return it != ActorDormancy_.end() ? it->second : EVioNetDormancy::Awake;
}

void UVioNetSession::FlushNetDormancy(const ooo::Uuid7& ActorId) {
    if (!ActorId.IsValid()) return;
    for (auto& kv : Clients_) {
        kv.second.PendingDormancyFlush.insert(ActorId);
    }
}

bool UVioNetSession::BuildEncryptedWireFrame(VioNetCrypto& Crypto,
                                             ControlMsgType Type,
                                             const ooo::Uuid7& ClientId,
                                             const std::vector<uint8_t>& Body,
                                             std::vector<uint8_t>& OutWire,
                                             const uint8_t* HandshakeSalt) {
    OutWire.clear();
    const bool isHandshake = (Type == ControlMsgType::Connect || Type == ControlMsgType::Challenge);
    if (isHandshake && !HandshakeSalt) return false;

    std::vector<uint8_t> plaintext;
    plaintext.reserve(1u + Body.size());
    plaintext.push_back(static_cast<uint8_t>(Type));
    plaintext.insert(plaintext.end(), Body.begin(), Body.end());

    // Outer envelope (entirely authenticated as AEAD AAD):
    //   Phase 0 (handshake): [1B version][1B phase=0][16B ClientId][16B ConnectSalt]
    //   Phase 1 (session):   [1B version][1B phase=1][16B ClientId]
    std::vector<uint8_t> outer_header;
    outer_header.reserve(isHandshake ? 34u : 18u);
    outer_header.push_back(kSessionProtocolVersion);
    outer_header.push_back(isHandshake ? 0u : 1u);
    outer_header.insert(outer_header.end(), ClientId.raw.bytes, ClientId.raw.bytes + 16);
    if (isHandshake) {
        outer_header.insert(outer_header.end(), HandshakeSalt, HandshakeSalt + 16);
    }

    std::vector<uint8_t> encrypted;
    if (!Crypto.EncryptPacket(plaintext.data(), plaintext.size(), encrypted,
                              outer_header.data(), outer_header.size())) {
        return false;
    }

    OutWire.reserve(outer_header.size() + encrypted.size());
    OutWire.insert(OutWire.end(), outer_header.begin(), outer_header.end());
    OutWire.insert(OutWire.end(), encrypted.begin(), encrypted.end());
    return true;
}

void UVioNetSession::SendEncryptedFrame(UVioNetDriver* Driver,
                                        VioNetCrypto& Crypto,
                                        ControlMsgType Type,
                                        const ooo::Uuid7& ClientId,
                                        const std::vector<uint8_t>& Body,
                                        const uint8_t* HandshakeSalt) {
    if (!Driver) return;
    std::vector<uint8_t> wire;
    if (!BuildEncryptedWireFrame(Crypto, Type, ClientId, Body, wire, HandshakeSalt)) {
        return;
    }
    Driver->SendRpc(SessionId, "VioNetFrame", wire, /*reliable=*/false);
}

bool UVioNetSession::SendFragmentedEncrypted(UVioNetDriver* Driver,
                                             VioNetCrypto& Crypto,
                                             const FVioPacketFragmenter& Fragmenter,
                                             FVioCongestionController& Congestion,
                                             uint32_t& ioSeq,
                                             const ooo::Uuid7& ClientId,
                                             const ooo::Uuid7& MessageId,
                                             DataChannelType Channel,
                                             const std::vector<uint8_t>& Payload,
                                             double NowSeconds) {
    if (!Driver) return false;

    std::vector<uint8_t> framed;
    framed.reserve(1u + Payload.size());
    framed.push_back(static_cast<uint8_t>(Channel));
    framed.insert(framed.end(), Payload.begin(), Payload.end());

    std::vector<std::vector<uint8_t>> fragments;
    if (!Fragmenter.Fragment(MessageId, framed, std::max<size_t>(MtuBytes, 64u), fragments)) {
        return false;
    }

    for (const auto& frag : fragments) {
        const uint32_t seq = ++ioSeq;
        std::vector<uint8_t> body;
        body.reserve(4u + frag.size());
        WriteLE32(body, seq);
        body.insert(body.end(), frag.begin(), frag.end());

        SendEncryptedFrame(Driver, Crypto, ControlMsgType::FragmentedData, ClientId, body);
        Congestion.OnPacketSent(seq, NowSeconds, body.size());
    }
    return true;
}

ooo::Uuid7 UVioNetSession::SendMessageToClient(const ooo::Uuid7& ClientId, const std::vector<uint8_t>& Payload) {
    if (Role_ != EVioNetSessionRole::Server) return ooo::Uuid7::Nil();
    auto it = Clients_.find(ClientId);
    if (it == Clients_.end() || it->second.State != EVioHandshakeState::Connected) {
        return ooo::Uuid7::Nil();
    }
    const ooo::Uuid7 msgId = ooo::Uuid7::New();
    if (!SendFragmentedEncrypted(it->second.Driver,
                                 it->second.SendCrypto,
                                 it->second.Fragmenter,
                                 it->second.Congestion,
                                 it->second.NextPacketSeq,
                                 ClientId,
                                 msgId,
                                 DataChannelType::CustomPayload,
                                 Payload,
                                 it->second.LastRecvTime)) {
        return ooo::Uuid7::Nil();
    }
    return msgId;
}

ooo::Uuid7 UVioNetSession::SendMessageToServer(const std::vector<uint8_t>& Payload) {
    if (Role_ != EVioNetSessionRole::Client || ClientHandshakeState_ != EVioHandshakeState::Connected) {
        return ooo::Uuid7::Nil();
    }
    const ooo::Uuid7 msgId = ooo::Uuid7::New();
    if (!SendFragmentedEncrypted(ClientDriver_,
                                 ClientSessionSendCrypto_,
                                 ClientFragmenter_,
                                 LocalCongestion_,
                                 ClientPacketSeq_,
                                 LocalClientId_,
                                 msgId,
                                 DataChannelType::CustomPayload,
                                 Payload,
                                 LastServerHeardTime_)) {
        return ooo::Uuid7::Nil();
    }
    return msgId;
}

void UVioNetSession::DrainReceivedMessages(std::vector<FVioNetCustomMessage>& OutMessages) {
    OutMessages.insert(OutMessages.end(),
                       std::make_move_iterator(ReceivedMessages_.begin()),
                       std::make_move_iterator(ReceivedMessages_.end()));
    ReceivedMessages_.clear();
}

void UVioNetSession::ProcessServerIncoming(UVioNetDriver* SourceDriver,
                                           const std::vector<FVioRpcMessage>& Msgs,
                                           double NowSeconds) {
    for (const FVioRpcMessage& rpc : Msgs) {
        if (rpc.function_name != "VioNetFrame" ||
            rpc.payload.size() < 18u + VioNetCrypto::kOverheadBytes) {
            ++RejectedFrameCount_;
            continue;
        }

        const uint8_t protoVer = rpc.payload[0];
        const uint8_t isSession = rpc.payload[1];
        if (protoVer != kSessionProtocolVersion || (isSession != 0u && isSession != 1u)) {
            ++RejectedFrameCount_;
            continue;
        }

        ooo::Uuid7 clientId;
        std::memcpy(clientId.raw.bytes, rpc.payload.data() + 2, 16);
        if (!clientId.IsValid()) {
            ++RejectedFrameCount_;
            continue;
        }

        const size_t outerLen = (isSession == 0u) ? 34u : 18u;
        if (rpc.payload.size() < outerLen + VioNetCrypto::kOverheadBytes) {
            ++RejectedFrameCount_;
            continue;
        }

        const uint8_t* aadPtr = rpc.payload.data();
        const uint8_t* cipherPtr = rpc.payload.data() + outerLen;
        const size_t cipherLen = rpc.payload.size() - outerLen;
        std::vector<uint8_t> plain;

        if (isSession == 0u) {
            std::array<uint8_t, 16> connectSalt{};
            std::memcpy(connectSalt.data(), rpc.payload.data() + 18, 16);

            auto existingIt = Clients_.find(clientId);
            if (existingIt != Clients_.end()) {
                // Only permit a benign Connect retransmission for a pending ChallengeSent peer
                // with matching ConnectSalt; reject any overwrite attempt against Connected/TimedOut peers!
                ServerClientPeer& peer = existingIt->second;
                if (peer.State != EVioHandshakeState::ChallengeSent || peer.ConnectSalt != connectSalt) {
                    ++RejectedFrameCount_;
                    continue;
                }
                // Verify through the persistent HandshakeRecvCrypto (enforces anti-replay on counter!)
                if (!peer.HandshakeRecvCrypto.DecryptAndVerifyPacket(cipherPtr, cipherLen, plain, nullptr, aadPtr, outerLen) ||
                    plain.empty()) {
                    ++RejectedFrameCount_;
                    continue;
                }
                const auto msgType = static_cast<ControlMsgType>(plain[0]);
                if (msgType != ControlMsgType::Connect || plain.size() < 1u + 1u + 8u + 2u + 32u ||
                    plain[1] != kSessionProtocolVersion) {
                    ++RejectedFrameCount_;
                    continue;
                }
                const uint64_t retryNonce = ReadLE64(plain.data() + 2);
                std::array<uint8_t, 32> retryEphPub{};
                std::memcpy(retryEphPub.data(), plain.data() + 12, 32);
                if (retryNonce != peer.ClientNonce || retryEphPub != peer.ClientEphPublic ||
                    peer.CachedChallengeBody.empty()) {
                    ++RejectedFrameCount_;
                    continue;
                }
                peer.LastRecvTime = NowSeconds;
                // Re-send cached ChallengeBody via persistent HandshakeSendCrypto (monotonically
                // increments counter -> ZERO AEAD nonce reuse, ZERO ephemeral DH regeneration!)
                SendEncryptedFrame(peer.Driver, peer.HandshakeSendCrypto, ControlMsgType::Challenge,
                                   clientId, peer.CachedChallengeBody, connectSalt.data());
                continue;
            }

            // Brand-new ClientId: enforce non-evicting per-server ConnectSalt history
            const std::string saltKey(reinterpret_cast<const char*>(connectSalt.data()), connectSalt.size());
            if (RecentConnectSaltSet_.size() >= kMaxConnectSaltsPerServer ||
                RecentConnectSaltSet_.find(saltKey) != RecentConnectSaltSet_.end()) {
                ++RejectedFrameCount_;
                continue;
            }

            // Derive per-client, per-attempt directional handshake keys
            uint8_t hs_c2s[VioNetCrypto::kKeyBytes]{};
            uint8_t hs_s2c[VioNetCrypto::kKeyBytes]{};
            DeriveHandshakeKey(SharedKey_.data(), clientId, connectSalt.data(), false, hs_c2s);
            DeriveHandshakeKey(SharedKey_.data(), clientId, connectSalt.data(), true, hs_s2c);
            VioNetCrypto hsRecv(hs_c2s, EVioNetCryptoDirection::ClientToServer, 1u);
            VioNetCrypto hsSend(hs_s2c, EVioNetCryptoDirection::ServerToClient, 1u);
            VioNetCrypto::WipeMemory(hs_c2s, sizeof(hs_c2s));
            VioNetCrypto::WipeMemory(hs_s2c, sizeof(hs_s2c));

            if (!hsRecv.DecryptAndVerifyPacket(cipherPtr, cipherLen, plain, nullptr, aadPtr, outerLen) ||
                plain.empty()) {
                ++RejectedFrameCount_;
                continue;
            }
            const auto msgType = static_cast<ControlMsgType>(plain[0]);
            // Connect body: [1B type][1B ver][8B ClientNonce][2B udpPort][32B ClientEphPub][optional 24B viewPos]
            if (msgType != ControlMsgType::Connect || plain.size() < 1u + 1u + 8u + 2u + 32u ||
                plain[1] != kSessionProtocolVersion) {
                ++RejectedFrameCount_;
                continue;
            }

            const uint64_t clientNonce = ReadLE64(plain.data() + 2);
            // Bytes 10..11 carry the wire-format client port field (reserved/ignored for UDP
            // routing; server strictly replies to observed recvfrom source_host/source_port).
            (void)ReadLE16(plain.data() + 10);
            std::array<uint8_t, 32> clientEphPub{};
            std::memcpy(clientEphPub.data(), plain.data() + 12, 32);
            FVector initialViewPos = FVector::ZeroVector;
            if (plain.size() >= 1u + 1u + 8u + 2u + 32u + 24u) {
                double vx = 0.0, vy = 0.0, vz = 0.0;
                std::memcpy(&vx, plain.data() + 44, 8);
                std::memcpy(&vy, plain.data() + 52, 8);
                std::memcpy(&vz, plain.data() + 60, 8);
                initialViewPos = FVector(vx, vy, vz);
            }

            uint8_t srvEphSec[32]{};
            uint8_t srvEphPub[32]{};
            uint8_t sharedDh[32]{};
            uint64_t srvChallengeNonce = 0;
            if (!ooo::FillCryptoRandomBytes(reinterpret_cast<uint8_t*>(&srvChallengeNonce), sizeof(srvChallengeNonce)) ||
                !VioNetCrypto::GenerateX25519Keypair(srvEphSec, srvEphPub) ||
                !VioNetCrypto::ComputeX25519SharedSecret(srvEphSec, clientEphPub.data(), sharedDh)) {
                VioNetCrypto::WipeMemory(srvEphSec, sizeof(srvEphSec));
                VioNetCrypto::WipeMemory(sharedDh, sizeof(sharedDh));
                ++RejectedFrameCount_;
                continue;
            }
            VioNetCrypto::WipeMemory(srvEphSec, sizeof(srvEphSec));
            if (srvChallengeNonce == 0) srvChallengeNonce = 1;

            // Strictly require observed recvfrom UDP source host & port on ServerUdpDriver_
            // (zero fallback to loopback or client-advertised body port!).
            std::string replyHost;
            uint16_t replyPort = 0;
            if (SourceDriver == ServerUdpDriver_) {
                if (rpc.source_host.empty() || rpc.source_port == 0u) {
                    VioNetCrypto::WipeMemory(sharedDh, sizeof(sharedDh));
                    ++RejectedFrameCount_;
                    continue;
                }
                replyHost = rpc.source_host;
                replyPort = rpc.source_port;
            }

            // Record authenticated ConnectSalt into non-evicting O(1) anti-replay table
            RecentConnectSaltSet_.insert(saltKey);

            ServerClientPeer& peer = Clients_[clientId];
            peer.ClientId = clientId;
            peer.ClientNonce = clientNonce;
            peer.ServerChallengeNonce = srvChallengeNonce;
            peer.ConnectSalt = connectSalt;
            peer.ClientEphPublic = clientEphPub;
            std::memcpy(peer.ServerEphPublic.data(), srvEphPub, 32);
            peer.State = EVioHandshakeState::ChallengeSent;
            peer.LastRecvTime = NowSeconds;
            peer.ViewPosition = initialViewPos;
            peer.HandshakeRecvCrypto = std::move(hsRecv);
            peer.HandshakeSendCrypto = std::move(hsSend);

            if (SourceDriver == ServerUdpDriver_) {
                if (peer.bOwnsDriver && peer.Driver) {
                    peer.Driver->CloseUdp();
                    delete peer.Driver;
                }
                peer.Driver = NewObject<UVioNetDriver>(this);
                peer.Driver->SetRequireProductionApprovedTransport(bRequireProductionApprovedTransport_);
                peer.Driver->SetAllowInsecurePlaintextForDevelopment(true);
                if (!peer.Driver->BindUdp(0) || !peer.Driver->SetRemoteUdp(replyHost, replyPort)) {
                    peer.Driver->CloseUdp();
                    delete peer.Driver;
                    peer.Driver = nullptr;
                    peer.bOwnsDriver = false;
                    Clients_.erase(clientId);
                    VioNetCrypto::WipeMemory(sharedDh, sizeof(sharedDh));
                    ++RejectedFrameCount_;
                    continue;
                }
                peer.bOwnsDriver = true;
            } else {
                peer.Driver = SourceDriver;
                peer.bOwnsDriver = false;
            }

            uint8_t c2sKey[VioNetCrypto::kKeyBytes]{};
            uint8_t s2cKey[VioNetCrypto::kKeyBytes]{};
            DeriveDirectionalSessionKeys(SharedKey_.data(),
                                         sharedDh,
                                         SessionId,
                                         clientId,
                                         peer.ConnectSalt.data(),
                                         peer.ClientEphPublic.data(),
                                         peer.ServerEphPublic.data(),
                                         peer.ClientNonce,
                                         peer.ServerChallengeNonce,
                                         c2sKey,
                                         s2cKey);
            ComputeChallengeProof(peer.ServerChallengeNonce,
                                  SessionId,
                                  clientId,
                                  peer.ConnectSalt.data(),
                                  peer.ClientEphPublic.data(),
                                  peer.ServerEphPublic.data(),
                                  c2sKey,
                                  peer.ExpectedChallengeProof.data());
            ComputeServerAcceptProof(peer.ServerChallengeNonce,
                                     SessionId,
                                     clientId,
                                     peer.ConnectSalt.data(),
                                     peer.ClientEphPublic.data(),
                                     peer.ServerEphPublic.data(),
                                     s2cKey,
                                     peer.ServerAcceptProof.data());
            peer.RecvCrypto.Clear();
            peer.SendCrypto.Clear();
            (void)peer.RecvCrypto.SetTrafficKey(c2sKey, 1u, EVioNetCryptoDirection::ClientToServer);
            (void)peer.SendCrypto.SetTrafficKey(s2cKey, 1u, EVioNetCryptoDirection::ServerToClient);
            VioNetCrypto::WipeMemory(sharedDh, sizeof(sharedDh));
            VioNetCrypto::WipeMemory(c2sKey, sizeof(c2sKey));
            VioNetCrypto::WipeMemory(s2cKey, sizeof(s2cKey));

            // Send step 2: encrypted Challenge under persistent ServerToClient handshake context
            std::vector<uint8_t> challengeBody;
            challengeBody.reserve(1u + 8u + 8u + 32u + 16u);
            challengeBody.push_back(kSessionProtocolVersion);
            WriteLE64(challengeBody, peer.ClientNonce);
            WriteLE64(challengeBody, peer.ServerChallengeNonce);
            challengeBody.insert(challengeBody.end(), peer.ServerEphPublic.begin(), peer.ServerEphPublic.end());
            challengeBody.insert(challengeBody.end(), SessionId.raw.bytes, SessionId.raw.bytes + 16);
            peer.CachedChallengeBody = challengeBody;

            SendEncryptedFrame(peer.Driver, peer.HandshakeSendCrypto, ControlMsgType::Challenge,
                               clientId, peer.CachedChallengeBody, connectSalt.data());
        } else {
            auto cIt = Clients_.find(clientId);
            if (cIt == Clients_.end()) {
                ++RejectedFrameCount_;
                continue;
            }
            ServerClientPeer& peer = cIt->second;

            uint32_t rxEpoch = 0;
            if (!peer.RecvCrypto.DecryptAndVerifyPacket(cipherPtr, cipherLen, plain, nullptr,
                                                        aadPtr, outerLen, &rxEpoch) ||
                plain.empty()) {
                ++RejectedFrameCount_;
                continue;
            }

            peer.LastRecvTime = NowSeconds;
            if (peer.PendingRekeyEpoch != 0u && rxEpoch == peer.PendingRekeyEpoch) {
                peer.PendingRekeyEpoch = 0u;
                peer.PendingRekeyWireFrame.clear();
                peer.SendCrypto.DropPreviousEpochKey();
                peer.RecvCrypto.DropPreviousEpochKey();
            }

            const auto msgType = static_cast<ControlMsgType>(plain[0]);

            if (msgType == ControlMsgType::ChallengeResponse) {
                if (peer.State != EVioHandshakeState::ChallengeSent || plain.size() < 1u + 32u) {
                    ++RejectedFrameCount_;
                    continue;
                }
                if (crypto_verify32(plain.data() + 1, peer.ExpectedChallengeProof.data()) != 0) {
                    ++RejectedFrameCount_;
                    continue;
                }
                // Immediately erase all Phase-0 handshake material once mutual DH completes
                VioNetCrypto::WipeMemory(peer.ExpectedChallengeProof.data(), peer.ExpectedChallengeProof.size());
                peer.HandshakeSendCrypto.Clear();
                peer.HandshakeRecvCrypto.Clear();
                if (!peer.CachedChallengeBody.empty()) {
                    VioNetCrypto::WipeMemory(peer.CachedChallengeBody.data(), peer.CachedChallengeBody.size());
                    peer.CachedChallengeBody.clear();
                }

                peer.State = EVioHandshakeState::Connected;
                TimedOutClientIds_.erase(clientId);

                // Send step 3: encrypted Accept with explicit 32B server transcript confirmation proof
                std::vector<uint8_t> acceptBody;
                acceptBody.reserve(16u + 32u);
                acceptBody.insert(acceptBody.end(), SessionId.raw.bytes, SessionId.raw.bytes + 16);
                acceptBody.insert(acceptBody.end(), peer.ServerAcceptProof.begin(), peer.ServerAcceptProof.end());
                VioNetCrypto::WipeMemory(peer.ServerAcceptProof.data(), peer.ServerAcceptProof.size());
                SendEncryptedFrame(peer.Driver, peer.SendCrypto, ControlMsgType::Accept, clientId, acceptBody);
            } else if (msgType == ControlMsgType::RekeyAck && peer.State == EVioHandshakeState::Connected) {
                if (plain.size() >= 5u) {
                    const uint32_t ackEpoch = ReadLE32(plain.data() + 1);
                    if (peer.PendingRekeyEpoch != 0u && ackEpoch == peer.PendingRekeyEpoch) {
                        peer.PendingRekeyEpoch = 0u;
                        peer.PendingRekeyWireFrame.clear();
                        peer.SendCrypto.DropPreviousEpochKey();
                        peer.RecvCrypto.DropPreviousEpochKey();
                    }
                }
            } else if (msgType == ControlMsgType::Heartbeat && peer.State == EVioHandshakeState::Connected) {
                if (plain.size() < 1u + 4u + 24u) continue;
                const uint32_t hbSeq = ReadLE32(plain.data() + 1);
                double vx = 0.0, vy = 0.0, vz = 0.0;
                std::memcpy(&vx, plain.data() + 5, 8);
                std::memcpy(&vy, plain.data() + 13, 8);
                std::memcpy(&vz, plain.data() + 21, 8);
                peer.ViewPosition = FVector(vx, vy, vz);

                // Echo HeartbeatAck back to client so client tracks RTT + AIMD
                std::vector<uint8_t> ackBody;
                WriteLE32(ackBody, hbSeq);
                SendEncryptedFrame(peer.Driver, peer.SendCrypto, ControlMsgType::HeartbeatAck, clientId, ackBody);
            } else if (msgType == ControlMsgType::HeartbeatAck && peer.State == EVioHandshakeState::Connected) {
                if (plain.size() >= 5u) {
                    const uint32_t ackedSeq = ReadLE32(plain.data() + 1);
                    peer.Congestion.OnPacketAcked(ackedSeq, NowSeconds);
                }
            } else if (msgType == ControlMsgType::FragmentedData && peer.State == EVioHandshakeState::Connected) {
                if (plain.size() < 5u) continue;
                const uint32_t pktSeq = ReadLE32(plain.data() + 1);
                std::vector<uint8_t> fragBytes(plain.begin() + 5, plain.end());

                // Ack packet sequence for client congestion controller
                std::vector<uint8_t> ackBody;
                WriteLE32(ackBody, pktSeq);
                SendEncryptedFrame(peer.Driver, peer.SendCrypto, ControlMsgType::HeartbeatAck, clientId, ackBody);

                ooo::Uuid7 msgId;
                std::vector<uint8_t> complete;
                if (peer.Fragmenter.ReceiveFragment(fragBytes, NowSeconds, msgId, complete) && !complete.empty()) {
                    const auto ch = static_cast<DataChannelType>(complete[0]);
                    if (ch == DataChannelType::CustomPayload) {
                        FVioNetCustomMessage msg;
                        msg.MessageId = msgId;
                        msg.SenderClientId = clientId;
                        msg.Payload.assign(complete.begin() + 1, complete.end());
                        ReceivedMessages_.push_back(std::move(msg));
                    }
                }
            }
        }
    }
}

void UVioNetSession::TickServer(UWorld* World, double NowSeconds) {
    if (Role_ != EVioNetSessionRole::Server) return;

    ++ServerFrame_;
    LastServerTickTime_ = NowSeconds;

    // 1. Poll all incoming server drivers (UDP + all Loopback peers)
    std::vector<FVioRpcMessage> incoming;
    if (ServerUdpDriver_) {
        incoming.clear();
        ServerUdpDriver_->PollIncoming(incoming, nullptr);
        ProcessServerIncoming(ServerUdpDriver_, incoming, NowSeconds);
    }
    for (UVioNetDriver* lb : ServerLoopbackDrivers_) {
        if (!lb) continue;
        incoming.clear();
        lb->PollIncoming(incoming, nullptr);
        ProcessServerIncoming(lb, incoming, NowSeconds);
    }

    // 2. Enforce per-client heartbeat timeout, prune stale fragments, retransmit pending
    //    rekey notifications (idempotent cached wire bytes), and trigger automatic rekeys.
    for (auto& kv : Clients_) {
        ServerClientPeer& peer = kv.second;
        peer.Fragmenter.PruneStale(NowSeconds, FragmentTimeoutSeconds);
        if (peer.State == EVioHandshakeState::Connected &&
            (NowSeconds - peer.LastRecvTime) > ClientTimeoutSeconds) {
            peer.State = EVioHandshakeState::TimedOut;
            TimedOutClientIds_.insert(peer.ClientId);
            continue;
        }
        if (peer.State == EVioHandshakeState::Connected && peer.Driver) {
            if (peer.PendingRekeyEpoch != 0u && !peer.PendingRekeyWireFrame.empty() &&
                (NowSeconds - peer.PendingRekeyLastSent) >= HeartbeatIntervalSeconds) {
                peer.Driver->SendRpc(SessionId, "VioNetFrame", peer.PendingRekeyWireFrame, /*reliable=*/false);
                peer.PendingRekeyLastSent = NowSeconds;
            } else if (peer.PendingRekeyEpoch == 0u && peer.SendCrypto.NeedsRekey()) {
                (void)RekeyClientSession(peer.ClientId);
            }
        }
    }

    if (!World) return;

    // 3. Synchronize world actors into spatial FVioReplicationGraph (keyed by Actor->ObjectId)
    std::unordered_map<ooo::Uuid7, AActor*> liveActors;
    for (int32 i = 0; i < World->Actors.Num(); ++i) {
        AActor* actor = World->Actors[i];
        if (!actor || actor->IsGarbage()) continue;
        const ooo::Uuid7 aid = actor->ObjectId;
        liveActors.emplace(aid, actor);

        if (ReplicationGraph_.FindNode(aid) == nullptr) {
            FVioRepNode node;
            node.actor_id = aid;
            node.position = actor->GetActorLocation();
            node.relevancy_radius_cm = DefaultRelevancyRadiusCm;
            node.net_priority = 1.0f;
            auto ov = ActorRelevancyOverrides_.find(aid);
            if (ov != ActorRelevancyOverrides_.end()) {
                node.relevancy_radius_cm = ov->second.first;
                node.net_priority = ov->second.second;
            }
            ReplicationGraph_.RegisterActor(node);
        } else {
            ReplicationGraph_.UpdateActorPosition(aid, actor->GetActorLocation());
        }
    }

    // 4. For each Connected client, gather spatially relevant actors, respect dormancy,
    //    fragment via FVioPacketFragmenter, encrypt via VioNetCrypto, and send!
    std::vector<ooo::Uuid7> relevantIds;
    for (auto& kv : Clients_) {
        ServerClientPeer& peer = kv.second;
        if (peer.State != EVioHandshakeState::Connected || !peer.Driver) continue;

        ReplicationGraph_.GatherRelevantActorsForClient(peer.ViewPosition,
                                                        ServerFrame_,
                                                        MaxActorsPerClientTick,
                                                        relevantIds);

        std::vector<AActor*> toSend;
        toSend.reserve(relevantIds.size());
        for (const ooo::Uuid7& aid : relevantIds) {
            auto aIt = liveActors.find(aid);
            if (aIt == liveActors.end()) continue;

            const EVioNetDormancy dormancy = GetActorDormancy(aid);
            const bool flushed = peer.PendingDormancyFlush.erase(aid) > 0;
            bool shouldReplicate = false;

            switch (dormancy) {
                case EVioNetDormancy::Awake:
                    shouldReplicate = true;
                    break;
                case EVioNetDormancy::DormantAll:
                    shouldReplicate = flushed;
                    break;
                case EVioNetDormancy::DormantInitial:
                    if (peer.InitialReplicatedActors.insert(aid).second || flushed) {
                        shouldReplicate = true;
                    }
                    break;
            }

            if (shouldReplicate) {
                toSend.push_back(aIt->second);
            }
        }

        if (toSend.empty()) continue;

        FNetBitWriter bw;
        bw.WriteUInt32(static_cast<uint32_t>(toSend.size()));
        for (AActor* actor : toSend) {
            bw.WriteUuid(actor->ObjectId);
            bw.WriteString(actor->GetClass()->ClassName.Std());
            bw.WriteVector(actor->GetActorLocation(), 0.01);
            bw.WriteRotator(actor->GetActorRotation());
            bw.WriteVector(actor->GetActorTransform().GetScale3D(), 0.01);
            bw.WriteBool(actor->bHidden);
            ActorReplicationSendCounts_[actor->ObjectId]++;
        }

        const ooo::Uuid7 snapMsgId = ooo::Uuid7::New();
        SendFragmentedEncrypted(peer.Driver,
                                peer.SendCrypto,
                                peer.Fragmenter,
                                peer.Congestion,
                                peer.NextPacketSeq,
                                peer.ClientId,
                                snapMsgId,
                                DataChannelType::ActorSnapshot,
                                bw.GetBuffer(),
                                NowSeconds);
    }
}

void UVioNetSession::ApplyClientActorSnapshot(UWorld* World, const std::vector<uint8_t>& Data) {
    if (!World || Data.empty()) return;

    FNetBitReader br(Data);
    const uint32_t count = br.ReadUInt32();
    if (br.HasError() || count > 65536u) return;

    for (uint32_t i = 0; i < count; ++i) {
        const ooo::Uuid7 serverActorId = br.ReadUuid();
        const std::string clsName = br.ReadString();
        const FVector loc = br.ReadVector(0.01);
        const FRotator rot = br.ReadRotator();
        const FVector scl = br.ReadVector(0.01);
        const bool hidden = br.ReadBool();
        if (br.HasError() || !serverActorId.IsValid()) break;

        AActor* proxy = nullptr;
        auto it = ClientActorsByServerId_.find(serverActorId);
        if (it != ClientActorsByServerId_.end() && it->second && !it->second->IsGarbage()) {
            proxy = it->second;
        } else {
            UClass* cls = ooo::ClassRegistry::Get().FindClassByName(clsName);
            if (!cls || !cls->IsChildOf(AActor::StaticClass())) {
                cls = AActor::StaticClass();
            }
            proxy = World->SpawnActorByClass(cls);
            if (proxy && !proxy->GetRootComponent()) {
                USceneComponent* root = NewObject<USceneComponent>(proxy);
                proxy->SetRootComponent(root);
                World->RegisterSceneComponent(root);
            }
            if (proxy) {
                ClientActorsByServerId_[serverActorId] = proxy;
            }
        }

        if (proxy) {
            proxy->SetActorLocationAndRotation(loc, rot);
            proxy->SetActorScale3D(scl);
            proxy->SetActorHiddenInGame(hidden);
        }
    }
}

void UVioNetSession::TickClient(UWorld* World, double NowSeconds) {
    if (Role_ != EVioNetSessionRole::Client || !ClientDriver_) return;

    // 1. Initiate or retry Step 1 (Connect) if not yet connected
    if (ClientHandshakeState_ == EVioHandshakeState::Disconnected ||
        (ClientHandshakeState_ == EVioHandshakeState::ConnectSent &&
         (NowSeconds - LastConnectSentTime_) >= HeartbeatIntervalSeconds)) {
        std::vector<uint8_t> connectBody;
        connectBody.reserve(1u + 8u + 2u + 32u + 24u);
        connectBody.push_back(kSessionProtocolVersion);
        WriteLE64(connectBody, ClientNonce_);
        WriteLE16(connectBody, ClientDriver_->GetBoundUdpPort());
        connectBody.insert(connectBody.end(), ClientEphPublic_.begin(), ClientEphPublic_.end());
        const double coords[3] = {ClientViewPosition_.X, ClientViewPosition_.Y, ClientViewPosition_.Z};
        const auto* rawCoords = reinterpret_cast<const uint8_t*>(coords);
        connectBody.insert(connectBody.end(), rawCoords, rawCoords + sizeof(coords));

        SendEncryptedFrame(ClientDriver_, ClientHandshakeSendCrypto_, ControlMsgType::Connect,
                           LocalClientId_, connectBody, ClientConnectSalt_.data());
        ClientHandshakeState_ = EVioHandshakeState::ConnectSent;
        bClientConnectSent_ = true;
        LastConnectSentTime_ = NowSeconds;
    }

    // 2. Poll incoming packets from server
    std::vector<FVioRpcMessage> incoming;
    ClientDriver_->PollIncoming(incoming, nullptr);

    for (const FVioRpcMessage& rpc : incoming) {
        if (rpc.function_name != "VioNetFrame" ||
            rpc.payload.size() < 18u + VioNetCrypto::kOverheadBytes) {
            ++RejectedFrameCount_;
            continue;
        }
        const uint8_t protoVer = rpc.payload[0];
        const uint8_t isSession = rpc.payload[1];
        if (protoVer != kSessionProtocolVersion || (isSession != 0u && isSession != 1u)) {
            ++RejectedFrameCount_;
            continue;
        }
        ooo::Uuid7 packetClientId;
        std::memcpy(packetClientId.raw.bytes, rpc.payload.data() + 2, 16);
        if (packetClientId != LocalClientId_) {
            ++RejectedFrameCount_;
            continue;
        }

        const size_t outerLen = (isSession == 0u) ? 34u : 18u;
        if (rpc.payload.size() < outerLen + VioNetCrypto::kOverheadBytes) {
            ++RejectedFrameCount_;
            continue;
        }

        const uint8_t* aadPtr = rpc.payload.data();
        const uint8_t* cipherPtr = rpc.payload.data() + outerLen;
        const size_t cipherLen = rpc.payload.size() - outerLen;
        std::vector<uint8_t> plain;

        if (isSession == 0u) {
            // Strict handshake state machine: Phase-0 Challenge is only valid while awaiting Challenge
            if (ClientHandshakeState_ != EVioHandshakeState::ConnectSent) {
                ++RejectedFrameCount_;
                continue;
            }
            if (std::memcmp(rpc.payload.data() + 18, ClientConnectSalt_.data(), 16) != 0) {
                ++RejectedFrameCount_;
                continue;
            }
            if (!ClientHandshakeRecvCrypto_.DecryptAndVerifyPacket(cipherPtr, cipherLen, plain, nullptr, aadPtr, outerLen) ||
                plain.empty()) {
                ++RejectedFrameCount_;
                continue;
            }
            const auto msgType = static_cast<ControlMsgType>(plain[0]);
            // Challenge body: [1B type][1B ver][8B echoedClientNonce][8B serverNonce][32B srvEphPub][16B serverSessionId]
            if (msgType == ControlMsgType::Challenge && plain.size() >= 1u + 1u + 8u + 8u + 32u + 16u) {
                if (plain[1] != kSessionProtocolVersion) {
                    ++RejectedFrameCount_;
                    continue;
                }
                const uint64_t echoedClientNonce = ReadLE64(plain.data() + 2);
                if (echoedClientNonce != ClientNonce_) {
                    ++RejectedFrameCount_;
                    continue;
                }
                const uint64_t serverNonce = ReadLE64(plain.data() + 10);
                uint8_t srvEphPub[32]{};
                std::memcpy(srvEphPub, plain.data() + 18, 32);
                std::memcpy(RemoteServerSessionId_.raw.bytes, plain.data() + 50, 16);

                uint8_t sharedDh[32]{};
                if (!VioNetCrypto::ComputeX25519SharedSecret(ClientEphSecret_.data(), srvEphPub, sharedDh)) {
                    ++RejectedFrameCount_;
                    continue;
                }
                // Wipe ephemeral private key once DH is computed
                VioNetCrypto::WipeMemory(ClientEphSecret_.data(), ClientEphSecret_.size());

                uint8_t c2sKey[VioNetCrypto::kKeyBytes]{};
                uint8_t s2cKey[VioNetCrypto::kKeyBytes]{};
                DeriveDirectionalSessionKeys(SharedKey_.data(),
                                             sharedDh,
                                             RemoteServerSessionId_,
                                             LocalClientId_,
                                             ClientConnectSalt_.data(),
                                             ClientEphPublic_.data(),
                                             srvEphPub,
                                             ClientNonce_,
                                             serverNonce,
                                             c2sKey,
                                             s2cKey);
                ClientSessionSendCrypto_.Clear();
                ClientSessionRecvCrypto_.Clear();
                (void)ClientSessionSendCrypto_.SetTrafficKey(c2sKey, 1u, EVioNetCryptoDirection::ClientToServer);
                (void)ClientSessionRecvCrypto_.SetTrafficKey(s2cKey, 1u, EVioNetCryptoDirection::ServerToClient);

                uint8_t proof[32]{};
                ComputeChallengeProof(serverNonce,
                                      RemoteServerSessionId_,
                                      LocalClientId_,
                                      ClientConnectSalt_.data(),
                                      ClientEphPublic_.data(),
                                      srvEphPub,
                                      c2sKey,
                                      proof);
                ComputeServerAcceptProof(serverNonce,
                                         RemoteServerSessionId_,
                                         LocalClientId_,
                                         ClientConnectSalt_.data(),
                                         ClientEphPublic_.data(),
                                         srvEphPub,
                                         s2cKey,
                                         ExpectedServerAcceptProof_.data());
                VioNetCrypto::WipeMemory(sharedDh, sizeof(sharedDh));
                VioNetCrypto::WipeMemory(c2sKey, sizeof(c2sKey));
                VioNetCrypto::WipeMemory(s2cKey, sizeof(s2cKey));

                std::vector<uint8_t> respBody(proof, proof + 32);
                VioNetCrypto::WipeMemory(proof, sizeof(proof));
                SendEncryptedFrame(ClientDriver_, ClientSessionSendCrypto_, ControlMsgType::ChallengeResponse,
                                   LocalClientId_, respBody);
                ClientHandshakeState_ = EVioHandshakeState::ChallengeSent;
                LastServerHeardTime_ = NowSeconds;
            } else {
                ++RejectedFrameCount_;
            }
        } else {
            uint32_t rxEpoch = 0;
            if (!ClientSessionRecvCrypto_.DecryptAndVerifyPacket(cipherPtr, cipherLen, plain, nullptr,
                                                                 aadPtr, outerLen, &rxEpoch) ||
                plain.empty()) {
                ++RejectedFrameCount_;
                continue;
            }
            LastServerHeardTime_ = NowSeconds;
            const auto msgType = static_cast<ControlMsgType>(plain[0]);

            if (msgType == ControlMsgType::Accept) {
                // Mutual server authentication: Accept is only valid in ChallengeSent with matching
                // ServerSessionId and valid 32B ServerAcceptProof verified in constant time.
                if (ClientHandshakeState_ != EVioHandshakeState::ChallengeSent ||
                    plain.size() < 1u + 16u + 32u ||
                    std::memcmp(plain.data() + 1, RemoteServerSessionId_.raw.bytes, 16) != 0 ||
                    crypto_verify32(plain.data() + 17, ExpectedServerAcceptProof_.data()) != 0) {
                    ++RejectedFrameCount_;
                    continue;
                }
                VioNetCrypto::WipeMemory(ExpectedServerAcceptProof_.data(), ExpectedServerAcceptProof_.size());
                ClientHandshakeSendCrypto_.Clear();
                ClientHandshakeRecvCrypto_.Clear();
                ClientHandshakeState_ = EVioHandshakeState::Connected;
                LastHeartbeatSentTime_ = -1e9; // Send first heartbeat promptly
            } else if (msgType == ControlMsgType::Rekey &&
                       ClientHandshakeState_ == EVioHandshakeState::Connected) {
                if (plain.size() >= 1u + 4u + 16u) {
                    const uint32_t newEpoch = ReadLE32(plain.data() + 1);
                    const uint8_t* entropy = plain.data() + 5;
                    const uint32_t curEpoch = ClientSessionRecvCrypto_.GetKeyEpoch();
                    if (newEpoch == curEpoch + 1u) {
                        if (ClientSessionSendCrypto_.Rekey(entropy, 16u) &&
                            ClientSessionRecvCrypto_.Rekey(entropy, 16u)) {
                            std::vector<uint8_t> ackBody;
                            WriteLE32(ackBody, newEpoch);
                            SendEncryptedFrame(ClientDriver_, ClientSessionSendCrypto_,
                                               ControlMsgType::RekeyAck, LocalClientId_, ackBody);
                        }
                    } else if (newEpoch == curEpoch) {
                        // Idempotent ack for retransmitted Rekey notification
                        std::vector<uint8_t> ackBody;
                        WriteLE32(ackBody, curEpoch);
                        SendEncryptedFrame(ClientDriver_, ClientSessionSendCrypto_,
                                           ControlMsgType::RekeyAck, LocalClientId_, ackBody);
                    } else {
                        ++RejectedFrameCount_;
                    }
                }
            } else if (msgType == ControlMsgType::HeartbeatAck) {
                if (plain.size() >= 5u) {
                    const uint32_t ackedSeq = ReadLE32(plain.data() + 1);
                    LocalCongestion_.OnPacketAcked(ackedSeq, NowSeconds);
                }
            } else if (msgType == ControlMsgType::FragmentedData &&
                       ClientHandshakeState_ == EVioHandshakeState::Connected) {
                if (plain.size() < 5u) continue;
                const uint32_t pktSeq = ReadLE32(plain.data() + 1);
                std::vector<uint8_t> fragBytes(plain.begin() + 5, plain.end());

                // Ack packet back to server congestion controller
                std::vector<uint8_t> ackBody;
                WriteLE32(ackBody, pktSeq);
                SendEncryptedFrame(ClientDriver_, ClientSessionSendCrypto_, ControlMsgType::HeartbeatAck,
                                   LocalClientId_, ackBody);

                ooo::Uuid7 msgId;
                std::vector<uint8_t> complete;
                if (ClientFragmenter_.ReceiveFragment(fragBytes, NowSeconds, msgId, complete) && !complete.empty()) {
                    const auto ch = static_cast<DataChannelType>(complete[0]);
                    if (ch == DataChannelType::ActorSnapshot) {
                        std::vector<uint8_t> snap(complete.begin() + 1, complete.end());
                        ApplyClientActorSnapshot(World, snap);
                    } else if (ch == DataChannelType::CustomPayload) {
                        FVioNetCustomMessage msg;
                        msg.MessageId = msgId;
                        msg.SenderClientId = RemoteServerSessionId_;
                        msg.Payload.assign(complete.begin() + 1, complete.end());
                        ReceivedMessages_.push_back(std::move(msg));
                    }
                }
            }

            // Once the server has sent an authenticated packet under the new epoch, drop retired grace keys
            if (ClientHandshakeState_ == EVioHandshakeState::Connected &&
                rxEpoch == ClientSessionRecvCrypto_.GetKeyEpoch() &&
                (ClientSessionRecvCrypto_.HasPreviousEpochKey() || ClientSessionSendCrypto_.HasPreviousEpochKey())) {
                ClientSessionRecvCrypto_.DropPreviousEpochKey();
                ClientSessionSendCrypto_.DropPreviousEpochKey();
            }
        }
    }

    ClientFragmenter_.PruneStale(NowSeconds, FragmentTimeoutSeconds);

    // 3. Periodic client heartbeat & timeout check
    if (ClientHandshakeState_ == EVioHandshakeState::Connected) {
        if ((NowSeconds - LastServerHeardTime_) > ClientTimeoutSeconds) {
            ClientHandshakeState_ = EVioHandshakeState::TimedOut;
            return;
        }
        if ((NowSeconds - LastHeartbeatSentTime_) >= HeartbeatIntervalSeconds) {
            const uint32_t hbSeq = ++ClientPacketSeq_;
            std::vector<uint8_t> hbBody;
            hbBody.reserve(28u);
            WriteLE32(hbBody, hbSeq);
            const double coords[3] = {ClientViewPosition_.X, ClientViewPosition_.Y, ClientViewPosition_.Z};
            const auto* rawCoords = reinterpret_cast<const uint8_t*>(coords);
            hbBody.insert(hbBody.end(), rawCoords, rawCoords + sizeof(coords));

            SendEncryptedFrame(ClientDriver_, ClientSessionSendCrypto_, ControlMsgType::Heartbeat,
                               LocalClientId_, hbBody);
            LocalCongestion_.OnPacketSent(hbSeq, NowSeconds, hbBody.size());
            LastHeartbeatSentTime_ = NowSeconds;
        }
    }
}

size_t UVioNetSession::GetConnectedClientCount() const {
    size_t count = 0;
    for (const auto& kv : Clients_) {
        if (kv.second.State == EVioHandshakeState::Connected) ++count;
    }
    return count;
}

bool UVioNetSession::IsClientConnectedOnServer(const ooo::Uuid7& ClientId) const {
    auto it = Clients_.find(ClientId);
    return it != Clients_.end() && it->second.State == EVioHandshakeState::Connected;
}

EVioHandshakeState UVioNetSession::GetClientStateOnServer(const ooo::Uuid7& ClientId) const {
    auto it = Clients_.find(ClientId);
    return it != Clients_.end() ? it->second.State : EVioHandshakeState::Disconnected;
}

const FVioCongestionController* UVioNetSession::GetClientCongestionOnServer(const ooo::Uuid7& ClientId) const {
    auto it = Clients_.find(ClientId);
    return it != Clients_.end() ? &it->second.Congestion : nullptr;
}

AActor* UVioNetSession::FindReplicatedActorOnClient(const ooo::Uuid7& ServerActorId) const {
    auto it = ClientActorsByServerId_.find(ServerActorId);
    return it != ClientActorsByServerId_.end() ? it->second : nullptr;
}

uint64_t UVioNetSession::GetServerReplicatedActorSendCount(const ooo::Uuid7& ActorId) const {
    auto it = ActorReplicationSendCounts_.find(ActorId);
    return it != ActorReplicationSendCounts_.end() ? it->second : 0;
}

// ============================================================================
// 4. UVioReplayDriver
// ============================================================================
UVioReplayDriver::UVioReplayDriver()
    : DriverId(ooo::Uuid7::New()) {}

void UVioReplayDriver::CaptureSnapshot(UWorld* World,
                                       std::unordered_map<ooo::Uuid7, FVioReplayActorState>& OutMap) const {
    OutMap.clear();
    if (!World) return;

    for (int32 i = 0; i < World->Actors.Num(); ++i) {
        AActor* actor = World->Actors[i];
        if (!actor || actor->IsGarbage()) continue;

        FVioReplayActorState st;
        st.ActorId = actor->ObjectId;
        st.ClassName = actor->GetClass()->ClassName.Std();
        st.Location = actor->GetActorLocation();
        st.Rotation = actor->GetActorRotation();
        st.Scale = actor->GetActorTransform().GetScale3D();
        st.bHidden = actor->bHidden;
        OutMap.emplace(st.ActorId, std::move(st));
    }
}

bool UVioReplayDriver::ActorStatesDiffer(const FVioReplayActorState& A, const FVioReplayActorState& B) {
    if (A.bHidden != B.bHidden || A.ClassName != B.ClassName) return true;
    if (FVector::DistSquared(A.Location, B.Location) > 1e-6) return true;
    if (FVector::DistSquared(A.Scale, B.Scale) > 1e-6) return true;
    if (std::fabs(FMath::FindDeltaAngleDegrees(A.Rotation.Pitch, B.Rotation.Pitch)) > 1e-3 ||
        std::fabs(FMath::FindDeltaAngleDegrees(A.Rotation.Yaw, B.Rotation.Yaw)) > 1e-3 ||
        std::fabs(FMath::FindDeltaAngleDegrees(A.Rotation.Roll, B.Rotation.Roll)) > 1e-3) {
        return true;
    }
    return false;
}

void UVioReplayDriver::StartRecording(UWorld* World, float KeyframeIntervalS) {
    RecordingId_ = ooo::Uuid7::New();
    KeyframeIntervalSeconds_ = std::max(0.05f, KeyframeIntervalS);
    bIsRecording_ = true;
    bIsPlaying_ = false;
    bIsPaused_ = false;
    RecordTimeSeconds_ = 0.0;
    LastKeyframeTime_ = -1e9;
    Frames_.clear();
    KeyframeIndices_.clear();
    LastRecordedSnapshot_.clear();

    if (World) {
        RecordFrame(World, 0.0f);
    }
}

void UVioReplayDriver::RecordFrame(UWorld* World, float Dt) {
    if (!bIsRecording_ || !World) return;

    RecordTimeSeconds_ += std::max(0.0, static_cast<double>(Dt));

    std::unordered_map<ooo::Uuid7, FVioReplayActorState> current;
    CaptureSnapshot(World, current);

    const bool makeKeyframe = Frames_.empty() ||
                              ((RecordTimeSeconds_ - LastKeyframeTime_) + 1e-6 >= static_cast<double>(KeyframeIntervalSeconds_));

    FVioReplayFrame frame;
    frame.FrameId = ooo::Uuid7::New();
    frame.FrameIndex = static_cast<uint32_t>(Frames_.size());
    frame.TimestampSeconds = RecordTimeSeconds_;
    frame.bIsKeyframe = makeKeyframe;

    if (makeKeyframe) {
        frame.KeyframeActors.reserve(current.size());
        for (const auto& kv : current) {
            frame.KeyframeActors.push_back(kv.second);
        }
        std::sort(frame.KeyframeActors.begin(), frame.KeyframeActors.end(),
                  [](const FVioReplayActorState& a, const FVioReplayActorState& b) {
                      return a.ActorId < b.ActorId;
                  });
        KeyframeIndices_.push_back(Frames_.size());
        LastKeyframeTime_ = RecordTimeSeconds_;
    } else {
        // Delta frame: emit only spawned/changed actors and destroyed actor IDs
        for (const auto& kv : current) {
            auto prevIt = LastRecordedSnapshot_.find(kv.first);
            if (prevIt == LastRecordedSnapshot_.end() || ActorStatesDiffer(prevIt->second, kv.second)) {
                frame.SpawnedOrUpdatedActors.push_back(kv.second);
            }
        }
        std::sort(frame.SpawnedOrUpdatedActors.begin(), frame.SpawnedOrUpdatedActors.end(),
                  [](const FVioReplayActorState& a, const FVioReplayActorState& b) {
                      return a.ActorId < b.ActorId;
                  });

        for (const auto& kv : LastRecordedSnapshot_) {
            if (current.find(kv.first) == current.end()) {
                frame.DestroyedActorIds.push_back(kv.first);
            }
        }
        std::sort(frame.DestroyedActorIds.begin(), frame.DestroyedActorIds.end());
    }

    LastRecordedSnapshot_ = std::move(current);
    Frames_.push_back(std::move(frame));
}

void UVioReplayDriver::StopRecording() {
    bIsRecording_ = false;
}

void UVioReplayDriver::StartPlayback(UWorld* World) {
    bIsRecording_ = false;
    bIsPlaying_ = true;
    bIsPaused_ = false;
    PlaybackTimeSeconds_ = 0.0;
    PlaybackActorsByRecordedId_.clear();

    if (World && !Frames_.empty()) {
        SeekToTime(World, 0.0);
    }
}

void UVioReplayDriver::StopPlayback() {
    bIsPlaying_ = false;
    bIsPaused_ = false;
}

void UVioReplayDriver::SetPlaybackSpeed(float Rate) {
    PlaybackSpeed_ = FMath::Clamp(Rate, -16.0f, 16.0f);
}

void UVioReplayDriver::ReconstructStateAtFrame(size_t FrameIdx,
                                               std::unordered_map<ooo::Uuid7, FVioReplayActorState>& OutState) const {
    OutState.clear();
    if (Frames_.empty() || FrameIdx >= Frames_.size()) return;

    // Locate nearest keyframe at or before FrameIdx
    size_t startKeyIdx = 0;
    for (auto it = KeyframeIndices_.rbegin(); it != KeyframeIndices_.rend(); ++it) {
        if (*it <= FrameIdx) {
            startKeyIdx = *it;
            break;
        }
    }

    const FVioReplayFrame& keyFrame = Frames_[startKeyIdx];
    for (const FVioReplayActorState& st : keyFrame.KeyframeActors) {
        OutState[st.ActorId] = st;
    }

    // Sequentially apply delta frames from startKeyIdx + 1 up to FrameIdx
    for (size_t i = startKeyIdx + 1; i <= FrameIdx; ++i) {
        const FVioReplayFrame& f = Frames_[i];
        if (f.bIsKeyframe) {
            OutState.clear();
            for (const FVioReplayActorState& st : f.KeyframeActors) {
                OutState[st.ActorId] = st;
            }
        } else {
            for (const ooo::Uuid7& deadId : f.DestroyedActorIds) {
                OutState.erase(deadId);
            }
            for (const FVioReplayActorState& st : f.SpawnedOrUpdatedActors) {
                OutState[st.ActorId] = st;
            }
        }
    }
}

void UVioReplayDriver::ApplyStateToWorld(UWorld* World,
                                         const std::unordered_map<ooo::Uuid7, FVioReplayActorState>& TargetState) {
    if (!World) return;

    // Remove playback actors that no longer exist at this timestamp
    for (auto it = PlaybackActorsByRecordedId_.begin(); it != PlaybackActorsByRecordedId_.end(); ) {
        if (TargetState.find(it->first) == TargetState.end()) {
            AActor* actor = it->second;
            if (actor) {
                actor->SetActorHiddenInGame(true);
                actor->MarkAsGarbage();
                const int32 wIdx = World->Actors.Find(actor);
                if (wIdx != INDEX_NONE) {
                    World->Actors.RemoveAt(wIdx);
                }
            }
            it = PlaybackActorsByRecordedId_.erase(it);
        } else {
            ++it;
        }
    }

    // Spawn or update all actors present in TargetState
    for (const auto& kv : TargetState) {
        const ooo::Uuid7& recId = kv.first;
        const FVioReplayActorState& st = kv.second;

        AActor* actor = nullptr;
        auto pIt = PlaybackActorsByRecordedId_.find(recId);
        if (pIt != PlaybackActorsByRecordedId_.end() && pIt->second && !pIt->second->IsGarbage()) {
            actor = pIt->second;
        } else {
            // Check if the world already holds the actor with this exact UUIDv7 (same-world playback)
            for (int32 i = 0; i < World->Actors.Num(); ++i) {
                if (World->Actors[i] && !World->Actors[i]->IsGarbage() && World->Actors[i]->ObjectId == recId) {
                    actor = World->Actors[i];
                    break;
                }
            }
            if (!actor) {
                UClass* cls = ooo::ClassRegistry::Get().FindClassByName(st.ClassName);
                if (!cls || !cls->IsChildOf(AActor::StaticClass())) {
                    cls = AActor::StaticClass();
                }
                actor = World->SpawnActorByClass(cls);
                if (actor && !actor->GetRootComponent()) {
                    USceneComponent* root = NewObject<USceneComponent>(actor);
                    actor->SetRootComponent(root);
                    World->RegisterSceneComponent(root);
                }
            }
            if (actor) {
                PlaybackActorsByRecordedId_[recId] = actor;
            }
        }

        if (actor) {
            actor->SetActorLocationAndRotation(st.Location, st.Rotation);
            actor->SetActorScale3D(st.Scale);
            actor->SetActorHiddenInGame(st.bHidden);
        }
    }
}

bool UVioReplayDriver::SeekToTime(UWorld* World, double TargetTimeSeconds) {
    if (!World || Frames_.empty()) return false;

    const double clampedTime = FMath::Clamp(TargetTimeSeconds, 0.0, GetDurationSeconds());
    PlaybackTimeSeconds_ = clampedTime;

    // Binary search for the latest frame with TimestampSeconds <= clampedTime
    size_t lo = 0;
    size_t hi = Frames_.size() - 1;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo + 1) / 2;
        if (Frames_[mid].TimestampSeconds <= clampedTime + 1e-9) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const size_t baseIdx = lo;

    std::unordered_map<ooo::Uuid7, FVioReplayActorState> state;
    ReconstructStateAtFrame(baseIdx, state);

    // Smoothly interpolate between baseIdx and baseIdx + 1 when strictly between frame timestamps
    if (baseIdx + 1 < Frames_.size()) {
        const double t0 = Frames_[baseIdx].TimestampSeconds;
        const double t1 = Frames_[baseIdx + 1].TimestampSeconds;
        const double span = t1 - t0;
        if (span > 1e-9 && clampedTime > t0 + 1e-9 && clampedTime < t1 - 1e-9) {
            const double alpha = FMath::Clamp((clampedTime - t0) / span, 0.0, 1.0);
            std::unordered_map<ooo::Uuid7, FVioReplayActorState> nextState = state;
            const FVioReplayFrame& nf = Frames_[baseIdx + 1];
            if (nf.bIsKeyframe) {
                nextState.clear();
                for (const auto& s : nf.KeyframeActors) nextState[s.ActorId] = s;
            } else {
                for (const auto& deadId : nf.DestroyedActorIds) nextState.erase(deadId);
                for (const auto& s : nf.SpawnedOrUpdatedActors) nextState[s.ActorId] = s;
            }

            for (auto& kv : state) {
                auto nIt = nextState.find(kv.first);
                if (nIt != nextState.end()) {
                    kv.second.Location = FMath::Lerp(kv.second.Location, nIt->second.Location, alpha);
                    kv.second.Scale = FMath::Lerp(kv.second.Scale, nIt->second.Scale, alpha);
                    const FQuat q0 = kv.second.Rotation.Quaternion();
                    const FQuat q1 = nIt->second.Rotation.Quaternion();
                    kv.second.Rotation = FQuat::Slerp(q0, q1, alpha).Rotator();
                }
            }
        }
    }

    ApplyStateToWorld(World, state);
    return true;
}

void UVioReplayDriver::TickPlayback(UWorld* World, float Dt) {
    if (!bIsPlaying_ || bIsPaused_ || !World || Frames_.empty()) return;
    const double nextTime = PlaybackTimeSeconds_ + static_cast<double>(Dt) * static_cast<double>(PlaybackSpeed_);
    SeekToTime(World, nextTime);
}

AActor* UVioReplayDriver::FindPlaybackActor(const ooo::Uuid7& RecordedActorId) const {
    auto it = PlaybackActorsByRecordedId_.find(RecordedActorId);
    return it != PlaybackActorsByRecordedId_.end() ? it->second : nullptr;
}

bool UVioReplayDriver::SaveToFile(const std::string& Path) {
    if (Path.empty()) return false;

    // 1. Serialize all frames into a compact raw binary stream
    FNetBitWriter bw;
    bw.WriteUInt32(static_cast<uint32_t>(Frames_.size()));
    for (const FVioReplayFrame& f : Frames_) {
        bw.WriteUuid(f.FrameId);
        bw.WriteUInt32(f.FrameIndex);
        bw.WriteDouble(f.TimestampSeconds);
        bw.WriteBool(f.bIsKeyframe);

        const auto& actorList = f.bIsKeyframe ? f.KeyframeActors : f.SpawnedOrUpdatedActors;
        bw.WriteUInt32(static_cast<uint32_t>(actorList.size()));
        for (const FVioReplayActorState& st : actorList) {
            bw.WriteUuid(st.ActorId);
            bw.WriteString(st.ClassName);
            bw.WriteVector(st.Location, 0.0);
            bw.WriteDouble(st.Rotation.Pitch);
            bw.WriteDouble(st.Rotation.Yaw);
            bw.WriteDouble(st.Rotation.Roll);
            bw.WriteVector(st.Scale, 0.0);
            bw.WriteBool(st.bHidden);
        }

        if (!f.bIsKeyframe) {
            bw.WriteUInt32(static_cast<uint32_t>(f.DestroyedActorIds.size()));
            for (const ooo::Uuid7& deadId : f.DestroyedActorIds) {
                bw.WriteUuid(deadId);
            }
        }
    }

    const std::vector<uint8_t>& raw = bw.GetBuffer();
    std::vector<uint8_t> compressed;
    if (!ooo::VioLZCompress(raw.data(), raw.size(), compressed)) {
        return false;
    }

    // 2. Compute 32-byte BLAKE3 integrity digest over metadata + uncompressed payload
    FBlake3 hasher;
    static const char kReplayMagic[4] = {'V', 'I', 'O', 'R'};
    const uint32_t version = 1u;
    const uint64_t rawSize = static_cast<uint64_t>(raw.size());
    const uint64_t compSize = static_cast<uint64_t>(compressed.size());

    hasher.Update(kReplayMagic, 4);
    hasher.Update(&version, sizeof(version));
    hasher.Update(RecordingId_.raw.bytes, 16);
    hasher.Update(&KeyframeIntervalSeconds_, sizeof(KeyframeIntervalSeconds_));
    hasher.Update(&rawSize, sizeof(rawSize));
    hasher.Update(&compSize, sizeof(compSize));
    if (!raw.empty()) {
        hasher.Update(raw.data(), raw.size());
    }
    const FBlake3Hash digest = hasher.Finalize();

    // 3. Write container file: Header (44 bytes) + BLAKE3 Digest (32 bytes) + VioLZ Payload
    std::vector<uint8_t> fileBytes;
    fileBytes.reserve(76u + compressed.size());
    fileBytes.insert(fileBytes.end(), kReplayMagic, kReplayMagic + 4);
    WriteLE32(fileBytes, version);
    fileBytes.insert(fileBytes.end(), RecordingId_.raw.bytes, RecordingId_.raw.bytes + 16);
    uint32_t kfBits = 0;
    std::memcpy(&kfBits, &KeyframeIntervalSeconds_, sizeof(uint32_t));
    WriteLE32(fileBytes, kfBits);
    WriteLE64(fileBytes, rawSize);
    WriteLE64(fileBytes, compSize);
    fileBytes.insert(fileBytes.end(), digest.Bytes, digest.Bytes + 32);
    fileBytes.insert(fileBytes.end(), compressed.begin(), compressed.end());

    std::ofstream ofs(Path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(fileBytes.data()), static_cast<std::streamsize>(fileBytes.size()));
    if (!ofs.good()) return false;

    LastFileDigest_ = digest;
    LastRawBytes_ = raw.size();
    LastCompressedBytes_ = compressed.size();
    return true;
}

bool UVioReplayDriver::LoadFromFile(const std::string& Path) {
    if (Path.empty()) return false;

    std::ifstream ifs(Path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const std::streamsize fileSize = ifs.tellg();
    if (fileSize < 76) return false;
    ifs.seekg(0, std::ios::beg);

    std::vector<uint8_t> fileBytes(static_cast<size_t>(fileSize));
    if (!ifs.read(reinterpret_cast<char*>(fileBytes.data()), fileSize)) return false;

    static const char kReplayMagic[4] = {'V', 'I', 'O', 'R'};
    if (std::memcmp(fileBytes.data(), kReplayMagic, 4) != 0) return false;

    const uint32_t version = ReadLE32(fileBytes.data() + 4);
    if (version != 1u) return false;

    ooo::Uuid7 recId;
    std::memcpy(recId.raw.bytes, fileBytes.data() + 8, 16);
    const uint32_t kfBits = ReadLE32(fileBytes.data() + 24);
    float kfInterval = 2.0f;
    std::memcpy(&kfInterval, &kfBits, sizeof(float));

    const uint64_t rawSize = ReadLE64(fileBytes.data() + 28);
    const uint64_t compSize = ReadLE64(fileBytes.data() + 36);
    if (76u + compSize != fileBytes.size()) return false;

    FBlake3Hash storedDigest;
    std::memcpy(storedDigest.Bytes, fileBytes.data() + 44, 32);

    std::vector<uint8_t> raw;
    if (!ooo::VioLZDecompress(fileBytes.data() + 76, static_cast<size_t>(compSize),
                                 static_cast<size_t>(rawSize), raw)) {
        return false;
    }

    // Verify 32-byte BLAKE3 integrity digest
    FBlake3 hasher;
    hasher.Update(kReplayMagic, 4);
    hasher.Update(&version, sizeof(version));
    hasher.Update(recId.raw.bytes, 16);
    hasher.Update(&kfInterval, sizeof(kfInterval));
    hasher.Update(&rawSize, sizeof(rawSize));
    hasher.Update(&compSize, sizeof(compSize));
    if (!raw.empty()) {
        hasher.Update(raw.data(), raw.size());
    }
    const FBlake3Hash computedDigest = hasher.Finalize();
    if (computedDigest != storedDigest) {
        return false;
    }

    // Deserialize frames into temporary buffers before committing
    FNetBitReader br(raw);
    const uint32_t frameCount = br.ReadUInt32();
    if (br.HasError() || frameCount > 1000000u) return false;

    std::vector<FVioReplayFrame> loadedFrames;
    std::vector<size_t> loadedKeyframes;
    loadedFrames.reserve(frameCount);

    for (uint32_t i = 0; i < frameCount; ++i) {
        FVioReplayFrame f;
        f.FrameId = br.ReadUuid();
        f.FrameIndex = br.ReadUInt32();
        f.TimestampSeconds = br.ReadDouble();
        f.bIsKeyframe = br.ReadBool();
        const uint32_t actorCount = br.ReadUInt32();
        if (br.HasError() || actorCount > 100000u) return false;

        auto& actorList = f.bIsKeyframe ? f.KeyframeActors : f.SpawnedOrUpdatedActors;
        actorList.reserve(actorCount);
        for (uint32_t a = 0; a < actorCount; ++a) {
            FVioReplayActorState st;
            st.ActorId = br.ReadUuid();
            st.ClassName = br.ReadString();
            st.Location = br.ReadVector(0.0);
            st.Rotation.Pitch = br.ReadDouble();
            st.Rotation.Yaw = br.ReadDouble();
            st.Rotation.Roll = br.ReadDouble();
            st.Scale = br.ReadVector(0.0);
            st.bHidden = br.ReadBool();
            if (br.HasError()) return false;
            actorList.push_back(std::move(st));
        }

        if (!f.bIsKeyframe) {
            const uint32_t deadCount = br.ReadUInt32();
            if (br.HasError() || deadCount > 100000u) return false;
            f.DestroyedActorIds.reserve(deadCount);
            for (uint32_t d = 0; d < deadCount; ++d) {
                f.DestroyedActorIds.push_back(br.ReadUuid());
                if (br.HasError()) return false;
            }
        } else {
            loadedKeyframes.push_back(loadedFrames.size());
        }

        loadedFrames.push_back(std::move(f));
    }

    RecordingId_ = recId;
    KeyframeIntervalSeconds_ = kfInterval;
    Frames_ = std::move(loadedFrames);
    KeyframeIndices_ = std::move(loadedKeyframes);
    LastFileDigest_ = computedDigest;
    LastRawBytes_ = raw.size();
    LastCompressedBytes_ = static_cast<size_t>(compSize);
    bIsRecording_ = false;
    bIsPlaying_ = false;
    bIsPaused_ = false;
    PlaybackTimeSeconds_ = 0.0;
    PlaybackActorsByRecordedId_.clear();
    return true;
}

FVioReplayVisualAssertionResult EvaluateReplayVisualAssertion(const uint8_t* actual_rgba,
                                                              const uint8_t* ref_rgba,
                                                              int width,
                                                              int height,
                                                              double min_ssim,
                                                              double max_frame_ms,
                                                              double actual_frame_ms,
                                                              double max_rss_mb,
                                                              double actual_rss_mb) {
    FVioReplayVisualAssertionResult res{};
    res.frame_ms = actual_frame_ms;
    res.rss_mb = actual_rss_mb;
    if (!actual_rgba || !ref_rgba || width <= 0 || height <= 0) {
        res.summary = "Invalid RGBA buffers or dimensions";
        return res;
    }
    ooo::FVioVisualDiffMetrics diff = ooo::ComputeImageVisualDiff(actual_rgba, ref_rgba, width, height);
    res.ssim = diff.ssim;
    res.psnr_db = diff.psnr_db;
    res.mae = diff.mae;
    const bool ssim_ok = (res.ssim >= min_ssim);
    const bool frame_ok = (max_frame_ms <= 0.0) || (actual_frame_ms <= max_frame_ms);
    const bool rss_ok = (max_rss_mb <= 0.0) || (actual_rss_mb <= max_rss_mb);
    res.passed = diff.valid && ssim_ok && frame_ok && rss_ok;

    char buf[256];
    std::snprintf(buf, sizeof(buf), "SSIM=%.4f(min=%.3f) PSNR=%.2fdB frame=%.2fms(max=%.1f) rss=%.1fMB(max=%.1f)",
                  res.ssim, min_ssim, res.psnr_db, actual_frame_ms, max_frame_ms, actual_rss_mb, max_rss_mb);
    res.summary = buf;
    return res;
}
