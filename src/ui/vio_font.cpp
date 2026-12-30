#include "ooovio/vio_font.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>

namespace ooovio {
namespace {

inline uint16_t ReadBE16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

inline int16_t ReadBES16(const uint8_t* p) {
    return static_cast<int16_t>(ReadBE16(p));
}

inline uint32_t ReadBE32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct Segment2D {
    Vec2 a;
    Vec2 b;
};

struct TableSlice {
    const uint8_t* ptr = nullptr;
    uint32_t len = 0;
};

static bool FindTtfTable(const uint8_t* data, size_t size, const char tag[4], TableSlice& out) {
    if (!data || size < 12) return false;
    uint32_t sfnt = ReadBE32(data);
    // Accept TrueType (0x00010000) or 'true' (0x74727565)
    if (sfnt != 0x00010000u && sfnt != 0x74727565u) return false;
    uint16_t num_tables = ReadBE16(data + 4);
    if (size < 12u + static_cast<size_t>(num_tables) * 16u) return false;

    for (uint16_t i = 0; i < num_tables; ++i) {
        const uint8_t* rec = data + 12u + static_cast<size_t>(i) * 16u;
        if (std::memcmp(rec, tag, 4) == 0) {
            uint32_t offset = ReadBE32(rec + 8);
            uint32_t length = ReadBE32(rec + 12);
            if (static_cast<size_t>(offset) + static_cast<size_t>(length) <= size) {
                out.ptr = data + offset;
                out.len = length;
                return true;
            }
        }
    }
    return false;
}

static uint16_t LookupCmapGlyphIndex(const TableSlice& cmap, uint32_t codepoint) {
    if (!cmap.ptr || cmap.len < 4) return 0;
    uint16_t num_sub = ReadBE16(cmap.ptr + 2);
    if (cmap.len < 4u + static_cast<size_t>(num_sub) * 8u) return 0;

    uint32_t chosen_off = 0;
    int best_prio = -1;
    for (uint16_t i = 0; i < num_sub; ++i) {
        const uint8_t* rec = cmap.ptr + 4u + static_cast<size_t>(i) * 8u;
        uint16_t pid = ReadBE16(rec);
        uint16_t eid = ReadBE16(rec + 2);
        uint32_t off = ReadBE32(rec + 4);
        if (off + 2u > cmap.len) continue;
        uint16_t fmt = ReadBE16(cmap.ptr + off);
        int prio = -1;
        if (fmt == 4 && pid == 3 && eid == 1) prio = 3;
        else if (fmt == 4 && pid == 0) prio = 2;
        else if (fmt == 12 && (pid == 3 || pid == 0)) prio = 4;
        else if (fmt == 0 && pid == 1) prio = 1;
        if (prio > best_prio) {
            best_prio = prio;
            chosen_off = off;
        }
    }
    if (best_prio < 0) return 0;

    const uint8_t* sub = cmap.ptr + chosen_off;
    uint32_t rem = cmap.len - chosen_off;
    uint16_t fmt = ReadBE16(sub);

    if (fmt == 0 && rem >= 262u && codepoint < 256u) {
        return sub[6u + codepoint];
    }
    if (fmt == 4 && rem >= 14u) {
        uint16_t seg_count_x2 = ReadBE16(sub + 6);
        uint16_t seg_count = seg_count_x2 / 2u;
        uint32_t end_off = 14u;
        uint32_t start_off = end_off + seg_count_x2 + 2u;
        uint32_t delta_off = start_off + seg_count_x2;
        uint32_t range_off = delta_off + seg_count_x2;
        if (range_off + seg_count_x2 > rem) return 0;

        for (uint16_t s = 0; s < seg_count; ++s) {
            uint16_t end_c = ReadBE16(sub + end_off + s * 2u);
            uint16_t start_c = ReadBE16(sub + start_off + s * 2u);
            if (codepoint >= start_c && codepoint <= end_c) {
                int16_t id_delta = ReadBES16(sub + delta_off + s * 2u);
                uint16_t id_range = ReadBE16(sub + range_off + s * 2u);
                if (id_range == 0) {
                    return static_cast<uint16_t>((static_cast<int32_t>(codepoint) + id_delta) & 0xFFFF);
                } else {
                    uint32_t ro_pos = range_off + s * 2u + id_range + (codepoint - start_c) * 2u;
                    if (ro_pos + 2u > rem) return 0;
                    uint16_t gid = ReadBE16(sub + ro_pos);
                    if (gid == 0) return 0;
                    return static_cast<uint16_t>((static_cast<int32_t>(gid) + id_delta) & 0xFFFF);
                }
            }
        }
    }
    if (fmt == 12 && rem >= 16u) {
        uint32_t num_groups = ReadBE32(sub + 12);
        if (16u + num_groups * 12u > rem) return 0;
        for (uint32_t g = 0; g < num_groups; ++g) {
            const uint8_t* gp = sub + 16u + g * 12u;
            uint32_t sc = ReadBE32(gp);
            uint32_t ec = ReadBE32(gp + 4);
            uint32_t sg = ReadBE32(gp + 8);
            if (codepoint >= sc && codepoint <= ec) {
                return static_cast<uint16_t>(sg + (codepoint - sc));
            }
        }
    }
    return 0;
}

static bool GetGlyphByteRange(const TableSlice& loca, const TableSlice& glyf,
                              int16_t index_to_loc_fmt, uint16_t gid,
                              uint32_t& out_off, uint32_t& out_len) {
    uint32_t o0 = 0, o1 = 0;
    if (index_to_loc_fmt == 0) {
        size_t pos = static_cast<size_t>(gid) * 2u;
        if (pos + 4u > loca.len) return false;
        o0 = static_cast<uint32_t>(ReadBE16(loca.ptr + pos)) * 2u;
        o1 = static_cast<uint32_t>(ReadBE16(loca.ptr + pos + 2u)) * 2u;
    } else {
        size_t pos = static_cast<size_t>(gid) * 4u;
        if (pos + 8u > loca.len) return false;
        o0 = ReadBE32(loca.ptr + pos);
        o1 = ReadBE32(loca.ptr + pos + 4u);
    }
    if (o1 <= o0 || o1 > glyf.len) return false;
    out_off = o0;
    out_len = o1 - o0;
    return true;
}

static void AppendQuadraticBezierSegments(Vec2 p0, Vec2 p1, Vec2 p2, std::vector<Segment2D>& out_segs) {
    constexpr int kSubdiv = 6;
    Vec2 prev = p0;
    for (int i = 1; i <= kSubdiv; ++i) {
        float t = static_cast<float>(i) / static_cast<float>(kSubdiv);
        float u = 1.0f - t;
        Vec2 cur{
            u * u * p0.x + 2.0f * u * t * p1.x + t * t * p2.x,
            u * u * p0.y + 2.0f * u * t * p1.y + t * t * p2.y
        };
        if (std::fabs(cur.x - prev.x) > 1e-4f || std::fabs(cur.y - prev.y) > 1e-4f) {
            out_segs.push_back({prev, cur});
            prev = cur;
        }
    }
}

static bool ExtractGlyphSegments(const TableSlice& loca, const TableSlice& glyf,
                                 int16_t index_to_loc_fmt, uint16_t gid,
                                 float m00, float m01, float m10, float m11, float tx, float ty,
                                 std::vector<Segment2D>& out_segs, int depth = 0) {
    if (depth > 4) return false;
    uint32_t off = 0, len = 0;
    if (!GetGlyphByteRange(loca, glyf, index_to_loc_fmt, gid, off, len) || len < 10u) {
        return false;
    }
    const uint8_t* g = glyf.ptr + off;
    int16_t num_contours = ReadBES16(g);

    auto xform = [&](float x, float y) -> Vec2 {
        return Vec2{m00 * x + m01 * y + tx, m10 * x + m11 * y + ty};
    };

    if (num_contours > 0) {
        size_t pos = 10u;
        if (pos + static_cast<size_t>(num_contours) * 2u + 2u > len) return false;
        std::vector<uint16_t> end_pts(static_cast<size_t>(num_contours));
        for (int16_t c = 0; c < num_contours; ++c) {
            end_pts[static_cast<size_t>(c)] = ReadBE16(g + pos);
            pos += 2u;
        }
        uint16_t num_pts = static_cast<uint16_t>(end_pts.back() + 1u);
        uint16_t instr_len = ReadBE16(g + pos);
        pos += 2u + instr_len;
        if (pos > len) return false;

        std::vector<uint8_t> flags;
        flags.reserve(num_pts);
        while (flags.size() < num_pts && pos < len) {
            uint8_t fl = g[pos++];
            flags.push_back(fl);
            if ((fl & 0x08u) && pos < len) {
                uint8_t rep = g[pos++];
                for (uint8_t r = 0; r < rep && flags.size() < num_pts; ++r) {
                    flags.push_back(fl);
                }
            }
        }
        if (flags.size() != num_pts) return false;

        std::vector<float> xs(num_pts, 0.0f);
        std::vector<float> ys(num_pts, 0.0f);
        int32_t cx = 0;
        for (uint16_t i = 0; i < num_pts; ++i) {
            uint8_t fl = flags[i];
            if (fl & 0x02u) {
                if (pos >= len) return false;
                int32_t dx = g[pos++];
                cx += (fl & 0x10u) ? dx : -dx;
            } else if (!(fl & 0x10u)) {
                if (pos + 2u > len) return false;
                cx += ReadBES16(g + pos);
                pos += 2u;
            }
            xs[i] = static_cast<float>(cx);
        }
        int32_t cy = 0;
        for (uint16_t i = 0; i < num_pts; ++i) {
            uint8_t fl = flags[i];
            if (fl & 0x04u) {
                if (pos >= len) return false;
                int32_t dy = g[pos++];
                cy += (fl & 0x20u) ? dy : -dy;
            } else if (!(fl & 0x20u)) {
                if (pos + 2u > len) return false;
                cy += ReadBES16(g + pos);
                pos += 2u;
            }
            ys[i] = static_cast<float>(cy);
        }

        uint16_t start_i = 0;
        for (int16_t c = 0; c < num_contours; ++c) {
            uint16_t end_i = end_pts[static_cast<size_t>(c)];
            if (end_i >= num_pts || end_i < start_i) break;
            uint16_t cnt = static_cast<uint16_t>(end_i - start_i + 1u);
            if (cnt < 2u) { start_i = static_cast<uint16_t>(end_i + 1u); continue; }

            auto ptAt = [&](uint16_t k) -> Vec2 {
                uint16_t idx = static_cast<uint16_t>(start_i + (k % cnt));
                return xform(xs[idx], ys[idx]);
            };
            auto onCurve = [&](uint16_t k) -> bool {
                uint16_t idx = static_cast<uint16_t>(start_i + (k % cnt));
                return (flags[idx] & 0x01u) != 0u;
            };

            // Find an on-curve start point or midpoint of two consecutive off-curve points
            Vec2 start_pt;
            uint16_t cursor = 0;
            if (onCurve(0)) {
                start_pt = ptAt(0);
                cursor = 1;
            } else if (onCurve(cnt - 1u)) {
                start_pt = ptAt(cnt - 1u);
                cursor = 0;
            } else {
                Vec2 p_last = ptAt(cnt - 1u);
                Vec2 p_zero = ptAt(0);
                start_pt = Vec2{(p_last.x + p_zero.x) * 0.5f, (p_last.y + p_zero.y) * 0.5f};
                cursor = 0;
            }

            Vec2 cur_on = start_pt;
            uint16_t steps = 0;
            while (steps < cnt) {
                uint16_t idx_k = static_cast<uint16_t>((cursor + steps) % cnt);
                Vec2 p = ptAt(idx_k);
                if (onCurve(idx_k)) {
                    if (std::fabs(p.x - cur_on.x) > 1e-4f || std::fabs(p.y - cur_on.y) > 1e-4f) {
                        out_segs.push_back({cur_on, p});
                    }
                    cur_on = p;
                    ++steps;
                } else {
                    uint16_t next_k = static_cast<uint16_t>((cursor + steps + 1u) % cnt);
                    Vec2 p_next = ptAt(next_k);
                    if (onCurve(next_k)) {
                        AppendQuadraticBezierSegments(cur_on, p, p_next, out_segs);
                        cur_on = p_next;
                        steps += 2u;
                    } else {
                        Vec2 mid{(p.x + p_next.x) * 0.5f, (p.y + p_next.y) * 0.5f};
                        AppendQuadraticBezierSegments(cur_on, p, mid, out_segs);
                        cur_on = mid;
                        ++steps;
                    }
                }
            }
            if (std::fabs(start_pt.x - cur_on.x) > 1e-4f || std::fabs(start_pt.y - cur_on.y) > 1e-4f) {
                out_segs.push_back({cur_on, start_pt});
            }
            start_i = static_cast<uint16_t>(end_i + 1u);
        }
        return !out_segs.empty();
    } else if (num_contours < 0) {
        // Compound glyph
        size_t pos = 10u;
        bool any = false;
        while (pos + 4u <= len) {
            uint16_t cflags = ReadBE16(g + pos);
            uint16_t sub_gid = ReadBE16(g + pos + 2u);
            pos += 4u;

            float dx = 0.0f, dy = 0.0f;
            if (cflags & 0x0001u) {
                if (pos + 4u > len) break;
                dx = static_cast<float>(ReadBES16(g + pos));
                dy = static_cast<float>(ReadBES16(g + pos + 2u));
                pos += 4u;
            } else {
                if (pos + 2u > len) break;
                dx = static_cast<float>(static_cast<int8_t>(g[pos]));
                dy = static_cast<float>(static_cast<int8_t>(g[pos + 1u]));
                pos += 2u;
            }
            if (!(cflags & 0x0002u)) {
                dx = 0.0f;
                dy = 0.0f;
            }

            float sm00 = 1.0f, sm01 = 0.0f, sm10 = 0.0f, sm11 = 1.0f;
            if (cflags & 0x0008u) {
                if (pos + 2u > len) break;
                float s = static_cast<float>(ReadBES16(g + pos)) / 16384.0f;
                sm00 = sm11 = s;
                pos += 2u;
            } else if (cflags & 0x0040u) {
                if (pos + 4u > len) break;
                sm00 = static_cast<float>(ReadBES16(g + pos)) / 16384.0f;
                sm11 = static_cast<float>(ReadBES16(g + pos + 2u)) / 16384.0f;
                pos += 4u;
            } else if (cflags & 0x0080u) {
                if (pos + 8u > len) break;
                sm00 = static_cast<float>(ReadBES16(g + pos)) / 16384.0f;
                sm01 = static_cast<float>(ReadBES16(g + pos + 2u)) / 16384.0f;
                sm10 = static_cast<float>(ReadBES16(g + pos + 4u)) / 16384.0f;
                sm11 = static_cast<float>(ReadBES16(g + pos + 6u)) / 16384.0f;
                pos += 8u;
            }

            float cm00 = m00 * sm00 + m01 * sm10;
            float cm01 = m00 * sm01 + m01 * sm11;
            float cm10 = m10 * sm00 + m11 * sm10;
            float cm11 = m10 * sm01 + m11 * sm11;
            float ctx = m00 * dx + m01 * dy + tx;
            float cty = m10 * dx + m11 * dy + ty;

            if (ExtractGlyphSegments(loca, glyf, index_to_loc_fmt, sub_gid,
                                     cm00, cm01, cm10, cm11, ctx, cty, out_segs, depth + 1)) {
                any = true;
            }
            if (!(cflags & 0x0020u)) break;
        }
        return any;
    }
    return false;
}

static inline float PointSegmentDistSq(float px, float py, const Segment2D& s) {
    float vx = s.b.x - s.a.x;
    float vy = s.b.y - s.a.y;
    float wx = px - s.a.x;
    float wy = py - s.a.y;
    float len2 = vx * vx + vy * vy;
    float t = (len2 > 1e-10f) ? std::clamp((wx * vx + wy * vy) / len2, 0.0f, 1.0f) : 0.0f;
    float dx = px - (s.a.x + t * vx);
    float dy = py - (s.a.y + t * vy);
    return dx * dx + dy * dy;
}

static bool IsPointInsideWinding(float px, float py, const std::vector<Segment2D>& segs) {
    int winding = 0;
    for (const auto& s : segs) {
        if (s.a.y <= py) {
            if (s.b.y > py) {
                float cross = (s.b.x - s.a.x) * (py - s.a.y) - (px - s.a.x) * (s.b.y - s.a.y);
                if (cross > 0.0f) ++winding;
            }
        } else {
            if (s.b.y <= py) {
                float cross = (s.b.x - s.a.x) * (py - s.a.y) - (px - s.a.x) * (s.b.y - s.a.y);
                if (cross < 0.0f) --winding;
            }
        }
    }
    return winding != 0;
}

static void RasterizeSegmentsToSdfCell(const std::vector<Segment2D>& segs,
                                       uint8_t* atlas_pixels, int atlas_w,
                                       int cell_x, int cell_y, int cell_size, float spread_px) {
    for (int py = 0; py < cell_size; ++py) {
        float fy = static_cast<float>(py) + 0.5f;
        uint8_t* row = atlas_pixels + static_cast<size_t>((cell_y + py) * atlas_w + cell_x);
        for (int px = 0; px < cell_size; ++px) {
            float fx = static_cast<float>(px) + 0.5f;
            float min_d2 = std::numeric_limits<float>::max();
            for (const auto& s : segs) {
                float d2 = PointSegmentDistSq(fx, fy, s);
                if (d2 < min_d2) min_d2 = d2;
            }
            float d = std::sqrt(min_d2);
            bool inside = IsPointInsideWinding(fx, fy, segs);
            float sd = inside ? d : -d;
            float norm = std::clamp(0.5f + sd / (2.0f * spread_px), 0.0f, 1.0f);
            row[px] = static_cast<uint8_t>(std::lrint(norm * 255.0f));
        }
    }
}

// Crisp high-res 8x8 glyph source table used by procedural vector SDF fallback
// (upscaled via exact Euclidean Distance Transform to smooth rounded vector SDF!)
static const uint8_t kFallbackGlyphBits[96][8] = {
    {0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00}, // ' '
    {0x18,0x18,0x18,0x18,0x18,0x00,0x18,0x00}, // !
    {0x6C,0x6C,0x24,0x00,0x00,0x00,0x00,0x00}, // "
    {0x24,0x7E,0x24,0x24,0x7E,0x24,0x00,0x00}, // #
    {0x18,0x3E,0x60,0x3C,0x06,0x7C,0x18,0x00}, // $
    {0x62,0x64,0x08,0x10,0x26,0x46,0x00,0x00}, // %
    {0x38,0x44,0x38,0x6A,0x44,0x3A,0x00,0x00}, // &
    {0x18,0x18,0x10,0x00,0x00,0x00,0x00,0x00}, // '
    {0x0C,0x18,0x30,0x30,0x30,0x18,0x0C,0x00}, // (
    {0x30,0x18,0x0C,0x0C,0x0C,0x18,0x30,0x00}, // )
    {0x00,0x24,0x18,0x7E,0x18,0x24,0x00,0x00}, // *
    {0x00,0x18,0x18,0x7E,0x18,0x18,0x00,0x00}, // +
    {0x00,0x00,0x00,0x00,0x18,0x18,0x30,0x00}, // ,
    {0x00,0x00,0x00,0x7E,0x00,0x00,0x00,0x00}, // -
    {0x00,0x00,0x00,0x00,0x00,0x18,0x18,0x00}, // .
    {0x02,0x04,0x08,0x10,0x20,0x40,0x00,0x00}, // /
    {0x3C,0x66,0x6E,0x76,0x66,0x66,0x3C,0x00}, // 0
    {0x18,0x38,0x18,0x18,0x18,0x18,0x7E,0x00}, // 1
    {0x3C,0x66,0x06,0x1C,0x30,0x60,0x7E,0x00}, // 2
    {0x3C,0x66,0x06,0x1C,0x06,0x66,0x3C,0x00}, // 3
    {0x0C,0x1C,0x3C,0x6C,0x7E,0x0C,0x0C,0x00}, // 4
    {0x7E,0x60,0x7C,0x06,0x06,0x66,0x3C,0x00}, // 5
    {0x3C,0x60,0x7C,0x66,0x66,0x66,0x3C,0x00}, // 6
    {0x7E,0x06,0x0C,0x18,0x30,0x30,0x30,0x00}, // 7
    {0x3C,0x66,0x66,0x3C,0x66,0x66,0x3C,0x00}, // 8
    {0x3C,0x66,0x66,0x3E,0x06,0x0C,0x38,0x00}, // 9
    {0x00,0x18,0x18,0x00,0x18,0x18,0x00,0x00}, // :
    {0x00,0x18,0x18,0x00,0x18,0x18,0x30,0x00}, // ;
    {0x0C,0x18,0x30,0x60,0x30,0x18,0x0C,0x00}, // <
    {0x00,0x00,0x7E,0x00,0x7E,0x00,0x00,0x00}, // =
    {0x30,0x18,0x0C,0x06,0x0C,0x18,0x30,0x00}, // >
    {0x3C,0x66,0x06,0x1C,0x18,0x00,0x18,0x00}, // ?
    {0x3C,0x66,0x6E,0x6E,0x60,0x62,0x3C,0x00}, // @
    {0x18,0x3C,0x66,0x66,0x7E,0x66,0x66,0x00}, // A
    {0x7C,0x66,0x66,0x7C,0x66,0x66,0x7C,0x00}, // B
    {0x3C,0x66,0x60,0x60,0x60,0x66,0x3C,0x00}, // C
    {0x78,0x6C,0x66,0x66,0x66,0x6C,0x78,0x00}, // D
    {0x7E,0x60,0x60,0x7C,0x60,0x60,0x7E,0x00}, // E
    {0x7E,0x60,0x60,0x7C,0x60,0x60,0x60,0x00}, // F
    {0x3C,0x66,0x60,0x6E,0x66,0x66,0x3E,0x00}, // G
    {0x66,0x66,0x66,0x7E,0x66,0x66,0x66,0x00}, // H
    {0x3C,0x18,0x18,0x18,0x18,0x18,0x3C,0x00}, // I
    {0x1E,0x0C,0x0C,0x0C,0x6C,0x6C,0x38,0x00}, // J
    {0x66,0x6C,0x78,0x70,0x78,0x6C,0x66,0x00}, // K
    {0x60,0x60,0x60,0x60,0x60,0x60,0x7E,0x00}, // L
    {0x63,0x77,0x7F,0x6B,0x63,0x63,0x63,0x00}, // M
    {0x66,0x76,0x7E,0x7E,0x6E,0x66,0x66,0x00}, // N
    {0x3C,0x66,0x66,0x66,0x66,0x66,0x3C,0x00}, // O
    {0x7C,0x66,0x66,0x7C,0x60,0x60,0x60,0x00}, // P
    {0x3C,0x66,0x66,0x66,0x6A,0x6C,0x36,0x00}, // Q
    {0x7C,0x66,0x66,0x7C,0x6C,0x66,0x66,0x00}, // R
    {0x3C,0x66,0x60,0x3C,0x06,0x66,0x3C,0x00}, // S
    {0x7E,0x18,0x18,0x18,0x18,0x18,0x18,0x00}, // T
    {0x66,0x66,0x66,0x66,0x66,0x66,0x3C,0x00}, // U
    {0x66,0x66,0x66,0x66,0x66,0x3C,0x18,0x00}, // V
    {0x63,0x63,0x63,0x6B,0x7F,0x77,0x63,0x00}, // W
    {0x66,0x66,0x3C,0x18,0x3C,0x66,0x66,0x00}, // X
    {0x66,0x66,0x66,0x3C,0x18,0x18,0x18,0x00}, // Y
    {0x7E,0x06,0x0C,0x18,0x30,0x60,0x7E,0x00}, // Z
    {0x3C,0x30,0x30,0x30,0x30,0x30,0x3C,0x00}, // [
    {0x40,0x20,0x10,0x08,0x04,0x02,0x00,0x00}, // backslash
    {0x3C,0x0C,0x0C,0x0C,0x0C,0x0C,0x3C,0x00}, // ]
    {0x18,0x3C,0x66,0x00,0x00,0x00,0x00,0x00}, // ^
    {0x00,0x00,0x00,0x00,0x00,0x00,0x7E,0x00}, // _
    {0x30,0x18,0x0C,0x00,0x00,0x00,0x00,0x00}, // `
    {0x00,0x00,0x3C,0x06,0x3E,0x66,0x3E,0x00}, // a
    {0x60,0x60,0x7C,0x66,0x66,0x66,0x7C,0x00}, // b
    {0x00,0x00,0x3C,0x60,0x60,0x60,0x3C,0x00}, // c
    {0x06,0x06,0x3E,0x66,0x66,0x66,0x3E,0x00}, // d
    {0x00,0x00,0x3C,0x66,0x7E,0x60,0x3C,0x00}, // e
    {0x1C,0x30,0x7C,0x30,0x30,0x30,0x30,0x00}, // f
    {0x00,0x00,0x3E,0x66,0x66,0x3E,0x06,0x3C}, // g
    {0x60,0x60,0x7C,0x66,0x66,0x66,0x66,0x00}, // h
    {0x18,0x00,0x38,0x18,0x18,0x18,0x3C,0x00}, // i
    {0x0C,0x00,0x1C,0x0C,0x0C,0x0C,0x6C,0x38}, // j
    {0x60,0x60,0x66,0x6C,0x78,0x6C,0x66,0x00}, // k
    {0x38,0x18,0x18,0x18,0x18,0x18,0x3C,0x00}, // l
    {0x00,0x00,0x76,0x7F,0x6B,0x63,0x63,0x00}, // m
    {0x00,0x00,0x7C,0x66,0x66,0x66,0x66,0x00}, // n
    {0x00,0x00,0x3C,0x66,0x66,0x66,0x3C,0x00}, // o
    {0x00,0x00,0x7C,0x66,0x66,0x7C,0x60,0x60}, // p
    {0x00,0x00,0x3E,0x66,0x66,0x3E,0x06,0x06}, // q
    {0x00,0x00,0x7C,0x66,0x60,0x60,0x60,0x00}, // r
    {0x00,0x00,0x3E,0x60,0x3C,0x06,0x7C,0x00}, // s
    {0x30,0x30,0x7C,0x30,0x30,0x30,0x1C,0x00}, // t
    {0x00,0x00,0x66,0x66,0x66,0x66,0x3E,0x00}, // u
    {0x00,0x00,0x66,0x66,0x66,0x3C,0x18,0x00}, // v
    {0x00,0x00,0x63,0x63,0x6B,0x7F,0x36,0x00}, // w
    {0x00,0x00,0x66,0x3C,0x18,0x3C,0x66,0x00}, // x
    {0x00,0x00,0x66,0x66,0x66,0x3E,0x06,0x3C}, // y
    {0x00,0x00,0x7E,0x0C,0x18,0x30,0x7E,0x00}, // z
    {0x0E,0x18,0x18,0x70,0x18,0x18,0x0E,0x00}, // {
    {0x18,0x18,0x18,0x18,0x18,0x18,0x18,0x00}, // |
    {0x70,0x18,0x18,0x0E,0x18,0x18,0x70,0x00}, // }
    {0x32,0x4C,0x00,0x00,0x00,0x00,0x00,0x00}, // ~
    {0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x7E,0x00}, // block
};

// Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher)
static void Edt1D(const float* f, int n, float* d, int* v, float* z) {
    int k = 0;
    v[0] = 0;
    z[0] = -1e20f;
    z[1] = 1e20f;
    for (int q = 1; q < n; ++q) {
        float s = ((f[q] + static_cast<float>(q * q)) - (f[v[k]] + static_cast<float>(v[k] * v[k]))) /
                  static_cast<float>(2 * q - 2 * v[k]);
        while (s <= z[k]) {
            --k;
            s = ((f[q] + static_cast<float>(q * q)) - (f[v[k]] + static_cast<float>(v[k] * v[k]))) /
                static_cast<float>(2 * q - 2 * v[k]);
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = 1e20f;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < static_cast<float>(q)) ++k;
        float diff = static_cast<float>(q - v[k]);
        d[q] = diff * diff + f[v[k]];
    }
}

static void ComputeEdt2D(std::vector<float>& grid, int w, int h) {
    std::vector<float> tmp(static_cast<size_t>(w * h));
    std::vector<float> f(static_cast<size_t>(std::max(w, h)));
    std::vector<float> d(static_cast<size_t>(std::max(w, h)));
    std::vector<int> v(static_cast<size_t>(std::max(w, h)));
    std::vector<float> z(static_cast<size_t>(std::max(w, h) + 1));

    for (int x = 0; x < w; ++x) {
        for (int y = 0; y < h; ++y) f[static_cast<size_t>(y)] = grid[static_cast<size_t>(y * w + x)];
        Edt1D(f.data(), h, d.data(), v.data(), z.data());
        for (int y = 0; y < h; ++y) tmp[static_cast<size_t>(y * w + x)] = d[static_cast<size_t>(y)];
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) f[static_cast<size_t>(x)] = tmp[static_cast<size_t>(y * w + x)];
        Edt1D(f.data(), w, d.data(), v.data(), z.data());
        for (int x = 0; x < w; ++x) grid[static_cast<size_t>(y * w + x)] = std::sqrt(d[static_cast<size_t>(x)]);
    }
}

} // namespace

FVioFontAtlas::FVioFontAtlas() : atlas_id_(Uuid7::New()) {
    pixels_.assign(static_cast<size_t>(kAtlasWidth * kAtlasHeight), 0u);
    BuildProceduralVectorAtlas();
}

FVioFontAtlas& FVioFontAtlas::GetDefault() {
    static FVioFontAtlas inst;
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
#if defined(__APPLE__)
        const char* candidates[] = {
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Supplemental/Verdana.ttf",
            "/System/Library/Fonts/SFNSMono.ttf",
        };
        for (const char* path : candidates) {
            if (inst.LoadTrueTypeFile(path)) return;
        }
#endif
        inst.BuildProceduralVectorAtlas();
    });
    return inst;
}

bool FVioFontAtlas::LoadTrueTypeFile(const std::string& file_path) {
    std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    if (sz < 64 || sz > 64 * 1024 * 1024) return false;
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) return false;
    if (!LoadTrueTypeBytes(buf.data(), buf.size())) return false;
    source_name_ = file_path;
    return true;
}

bool FVioFontAtlas::LoadTrueTypeBytes(const uint8_t* data, size_t size) {
    TableSlice head{}, maxp{}, cmap{}, loca{}, glyf{}, hhea{}, hmtx{};
    if (!FindTtfTable(data, size, "head", head) || head.len < 54u) return false;
    if (!FindTtfTable(data, size, "maxp", maxp) || maxp.len < 6u) return false;
    if (!FindTtfTable(data, size, "cmap", cmap)) return false;
    if (!FindTtfTable(data, size, "loca", loca)) return false;
    if (!FindTtfTable(data, size, "glyf", glyf)) return false;
    if (!FindTtfTable(data, size, "hhea", hhea) || hhea.len < 36u) return false;
    if (!FindTtfTable(data, size, "hmtx", hmtx)) return false;

    uint16_t units_per_em = ReadBE16(head.ptr + 18);
    int16_t index_to_loc_fmt = ReadBES16(head.ptr + 50);
    if (units_per_em == 0) return false;

    int16_t ascent = ReadBES16(hhea.ptr + 4);
    int16_t descent = ReadBES16(hhea.ptr + 6);
    uint16_t num_hmetrics = ReadBE16(hhea.ptr + 34);
    float font_span = static_cast<float>(std::max<int32_t>(units_per_em, static_cast<int32_t>(ascent) - static_cast<int32_t>(descent)));
    if (font_span < 1.0f) font_span = static_cast<float>(units_per_em);

    const float pad = 7.0f;
    const float usable = static_cast<float>(kCellSize) - 2.0f * pad;
    const float scale = usable / font_span;
    const float baseline_y = pad + static_cast<float>(ascent) * scale;

    std::vector<uint8_t> new_pixels(static_cast<size_t>(kAtlasWidth * kAtlasHeight), 0u);
    FVioGlyphMetrics new_glyphs[kGlyphCount];
    int rendered_count = 0;

    for (int i = 0; i < kGlyphCount; ++i) {
        uint32_t cp = static_cast<uint32_t>(32 + i);
        int col = i % kCols;
        int row = i / kCols;
        int cell_x = col * kCellSize;
        int cell_y = row * kCellSize;

        FVioGlyphMetrics& gm = new_glyphs[i];
        gm.u0 = static_cast<float>(cell_x) / static_cast<float>(kAtlasWidth);
        gm.v0 = static_cast<float>(cell_y) / static_cast<float>(kAtlasHeight);
        gm.u1 = static_cast<float>(cell_x + kCellSize) / static_cast<float>(kAtlasWidth);
        gm.v1 = static_cast<float>(cell_y + kCellSize) / static_cast<float>(kAtlasHeight);
        gm.advance_ratio = 0.56f;
        gm.has_outline = false;

        uint16_t gid = LookupCmapGlyphIndex(cmap, cp);
        if (num_hmetrics > 0) {
            uint16_t hidx = std::min<uint16_t>(gid, static_cast<uint16_t>(num_hmetrics - 1u));
            if (static_cast<size_t>(hidx) * 4u + 2u <= hmtx.len) {
                uint16_t adv = ReadBE16(hmtx.ptr + static_cast<size_t>(hidx) * 4u);
                gm.advance_ratio = std::clamp((static_cast<float>(adv) * scale) / static_cast<float>(kCellSize), 0.14f, 0.95f);
            }
        }

        if (cp == 32u || gid == 0u) continue;

        std::vector<Segment2D> raw_segs;
        if (!ExtractGlyphSegments(loca, glyf, index_to_loc_fmt, gid,
                                  1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, raw_segs)) {
            continue;
        }

        float min_x = std::numeric_limits<float>::max();
        float max_x = std::numeric_limits<float>::lowest();
        for (const auto& s : raw_segs) {
            min_x = std::min(min_x, std::min(s.a.x, s.b.x));
            max_x = std::max(max_x, std::max(s.a.x, s.b.x));
        }
        float offset_x = pad;
        if (min_x * scale + offset_x < 5.0f) offset_x = 5.0f - min_x * scale;
        if (max_x * scale + offset_x > static_cast<float>(kCellSize) - 5.0f) {
            offset_x = (static_cast<float>(kCellSize) - 5.0f) - max_x * scale;
        }

        std::vector<Segment2D> cell_segs;
        cell_segs.reserve(raw_segs.size());
        for (const auto& s : raw_segs) {
            // Flip Y (TTF is Y-up; atlas is Y-down)
            cell_segs.push_back({
                Vec2{s.a.x * scale + offset_x, baseline_y - s.a.y * scale},
                Vec2{s.b.x * scale + offset_x, baseline_y - s.b.y * scale}
            });
        }

        RasterizeSegmentsToSdfCell(cell_segs, new_pixels.data(), kAtlasWidth,
                                   cell_x, cell_y, kCellSize, kSdfSpreadPx);
        gm.has_outline = true;
        ++rendered_count;
    }

    if (rendered_count < 26) return false;

    pixels_ = std::move(new_pixels);
    for (int i = 0; i < kGlyphCount; ++i) glyphs_[i] = new_glyphs[i];
    ttf_loaded_ = true;
    source_name_ = "TrueTypeMemory";
    ++revision_;
    return true;
}

void FVioFontAtlas::BuildProceduralVectorAtlas() {
    pixels_.assign(static_cast<size_t>(kAtlasWidth * kAtlasHeight), 0u);
    constexpr int S = kCellSize;
    std::vector<float> inside_grid(static_cast<size_t>(S * S));
    std::vector<float> outside_grid(static_cast<size_t>(S * S));

    for (int i = 0; i < kGlyphCount; ++i) {
        int col = i % kCols;
        int row = i / kCols;
        int cell_x = col * S;
        int cell_y = row * S;

        FVioGlyphMetrics& gm = glyphs_[i];
        gm.u0 = static_cast<float>(cell_x) / static_cast<float>(kAtlasWidth);
        gm.v0 = static_cast<float>(cell_y) / static_cast<float>(kAtlasHeight);
        gm.u1 = static_cast<float>(cell_x + S) / static_cast<float>(kAtlasWidth);
        gm.v1 = static_cast<float>(cell_y + S) / static_cast<float>(kAtlasHeight);
        gm.advance_ratio = 0.62f;
        gm.has_outline = (i != 0);

        if (i == 0) continue;

        // Smooth bilinear-filtered mask at 64x64 from 8x8 control grid, thresholded at 0.42
        // to produce clean rounded strokes before exact 2D Euclidean Distance Transform.
        const float pad = 10.0f;
        const float span = static_cast<float>(S) - 2.0f * pad;
        auto sampleBit = [&](int gx, int gy) -> float {
            if (gx < 0 || gx >= 8 || gy < 0 || gy >= 8) return 0.0f;
            return (kFallbackGlyphBits[i][gy] & (0x80u >> gx)) ? 1.0f : 0.0f;
        };

        for (int py = 0; py < S; ++py) {
            float gy = (static_cast<float>(py) + 0.5f - pad) / span * 8.0f - 0.5f;
            int y0 = static_cast<int>(std::floor(gy));
            float fy = gy - static_cast<float>(y0);
            for (int px = 0; px < S; ++px) {
                float gx = (static_cast<float>(px) + 0.5f - pad) / span * 8.0f - 0.5f;
                int x0 = static_cast<int>(std::floor(gx));
                float fx = gx - static_cast<float>(x0);

                float v00 = sampleBit(x0, y0);
                float v10 = sampleBit(x0 + 1, y0);
                float v01 = sampleBit(x0, y0 + 1);
                float v11 = sampleBit(x0 + 1, y0 + 1);
                float val = (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) +
                            (v01 * (1.0f - fx) + v11 * fx) * fy;
                bool is_in = (val >= 0.42f);
                size_t idx = static_cast<size_t>(py * S + px);
                outside_grid[idx] = is_in ? 0.0f : 1e12f;
                inside_grid[idx] = is_in ? 1e12f : 0.0f;
            }
        }

        ComputeEdt2D(outside_grid, S, S);
        ComputeEdt2D(inside_grid, S, S);

        for (int py = 0; py < S; ++py) {
            uint8_t* dst_row = pixels_.data() + static_cast<size_t>((cell_y + py) * kAtlasWidth + cell_x);
            for (int px = 0; px < S; ++px) {
                size_t idx = static_cast<size_t>(py * S + px);
                float sd = inside_grid[idx] - outside_grid[idx];
                float norm = std::clamp(0.5f + sd / (2.0f * kSdfSpreadPx), 0.0f, 1.0f);
                dst_row[px] = static_cast<uint8_t>(std::lrint(norm * 255.0f));
            }
        }
    }

    ttf_loaded_ = false;
    source_name_ = "ProceduralVectorSDF";
    ++revision_;
}

FVioGlyphMetrics FVioFontAtlas::GetGlyph(int ascii_code) const {
    if (ascii_code < 32 || ascii_code > 127) ascii_code = 32;
    return glyphs_[ascii_code - 32];
}

void FVioFontAtlas::GetGlyphUV(int ascii_code, float& u0, float& v0, float& u1, float& v1) const {
    const FVioGlyphMetrics g = GetGlyph(ascii_code);
    u0 = g.u0;
    v0 = g.v0;
    u1 = g.u1;
    v1 = g.v1;
}

float FVioFontAtlas::MeasureTextWidth(const std::string& text, float glyph_height_px) const {
    float total = 0.0f;
    for (char ch : text) {
        total += GetGlyph(static_cast<unsigned char>(ch)).advance_ratio * glyph_height_px;
    }
    return total;
}

} // namespace ooovio
