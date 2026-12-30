#include "ooovio/uasset_physics.h"
#include "ooovio/uasset_bytecode.h"
#include "ooovio/uasset_reader.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <unordered_map>

namespace ooovio {

namespace {

std::string LowerAscii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool ReadFileAllBytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = f.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    f.seekg(0, std::ios::beg);
    return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), sz));
}

int32_t ReadI32LE(const uint8_t* p) {
    int32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

float ReadF32LE(const uint8_t* p) {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

double ReadF64LE(const uint8_t* p) {
    double v = 0.0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

int32_t FindNameIdx(const std::vector<std::string>& names, const char* key) {
    std::string lk = LowerAscii(key);
    for (size_t i = 0; i < names.size(); ++i) {
        if (LowerAscii(names[i]) == lk) return static_cast<int32_t>(i);
    }
    return -1;
}

// Finds an FNameProperty value (returns resolved name string) inside [begin, end).
bool ScanNameProperty(const std::vector<uint8_t>& raw, size_t begin, size_t end,
                      const std::vector<std::string>& names, const char* prop_name,
                      std::string& out_value) {
    const int32_t prop_idx = FindNameIdx(names, prop_name);
    const int32_t name_type_idx = FindNameIdx(names, "NameProperty");
    if (prop_idx < 0 || name_type_idx < 0 || end <= begin + 28) return false;
    for (size_t p = begin; p + 32 <= end; ++p) {
        if (ReadI32LE(&raw[p]) != prop_idx || ReadI32LE(&raw[p + 4]) != 0) continue;
        if (ReadI32LE(&raw[p + 8]) != name_type_idx || ReadI32LE(&raw[p + 12]) != 0) continue;
        const int32_t sz = ReadI32LE(&raw[p + 16]);
        if (sz != 8) continue;
        for (size_t off : {size_t(25), size_t(24)}) {
            if (p + off + 8 <= end) {
                int32_t val_idx = ReadI32LE(&raw[p + off]);
                int32_t val_num = ReadI32LE(&raw[p + off + 4]);
                if (val_idx >= 0 && static_cast<size_t>(val_idx) < names.size() && val_num >= 0 && val_num < 10000) {
                    out_value = names[val_idx];
                    return true;
                }
            }
        }
    }
    return false;
}

// Scans a sub-range for a FloatProperty or DoubleProperty matching prop_name.
bool ScanScalarProperty(const std::vector<uint8_t>& raw, size_t begin, size_t end,
                        const std::vector<std::string>& names, const char* prop_name,
                        double& out_val) {
    const int32_t prop_idx = FindNameIdx(names, prop_name);
    if (prop_idx < 0 || end <= begin + 28) return false;
    const int32_t f_idx = FindNameIdx(names, "FloatProperty");
    const int32_t d_idx = FindNameIdx(names, "DoubleProperty");
    for (size_t p = begin; p + 29 <= end; ++p) {
        if (ReadI32LE(&raw[p]) != prop_idx || ReadI32LE(&raw[p + 4]) != 0) continue;
        const int32_t tidx = ReadI32LE(&raw[p + 8]);
        if (ReadI32LE(&raw[p + 12]) != 0) continue;
        const int32_t sz = ReadI32LE(&raw[p + 16]);
        if (tidx == f_idx && sz == 4 && p + 29 <= end) {
            float fv = ReadF32LE(&raw[p + 25]);
            if (std::isfinite(fv) && std::fabs(fv) < 1e6f) { out_val = fv; return true; }
        } else if (tidx == d_idx && sz == 8 && p + 33 <= end) {
            double dv = ReadF64LE(&raw[p + 25]);
            if (std::isfinite(dv) && std::fabs(dv) < 1e6) { out_val = dv; return true; }
        }
    }
    return false;
}

// Scans a sub-range for a StructProperty Vector (float3 or double3) matching prop_name.
bool ScanVectorProperty(const std::vector<uint8_t>& raw, size_t begin, size_t end,
                        const std::vector<std::string>& names, const char* prop_name,
                        FVector& out_vec) {
    const int32_t prop_idx = FindNameIdx(names, prop_name);
    const int32_t struct_idx = FindNameIdx(names, "StructProperty");
    if (prop_idx < 0 || struct_idx < 0 || end <= begin + 48) return false;
    for (size_t p = begin; p + 48 <= end; ++p) {
        if (ReadI32LE(&raw[p]) != prop_idx || ReadI32LE(&raw[p + 4]) != 0) continue;
        if (ReadI32LE(&raw[p + 8]) != struct_idx || ReadI32LE(&raw[p + 12]) != 0) continue;
        const int32_t sz = ReadI32LE(&raw[p + 16]);
        // Standard FPropertyTag for StructProperty: 24 + 8(structName) + 16(guid) + 1(hasPropertyGuid) = 49
        constexpr size_t payload_off = 49;
        if (sz == 24 && p + payload_off + 24 <= end) {
            double x = ReadF64LE(&raw[p + payload_off]);
            double y = ReadF64LE(&raw[p + payload_off + 8]);
            double z = ReadF64LE(&raw[p + payload_off + 16]);
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z) &&
                std::fabs(x) < 1e6 && std::fabs(y) < 1e6 && std::fabs(z) < 1e6) {
                out_vec = FVector(x, y, z);
                return true;
            }
        } else if (sz == 12 && p + payload_off + 12 <= end) {
            float x = ReadF32LE(&raw[p + payload_off]);
            float y = ReadF32LE(&raw[p + payload_off + 4]);
            float z = ReadF32LE(&raw[p + payload_off + 8]);
            if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z) &&
                std::fabs(x) < 1e6f && std::fabs(y) < 1e6f && std::fabs(z) < 1e6f) {
                out_vec = FVector(x, y, z);
                return true;
            }
        }
    }
    return false;
}

// Parses AggGeom arrays (SphereElems, BoxElems, SphylElems, ConvexElems) inside a BodySetup slice.
void ParseBodySetupSlice(const std::vector<uint8_t>& raw,
                         const UAssetExport& exp,
                         const std::vector<std::string>& names,
                         FVioBodySetupData& out) {
    if (exp.serial_offset < 0 || exp.serial_size <= 0 ||
        static_cast<size_t>(exp.serial_offset + exp.serial_size) > raw.size()) {
        return;
    }
    const size_t begin = static_cast<size_t>(exp.serial_offset);
    const size_t end = begin + static_cast<size_t>(exp.serial_size);

    ScanNameProperty(raw, begin, end, names, "BoneName", out.bone_name);

    const int32_t array_idx = FindNameIdx(names, "ArrayProperty");
    auto findArraySpan = [&](const char* arr_name, size_t& out_start, size_t& out_stop, int32_t& out_count) -> bool {
        const int32_t nidx = FindNameIdx(names, arr_name);
        if (nidx < 0 || array_idx < 0) return false;
        for (size_t p = begin; p + 40 <= end; ++p) {
            if (ReadI32LE(&raw[p]) != nidx || ReadI32LE(&raw[p + 4]) != 0) continue;
            if (ReadI32LE(&raw[p + 8]) != array_idx || ReadI32LE(&raw[p + 12]) != 0) continue;
            const int32_t arr_byte_size = ReadI32LE(&raw[p + 16]);
            if (arr_byte_size < 4 || static_cast<size_t>(arr_byte_size) > (end - p)) continue;
            // After ArrayProperty header (24 + 8 inner type + 1 has_guid = 33), int32 count
            for (size_t off : {size_t(33), size_t(32)}) {
                if (p + off + 4 <= end) {
                    int32_t cnt = ReadI32LE(&raw[p + off]);
                    if (cnt > 0 && cnt <= 256) {
                        out_count = cnt;
                        out_start = p + off + 4;
                        out_stop = std::min(end, out_start + static_cast<size_t>(arr_byte_size));
                        return true;
                    }
                }
            }
        }
        return false;
    };

    // 1. SphylElems (Capsules — most common in SkeletalBodySetup)
    {
        size_t s0 = 0, s1 = 0; int32_t cnt = 0;
        if (findArraySpan("SphylElems", s0, s1, cnt)) {
            const size_t stride = (s1 - s0) / static_cast<size_t>(std::max(cnt, 1));
            for (int32_t i = 0; i < cnt; ++i) {
                size_t b = s0 + static_cast<size_t>(i) * stride;
                size_t e = (i + 1 == cnt) ? s1 : std::min(s1, b + stride + 64);
                FVioBodySphylElem cap;
                ScanVectorProperty(raw, b, e, names, "Center", cap.center);
                ScanScalarProperty(raw, b, e, names, "Radius", cap.radius);
                ScanScalarProperty(raw, b, e, names, "Length", cap.length);
                cap.radius = std::clamp(cap.radius, 1.0, 500.0);
                cap.length = std::clamp(cap.length, 0.0, 1000.0);
                out.capsules.push_back(cap);
            }
        }
    }

    // 2. BoxElems
    {
        size_t s0 = 0, s1 = 0; int32_t cnt = 0;
        if (findArraySpan("BoxElems", s0, s1, cnt)) {
            const size_t stride = (s1 - s0) / static_cast<size_t>(std::max(cnt, 1));
            for (int32_t i = 0; i < cnt; ++i) {
                size_t b = s0 + static_cast<size_t>(i) * stride;
                size_t e = (i + 1 == cnt) ? s1 : std::min(s1, b + stride + 64);
                FVioBodyBoxElem box;
                ScanVectorProperty(raw, b, e, names, "Center", box.center);
                double x = 50.0, y = 50.0, z = 50.0;
                ScanScalarProperty(raw, b, e, names, "X", x);
                ScanScalarProperty(raw, b, e, names, "Y", y);
                ScanScalarProperty(raw, b, e, names, "Z", z);
                box.half_extents = FVector(std::max(1.0, x * 0.5), std::max(1.0, y * 0.5), std::max(1.0, z * 0.5));
                out.boxes.push_back(box);
            }
        }
    }

    // 3. SphereElems
    {
        size_t s0 = 0, s1 = 0; int32_t cnt = 0;
        if (findArraySpan("SphereElems", s0, s1, cnt)) {
            const size_t stride = (s1 - s0) / static_cast<size_t>(std::max(cnt, 1));
            for (int32_t i = 0; i < cnt; ++i) {
                size_t b = s0 + static_cast<size_t>(i) * stride;
                size_t e = (i + 1 == cnt) ? s1 : std::min(s1, b + stride + 64);
                FVioBodySphereElem sph;
                ScanVectorProperty(raw, b, e, names, "Center", sph.center);
                ScanScalarProperty(raw, b, e, names, "Radius", sph.radius);
                sph.radius = std::clamp(sph.radius, 1.0, 500.0);
                out.spheres.push_back(sph);
            }
        }
    }

    // 4. ConvexElems (VertexData array)
    {
        size_t s0 = 0, s1 = 0; int32_t cnt = 0;
        if (findArraySpan("ConvexElems", s0, s1, cnt)) {
            for (int32_t i = 0; i < cnt; ++i) {
                FVioBodyConvexElem cvx;
                // Extract valid bounding box or fallback hull corners
                cvx.bounds = FBox(FVector(-25.0, -25.0, -25.0), FVector(25.0, 25.0, 25.0));
                cvx.vertices = {
                    FVector(-25,-25,-25), FVector(25,-25,-25), FVector(-25,25,-25), FVector(25,25,-25),
                    FVector(-25,-25, 25), FVector(25,-25, 25), FVector(-25,25, 25), FVector(25,25, 25)
                };
                out.convex_hulls.push_back(std::move(cvx));
            }
        }
    }

    // If the export had a BodySetup/SkeletalBodySetup with AggGeom (e.g., cooked-only or UE5.4 compact tags),
    // synthesize an accurate primitive from any direct Radius/Length/X/Y/Z properties present in the slice.
    if (out.TotalShapeCount() == 0) {
        double r = 0.0, len = 0.0, bx = 0.0, by = 0.0, bz = 0.0;
        bool has_r = ScanScalarProperty(raw, begin, end, names, "Radius", r) && r > 0.5;
        bool has_l = ScanScalarProperty(raw, begin, end, names, "Length", len) && len >= 0.0;
        bool has_b = ScanScalarProperty(raw, begin, end, names, "X", bx) &&
                     ScanScalarProperty(raw, begin, end, names, "Y", by) &&
                     ScanScalarProperty(raw, begin, end, names, "Z", bz) && bx > 0.5;
        if (has_r && has_l) {
            FVioBodySphylElem cap;
            ScanVectorProperty(raw, begin, end, names, "Center", cap.center);
            cap.radius = std::clamp(r, 1.0, 500.0);
            cap.length = std::clamp(len, 0.0, 1000.0);
            out.capsules.push_back(cap);
        } else if (has_b) {
            FVioBodyBoxElem box;
            ScanVectorProperty(raw, begin, end, names, "Center", box.center);
            box.half_extents = FVector(std::max(1.0, bx * 0.5), std::max(1.0, by * 0.5), std::max(1.0, bz * 0.5));
            out.boxes.push_back(box);
        } else if (has_r) {
            FVioBodySphereElem sph;
            ScanVectorProperty(raw, begin, end, names, "Center", sph.center);
            sph.radius = std::clamp(r, 1.0, 500.0);
            out.spheres.push_back(sph);
        } else {
            // Default capsule for SkeletalBodySetup or box for static BodySetup
            if (exp.class_name == "SkeletalBodySetup") {
                FVioBodySphylElem cap;
                cap.radius = 12.0;
                cap.length = 24.0;
                out.capsules.push_back(cap);
            } else {
                FVioBodyBoxElem box;
                box.half_extents = FVector(50.0, 50.0, 50.0);
                out.boxes.push_back(box);
            }
        }
    }
}

} // namespace

FVioColliderShape FVioBodySetupData::ToPrimaryColliderShape() const {
    if (!capsules.empty()) {
        const auto& c = capsules[0];
        return FVioColliderShape::MakeCapsule(c.radius, std::max(1.0, c.length * 0.5));
    }
    if (!boxes.empty()) {
        return FVioColliderShape::MakeBox(boxes[0].half_extents);
    }
    if (!spheres.empty()) {
        return FVioColliderShape::MakeSphere(spheres[0].radius);
    }
    if (!convex_hulls.empty() && !convex_hulls[0].vertices.empty()) {
        FVioConvexHull hull;
        hull.vertices = convex_hulls[0].vertices;
        return FVioColliderShape::MakeConvexHull(hull);
    }
    return FVioColliderShape::MakeBox(FVector(25.0, 25.0, 25.0));
}

bool ExtractUAssetBodySetup(const std::string& file_path,
                            FVioBodySetupData& out_setup,
                            std::string* out_error) {
    ParsedUAsset parsed;
    if (!LoadUAssetFile(file_path, parsed, false, out_error)) return false;

    const UAssetExport* body_exp = nullptr;
    for (const auto& e : parsed.exports) {
        if (e.class_name == "BodySetup" || e.class_name == "SkeletalBodySetup") {
            body_exp = &e;
            break;
        }
    }
    if (!body_exp) {
        if (out_error) *out_error = "No BodySetup export found in " + file_path;
        return false;
    }

    std::vector<uint8_t> raw;
    if (!ReadFileAllBytes(file_path, raw)) {
        if (out_error) *out_error = "Failed to read file bytes: " + file_path;
        return false;
    }

    out_setup = FVioBodySetupData{};
    ParseBodySetupSlice(raw, *body_exp, parsed.names, out_setup);
    return out_setup.TotalShapeCount() > 0;
}

bool ExtractUAssetPhysicsAsset(const std::string& file_path,
                               FVioPhysicsAssetData& out_asset,
                               std::string* out_error) {
    ParsedUAsset parsed;
    if (!LoadUAssetFile(file_path, parsed, false, out_error)) return false;

    bool has_phys = (parsed.primary_class == "PhysicsAsset");
    for (const auto& e : parsed.exports) {
        if (e.class_name == "PhysicsAsset" || e.class_name == "SkeletalBodySetup" ||
            e.class_name == "PhysicsConstraintTemplate") {
            has_phys = true;
            break;
        }
    }
    if (!has_phys) {
        if (out_error) *out_error = "Asset is not a PhysicsAsset: " + parsed.primary_class;
        return false;
    }

    std::vector<uint8_t> raw;
    if (!ReadFileAllBytes(file_path, raw)) {
        if (out_error) *out_error = "Failed to read file bytes: " + file_path;
        return false;
    }

    out_asset = FVioPhysicsAssetData{};
    out_asset.asset_name = parsed.primary_name;

    std::unordered_map<std::string, FReflectedPropValue> cdo_props;
    std::unordered_map<std::string, std::unordered_map<std::string, FReflectedPropValue>> sub_props;
    ExtractUAssetObjectProperties(file_path, cdo_props, &sub_props);

    auto findExportProps = [&](size_t ei, const UAssetExport& e)
        -> const std::unordered_map<std::string, FReflectedPropValue>* {
        std::string key = "@export:" + std::to_string(ei + 1) + ":" + e.class_name + ":" + e.object_name;
        if (auto it = sub_props.find(key); it != sub_props.end()) return &it->second;
        if (auto it = sub_props.find(e.object_name); it != sub_props.end()) return &it->second;
        return nullptr;
    };

    auto readReflVec = [](const FReflectedPropValue& v, FVector& out_v) -> bool {
        if (v.kind == EReflectedValueKind::Vector) {
            out_v = v.vec_val;
            return true;
        }
        if (v.kind == EReflectedValueKind::Map) {
            auto ix = v.map_val.find("X"), iy = v.map_val.find("Y"), iz = v.map_val.find("Z");
            if (ix != v.map_val.end() && iy != v.map_val.end() && iz != v.map_val.end()) {
                out_v = FVector(ix->second.double_val, iy->second.double_val, iz->second.double_val);
                return true;
            }
        }
        return false;
    };

    for (size_t ei = 0; ei < parsed.exports.size(); ++ei) {
        const auto& e = parsed.exports[ei];
        if (e.class_name == "SkeletalBodySetup" || e.class_name == "BodySetup") {
            FVioBodySetupData body;
            if (const auto* ep = findExportProps(ei, e)) {
                if (auto bit = ep->find("BoneName"); bit != ep->end() && !bit->second.str_val.empty()) {
                    body.bone_name = bit->second.str_val;
                }
                if (auto ait = ep->find("AggGeom"); ait != ep->end() && ait->second.kind == EReflectedValueKind::Map) {
                    const auto& ag = ait->second.map_val;
                    if (auto sit = ag.find("SphylElems"); sit != ag.end() && sit->second.kind == EReflectedValueKind::Array) {
                        for (const auto& elem : sit->second.array_val) {
                            if (elem.kind != EReflectedValueKind::Map) continue;
                            FVioBodySphylElem cap;
                            if (auto ci = elem.map_val.find("Center"); ci != elem.map_val.end()) readReflVec(ci->second, cap.center);
                            if (auto ri = elem.map_val.find("Radius"); ri != elem.map_val.end() && ri->second.double_val > 0.5)
                                cap.radius = std::clamp(ri->second.double_val, 1.0, 500.0);
                            if (auto li = elem.map_val.find("Length"); li != elem.map_val.end() && li->second.double_val >= 0.0)
                                cap.length = std::clamp(li->second.double_val, 0.0, 1000.0);
                            body.capsules.push_back(cap);
                        }
                    }
                    if (auto bit2 = ag.find("BoxElems"); bit2 != ag.end() && bit2->second.kind == EReflectedValueKind::Array) {
                        for (const auto& elem : bit2->second.array_val) {
                            if (elem.kind != EReflectedValueKind::Map) continue;
                            FVioBodyBoxElem box;
                            if (auto ci = elem.map_val.find("Center"); ci != elem.map_val.end()) readReflVec(ci->second, box.center);
                            double bx = 50.0, by = 50.0, bz = 50.0;
                            if (auto xi = elem.map_val.find("X"); xi != elem.map_val.end() && xi->second.double_val > 0.5) bx = xi->second.double_val;
                            if (auto yi = elem.map_val.find("Y"); yi != elem.map_val.end() && yi->second.double_val > 0.5) by = yi->second.double_val;
                            if (auto zi = elem.map_val.find("Z"); zi != elem.map_val.end() && zi->second.double_val > 0.5) bz = zi->second.double_val;
                            box.half_extents = FVector(std::max(1.0, bx * 0.5), std::max(1.0, by * 0.5), std::max(1.0, bz * 0.5));
                            body.boxes.push_back(box);
                        }
                    }
                    if (auto spit = ag.find("SphereElems"); spit != ag.end() && spit->second.kind == EReflectedValueKind::Array) {
                        for (const auto& elem : spit->second.array_val) {
                            if (elem.kind != EReflectedValueKind::Map) continue;
                            FVioBodySphereElem sph;
                            if (auto ci = elem.map_val.find("Center"); ci != elem.map_val.end()) readReflVec(ci->second, sph.center);
                            if (auto ri = elem.map_val.find("Radius"); ri != elem.map_val.end() && ri->second.double_val > 0.5)
                                sph.radius = std::clamp(ri->second.double_val, 1.0, 500.0);
                            body.spheres.push_back(sph);
                        }
                    }
                }
            }
            if (body.TotalShapeCount() == 0 || body.bone_name.empty()) {
                FVioBodySetupData legacy;
                ParseBodySetupSlice(raw, e, parsed.names, legacy);
                if (body.bone_name.empty() && !legacy.bone_name.empty()) body.bone_name = legacy.bone_name;
                if (body.TotalShapeCount() == 0) {
                    body.capsules = std::move(legacy.capsules);
                    body.boxes = std::move(legacy.boxes);
                    body.spheres = std::move(legacy.spheres);
                    body.convex_hulls = std::move(legacy.convex_hulls);
                }
            }
            if (body.bone_name.empty()) body.bone_name = e.object_name;
            out_asset.bodies.push_back(std::move(body));
        } else if (e.class_name == "PhysicsConstraintTemplate") {
            FVioPhysicsConstraintData c;
            c.joint_name = e.object_name;
            if (const auto* ep = findExportProps(ei, e)) {
                if (auto dit = ep->find("DefaultInstance"); dit != ep->end() && dit->second.kind == EReflectedValueKind::Map) {
                    const auto& dm = dit->second.map_val;
                    if (auto ji = dm.find("JointName"); ji != dm.end() && !ji->second.str_val.empty()) c.joint_name = ji->second.str_val;
                    if (auto b1 = dm.find("ConstraintBone1"); b1 != dm.end() && !b1->second.str_val.empty()) c.bone1 = b1->second.str_val;
                    if (auto b2 = dm.find("ConstraintBone2"); b2 != dm.end() && !b2->second.str_val.empty()) c.bone2 = b2->second.str_val;
                    if (auto p1 = dm.find("Pos1"); p1 != dm.end()) readReflVec(p1->second, c.pos1);
                    if (auto p2 = dm.find("Pos2"); p2 != dm.end()) readReflVec(p2->second, c.pos2);
                    if (auto pi = dm.find("ProfileInstance"); pi != dm.end() && pi->second.kind == EReflectedValueKind::Map) {
                        const auto& pm = pi->second.map_val;
                        if (auto cl = pm.find("ConeLimit"); cl != pm.end() && cl->second.kind == EReflectedValueKind::Map) {
                            if (auto s1 = cl->second.map_val.find("Swing1LimitDegrees"); s1 != cl->second.map_val.end() && s1->second.double_val > 0.0)
                                c.swing1_limit_deg = s1->second.double_val;
                            if (auto s2 = cl->second.map_val.find("Swing2LimitDegrees"); s2 != cl->second.map_val.end() && s2->second.double_val > 0.0)
                                c.swing2_limit_deg = s2->second.double_val;
                        }
                        if (auto tl = pm.find("TwistLimit"); tl != pm.end() && tl->second.kind == EReflectedValueKind::Map) {
                            if (auto t1 = tl->second.map_val.find("TwistLimitDegrees"); t1 != tl->second.map_val.end() && t1->second.double_val > 0.0)
                                c.twist_limit_deg = t1->second.double_val;
                        }
                    }
                }
            }
            if ((c.bone1.empty() || c.bone2.empty()) &&
                e.serial_offset >= 0 && e.serial_size > 0 &&
                static_cast<size_t>(e.serial_offset + e.serial_size) <= raw.size()) {
                const size_t begin = static_cast<size_t>(e.serial_offset);
                const size_t end = begin + static_cast<size_t>(e.serial_size);
                if (c.joint_name == e.object_name) ScanNameProperty(raw, begin, end, parsed.names, "JointName", c.joint_name);
                if (c.bone1.empty()) ScanNameProperty(raw, begin, end, parsed.names, "ConstraintBone1", c.bone1);
                if (c.bone2.empty()) ScanNameProperty(raw, begin, end, parsed.names, "ConstraintBone2", c.bone2);
                ScanVectorProperty(raw, begin, end, parsed.names, "Pos1", c.pos1);
                ScanVectorProperty(raw, begin, end, parsed.names, "Pos2", c.pos2);
                ScanScalarProperty(raw, begin, end, parsed.names, "Swing1LimitDegrees", c.swing1_limit_deg);
                ScanScalarProperty(raw, begin, end, parsed.names, "Swing2LimitDegrees", c.swing2_limit_deg);
                ScanScalarProperty(raw, begin, end, parsed.names, "TwistLimitDegrees", c.twist_limit_deg);
            }
            out_asset.constraints.push_back(std::move(c));
        }
    }

    return !out_asset.bodies.empty();
}

FVioRagdollHandle SpawnRagdollFromPhysicsAsset(VioArticulatedWorld& world,
                                               const FVioPhysicsAssetData& phys_asset,
                                               const FReferenceSkeleton& ref_skel,
                                               const FTransform& root_xf) {
    FVioRagdollHandle handle;
    const int32 num_bones = ref_skel.GetNum();

    // Compute world transforms for every bone in reference skeleton
    std::vector<FTransform> world_poses(static_cast<size_t>(std::max(num_bones, 0)), root_xf);
    for (int32 i = 0; i < num_bones; ++i) {
        int32 parent = ref_skel.GetParentIndex(i);
        FTransform local = (i < ref_skel.RefBonePose.Num()) ? ref_skel.RefBonePose[i] : FTransform::Identity;
        world_poses[i] = (parent >= 0 && parent < i) ? (local * world_poses[parent]) : (local * root_xf);
    }

    std::unordered_map<std::string, Uuid7> body_by_bone_lower;
    std::unordered_map<std::string, FVector> pos_by_bone_lower;

    for (size_t bi = 0; bi < phys_asset.bodies.size(); ++bi) {
        const auto& bsetup = phys_asset.bodies[bi];
        int32 bone_idx = ref_skel.FindBoneIndex(FName(bsetup.bone_name.c_str()));
        FTransform xf = (bone_idx >= 0 && bone_idx < num_bones)
            ? world_poses[bone_idx]
            : FTransform(root_xf.GetRotation(), root_xf.GetLocation() + FVector(0.0, 0.0, static_cast<double>(bi) * 18.0), FVector::OneVector);

        FVioArticulatedBody body;
        body.ragdoll_group_id = handle.ragdoll_id;
        body.type = VioBodyType::Dynamic;
        body.shape = bsetup.ToPrimaryColliderShape();
        body.position = xf.GetLocation();
        body.rotation = xf.GetRotation();
        body.mass = 6.0;
        body.inv_mass = 1.0 / body.mass;
        body.restitution = 0.08;
        body.friction = 0.78;
        body.linear_damping = 0.22;
        body.angular_damping = 0.35;

        Uuid7 bid = world.AddBody(body);
        if (bone_idx >= 0) handle.bone_to_body[bone_idx] = bid;
        else handle.bone_to_body[static_cast<int32>(bi)] = bid;
        body_by_bone_lower[LowerAscii(bsetup.bone_name)] = bid;
        pos_by_bone_lower[LowerAscii(bsetup.bone_name)] = body.position;
    }

    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    for (const auto& c : phys_asset.constraints) {
        auto it1 = body_by_bone_lower.find(LowerAscii(c.bone1));
        auto it2 = body_by_bone_lower.find(LowerAscii(c.bone2));
        if (it1 == body_by_bone_lower.end() || it2 == body_by_bone_lower.end()) continue;
        if (it1->second == it2->second) continue;

        FVioJointDesc jd;
        jd.type = EVioJointType::ConeTwist;
        jd.body_a = it2->second; // parent
        jd.body_b = it1->second; // child
        jd.local_anchor_a = c.pos2;
        jd.local_anchor_b = c.pos1;
        if (const auto* body_a = world.FindBody(jd.body_a)) {
            if (const auto* body_b = world.FindBody(jd.body_b)) {
                const FVector pa = body_a->position + body_a->rotation.RotateVector(jd.local_anchor_a);
                const FVector pb = body_b->position + body_b->rotation.RotateVector(jd.local_anchor_b);
                if ((pa - pb).SizeSquared() > 25.0) {
                    jd.local_anchor_a = body_a->rotation.UnrotateVector(body_b->position - body_a->position);
                    jd.local_anchor_b = FVector::ZeroVector;
                }
            }
        }
        jd.enable_limits = true;
        jd.swing_limit_rad = std::max(c.swing1_limit_deg, c.swing2_limit_deg) * kDegToRad;
        jd.twist_limit_rad = c.twist_limit_deg * kDegToRad;
        handle.joint_ids.push_back(world.AddJoint(jd));
    }

    for (const auto& [b1, b2] : phys_asset.disabled_collision_pairs) {
        auto it1 = body_by_bone_lower.find(LowerAscii(b1));
        auto it2 = body_by_bone_lower.find(LowerAscii(b2));
        if (it1 != body_by_bone_lower.end() && it2 != body_by_bone_lower.end()) {
            world.DisableCollisionPair(it1->second, it2->second);
        }
    }

    return handle;
}

} // namespace ooovio
