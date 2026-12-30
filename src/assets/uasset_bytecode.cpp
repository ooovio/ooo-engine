#include "ooovio/uasset_bytecode.h"
#include "ooovio/acl_decoder.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/vio_audio_codec.h"
#include "ooovio/vio_lz.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_map>

namespace fs = std::filesystem;

namespace ooovio {
namespace {

class ByteStream {
public:
    ByteStream(const uint8_t* data, size_t size, size_t offset = 0)
        : data_(data), size_(size), pos_(offset) {}

    bool Ok(size_t need = 0) const { return !err_ && pos_ + need <= size_; }
    size_t Pos() const { return pos_; }
    size_t Size() const { return size_; }
    bool AtEnd() const { return pos_ >= size_; }

    uint8_t PeekU8() const {
        if (pos_ >= size_) return 0;
        return data_[pos_];
    }

    template <typename T>
    bool Read(T& out) {
        if (!Ok(sizeof(T))) {
            err_ = true;
            return false;
        }
        std::memcpy(&out, data_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return true;
    }

    bool ReadCString(std::string& out) {
        out.clear();
        while (pos_ < size_) {
            const char c = static_cast<char>(data_[pos_++]);
            if (c == '\0') return true;
            out.push_back(c);
        }
        err_ = true;
        return false;
    }

    bool ReadUnicodeCString(std::string& out) {
        out.clear();
        while (Ok(2)) {
            uint16_t ch = 0;
            std::memcpy(&ch, data_ + pos_, 2);
            pos_ += 2;
            if (ch == 0) return true;
            if (ch < 0x80u) {
                out.push_back(static_cast<char>(ch));
            } else if (ch < 0x800u) {
                out.push_back(static_cast<char>(0xC0u | (ch >> 6)));
                out.push_back(static_cast<char>(0x80u | (ch & 0x3Fu)));
            } else {
                out.push_back(static_cast<char>(0xE0u | (ch >> 12)));
                out.push_back(static_cast<char>(0x80u | ((ch >> 6) & 0x3Fu)));
                out.push_back(static_cast<char>(0x80u | (ch & 0x3Fu)));
            }
        }
        err_ = true;
        return false;
    }

    bool ReadFString(std::string& out) {
        out.clear();
        int32_t len = 0;
        if (!Read(len)) return false;
        if (len == 0) return true;
        if (len > 0) {
            const size_t ulen = static_cast<size_t>(len);
            if (!Ok(ulen) || ulen > 16u * 1024u * 1024u) {
                err_ = true;
                return false;
            }
            out.assign(reinterpret_cast<const char*>(data_ + pos_), ulen > 0 ? ulen - 1 : 0);
            pos_ += ulen;
            return true;
        }
        const size_t cnt = static_cast<size_t>(-len);
        const size_t bytes = cnt * 2u;
        if (!Ok(bytes) || cnt > 8u * 1024u * 1024u) {
            err_ = true;
            return false;
        }
        for (size_t i = 0; i + 1 < cnt; ++i) {
            uint16_t ch = 0;
            std::memcpy(&ch, data_ + pos_ + i * 2u, 2);
            if (ch < 0x80) out.push_back(static_cast<char>(ch));
            else if (ch < 0x800) {
                out.push_back(static_cast<char>(0xC0 | (ch >> 6)));
                out.push_back(static_cast<char>(0x80 | (ch & 0x3F)));
            } else {
                out.push_back(static_cast<char>(0xE0 | (ch >> 12)));
                out.push_back(static_cast<char>(0x80 | ((ch >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (ch & 0x3F)));
            }
        }
        pos_ += bytes;
        return true;
    }

    std::string ReadFName(const std::vector<std::string>& names) {
        int32_t idx = 0, num = 0;
        if (!Read(idx) || !Read(num)) return {};
        if (idx < 0 || static_cast<size_t>(idx) >= names.size()) return {};
        if (num > 0) return names[static_cast<size_t>(idx)] + "_" + std::to_string(num - 1);
        return names[static_cast<size_t>(idx)];
    }

    void Skip(size_t n) {
        if (!Ok(n)) {
            err_ = true;
            pos_ = size_;
        } else {
            pos_ += n;
        }
    }

    const uint8_t* Data() const { return data_; }

private:
    const uint8_t* data_;
    size_t size_;
    size_t pos_;
    bool err_ = false;
};

struct PendingJumpPatch {
    size_t instruction_index = 0;
    uint32_t target_byte_offset = 0;
};

struct DecoderContext {
    ByteStream stream;
    const std::vector<std::string>& names;
    FDecodedBytecodeResult& result;
    const std::vector<UAssetImport>* imports = nullptr;
    const std::vector<UAssetExport>* exports = nullptr;
    bool tolerant_package_refs = false;

    std::unordered_map<std::string, uint16_t> local_slots;
    std::unordered_map<size_t, size_t> byte_to_instr;
    std::vector<PendingJumpPatch> pending_jumps;
    std::string error;

    DecoderContext(const uint8_t* bytes,
                   size_t size,
                   const std::vector<std::string>& name_table,
                   FDecodedBytecodeResult& out_res,
                   const std::vector<UAssetImport>* pkg_imports = nullptr,
                   const std::vector<UAssetExport>* pkg_exports = nullptr,
                   bool tolerant = false)
        : stream(bytes, size),
          names(name_table),
          result(out_res),
          imports(pkg_imports),
          exports(pkg_exports),
          tolerant_package_refs(tolerant) {}

    bool ReadNameIndex(std::string& out_name) {
        int32_t idx = -1;
        if (!stream.Read(idx)) {
            error = "Truncated name table index in bytecode stream";
            return false;
        }
        if (idx >= 0 && static_cast<size_t>(idx) < names.size()) {
            out_name = names[static_cast<size_t>(idx)];
            return true;
        }
        if (tolerant_package_refs) {
            if (idx < 0 && imports) {
                const size_t ii = static_cast<size_t>(-idx - 1);
                if (ii < imports->size() && !(*imports)[ii].object_name.empty()) {
                    out_name = (*imports)[ii].object_name;
                    return true;
                }
            } else if (idx > 0 && exports) {
                const size_t ei = static_cast<size_t>(idx - 1);
                if (ei < exports->size() && !(*exports)[ei].object_name.empty()) {
                    out_name = (*exports)[ei].object_name;
                    return true;
                }
            }
            out_name = "Ref_" + std::to_string(idx);
            return true;
        }
        error = "Name table index out of range: " + std::to_string(idx);
        return false;
    }

    bool ReadPackageOrNameRef(std::string& out_name) {
        int32_t idx = 0;
        if (!stream.Read(idx)) {
            error = "Truncated reference index in bytecode stream";
            return false;
        }
        if (tolerant_package_refs) {
            if (idx < 0 && imports) {
                const size_t ii = static_cast<size_t>(-idx - 1);
                if (ii < imports->size() && !(*imports)[ii].object_name.empty()) {
                    out_name = (*imports)[ii].object_name;
                    return true;
                }
            } else if (idx > 0 && exports) {
                const size_t ei = static_cast<size_t>(idx - 1);
                if (ei < exports->size() && !(*exports)[ei].object_name.empty()) {
                    out_name = (*exports)[ei].object_name;
                    return true;
                }
            }
        }
        if (idx >= 0 && static_cast<size_t>(idx) < names.size()) {
            out_name = names[static_cast<size_t>(idx)];
            return true;
        }
        if (tolerant_package_refs) {
            out_name = "Ref_" + std::to_string(idx);
            return true;
        }
        error = "Name table index out of range: " + std::to_string(idx);
        return false;
    }

    uint16_t ResolveLocalSlot(const std::string& local_name) {
        auto it = local_slots.find(local_name);
        if (it != local_slots.end()) return it->second;
        const uint16_t slot = static_cast<uint16_t>(result.program.local_names.size());
        local_slots[local_name] = slot;
        result.program.local_names.push_back(local_name);
        return slot;
    }

    size_t Emit(const VioScriptInstruction& ins) {
        const size_t idx = result.program.instructions.size();
        result.program.instructions.push_back(ins);
        return idx;
    }

    bool StartsWith(const std::string& s, const char* prefix) {
        const size_t plen = std::strlen(prefix);
        return s.size() >= plen && s.compare(0, plen, prefix) == 0;
    }

    bool EmitTranslatedCall(EVioBinaryOp call_op,
                            const std::string& func_name,
                            uint8_t arg_count,
                            uint32_t src_off) {
        VioScriptInstruction ins;
        ins.source_byte_offset = src_off;

        // Actor movement intrinsic
        if (func_name == "SetActorLocation" || func_name == "K2_SetActorLocation") {
            ins.op = EExprToken::EX_SetActorLocation;
            Emit(ins);
            return true;
        }

        // Built-in arithmetic, string concatenation, and comparison intrinsics
        if (arg_count == 2) {
            if (StartsWith(func_name, "Add_") || func_name == "Add" || func_name == "Concat_StrStr") {
                ins.op = EExprToken::EX_Add;
                Emit(ins);
                return true;
            }
            if (StartsWith(func_name, "Subtract_") || func_name == "Sub" || func_name == "Subtract") {
                ins.op = EExprToken::EX_Sub;
                Emit(ins);
                return true;
            }
            if (StartsWith(func_name, "Multiply_") || func_name == "Mul" || func_name == "Multiply") {
                ins.op = EExprToken::EX_Mul;
                Emit(ins);
                return true;
            }
            if (StartsWith(func_name, "Divide_") || func_name == "Div" || func_name == "Divide") {
                ins.op = EExprToken::EX_Div;
                Emit(ins);
                return true;
            }
            if (StartsWith(func_name, "LessEqual_") || func_name == "LessEqual") {
                ins.op = EExprToken::EX_Greater;
                Emit(ins);
                VioScriptInstruction inv;
                inv.source_byte_offset = src_off;
                inv.op = EExprToken::EX_Not;
                Emit(inv);
                return true;
            }
            if (StartsWith(func_name, "GreaterEqual_") || func_name == "GreaterEqual") {
                ins.op = EExprToken::EX_Less;
                Emit(ins);
                VioScriptInstruction inv;
                inv.source_byte_offset = src_off;
                inv.op = EExprToken::EX_Not;
                Emit(inv);
                return true;
            }
            if (StartsWith(func_name, "Less_") || func_name == "Less") {
                ins.op = EExprToken::EX_Less;
                Emit(ins);
                return true;
            }
            if (StartsWith(func_name, "Greater_") || func_name == "Greater") {
                ins.op = EExprToken::EX_Greater;
                Emit(ins);
                return true;
            }
            if (StartsWith(func_name, "EqualEqual_") || func_name == "Equal") {
                ins.op = EExprToken::EX_Equal;
                Emit(ins);
                return true;
            }
            if (StartsWith(func_name, "NotEqual_") || func_name == "NotEqual") {
                ins.op = EExprToken::EX_Equal;
                Emit(ins);
                VioScriptInstruction inv;
                inv.source_byte_offset = src_off;
                inv.op = EExprToken::EX_Not;
                Emit(inv);
                return true;
            }
            if (func_name == "BooleanAND" || func_name == "And") {
                ins.op = EExprToken::EX_Mul;
                Emit(ins);
                return true;
            }
            if (func_name == "BooleanOR" || func_name == "Or") {
                ins.op = EExprToken::EX_Add;
                Emit(ins);
                return true;
            }
        } else if (arg_count == 1) {
            if (func_name == "Not_PreBool" || func_name == "BooleanNOT" || func_name == "Not") {
                ins.op = EExprToken::EX_Not;
                Emit(ins);
                return true;
            }
            if (StartsWith(func_name, "Negate") || func_name == "NegateInt" || func_name == "NegateFloat") {
                VioScriptInstruction neg;
                neg.source_byte_offset = src_off;
                neg.op = EExprToken::EX_IntConst;
                neg.int_val = -1;
                Emit(neg);
                ins.op = EExprToken::EX_Mul;
                Emit(ins);
                return true;
            }
        }

        // General script or native function call
        ins.op = (call_op == EVioBinaryOp::EX_VirtualFunction ||
                  call_op == EVioBinaryOp::EX_LocalVirtualFunction)
            ? EExprToken::EX_CallScript
            : EExprToken::EX_CallNative;
        ins.str_val = func_name;
        ins.arg_count = arg_count;
        Emit(ins);
        return true;
    }

    bool DecodeExpression(int depth, bool& out_hit_end) {
        if (depth > 64) {
            error = "Maximum bytecode expression recursion depth exceeded";
            return false;
        }
        if (stream.AtEnd()) {
            out_hit_end = true;
            return true;
        }

        const size_t start_off = stream.Pos();
        if (byte_to_instr.find(start_off) == byte_to_instr.end()) {
            byte_to_instr[start_off] = result.program.instructions.size();
        }

        uint8_t raw_op = 0;
        if (!stream.Read(raw_op)) {
            error = "Unexpected end of bytecode stream";
            return false;
        }
        result.op_count++;
        const auto op = static_cast<EVioBinaryOp>(raw_op);
        const uint32_t src_off = static_cast<uint32_t>(start_off);

        switch (op) {
            case EVioBinaryOp::EX_EndOfScript: {
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_EndOfScript;
                ins.source_byte_offset = src_off;
                Emit(ins);
                out_hit_end = true;
                return true;
            }

            case EVioBinaryOp::EX_Nothing:
            case EVioBinaryOp::EX_Tracepoint:
            case EVioBinaryOp::EX_WireTracepoint:
            case EVioBinaryOp::EX_Breakpoint:
            case EVioBinaryOp::EX_EndParmValue:
                return true;

            case EVioBinaryOp::EX_InstrumentationEvent: {
                uint8_t evt_type = 0;
                if (!stream.Read(evt_type)) {
                    error = "Truncated EX_InstrumentationEvent type";
                    return false;
                }
                if (evt_type == 4u) {
                    std::string inline_name;
                    if (!ReadNameIndex(inline_name)) return false;
                }
                return true;
            }

            case EVioBinaryOp::EX_LocalVariable:
            case EVioBinaryOp::EX_LocalOutVariable: {
                std::string vname;
                if (!ReadPackageOrNameRef(vname)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_LocalVariable;
                ins.source_byte_offset = src_off;
                ins.local_slot = ResolveLocalSlot(vname);
                ins.str_val = vname;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_InstanceVariable:
            case EVioBinaryOp::EX_DefaultVariable: {
                std::string pname;
                if (!ReadPackageOrNameRef(pname)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_InstanceVariable;
                ins.source_byte_offset = src_off;
                ins.str_val = pname;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_InterfaceContext: {
                bool sub_end = false;
                return DecodeExpression(depth + 1, sub_end);
            }

            case EVioBinaryOp::EX_IntConst: {
                int32_t v = 0;
                if (!stream.Read(v)) { error = "Truncated EX_IntConst"; return false; }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_IntConst;
                ins.source_byte_offset = src_off;
                ins.int_val = static_cast<int64_t>(v);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_Int64Const: {
                int64_t v = 0;
                if (!stream.Read(v)) { error = "Truncated EX_Int64Const"; return false; }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_IntConst;
                ins.source_byte_offset = src_off;
                ins.int_val = v;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_UInt64Const: {
                uint64_t v = 0;
                if (!stream.Read(v)) { error = "Truncated EX_UInt64Const"; return false; }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_IntConst;
                ins.source_byte_offset = src_off;
                ins.int_val = static_cast<int64_t>(v);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_ByteConst:
            case EVioBinaryOp::EX_IntConstByte: {
                uint8_t v = 0;
                if (!stream.Read(v)) { error = "Truncated EX_ByteConst"; return false; }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_IntConst;
                ins.source_byte_offset = src_off;
                ins.int_val = static_cast<int64_t>(v);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_IntZero: {
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_IntConst;
                ins.source_byte_offset = src_off;
                ins.int_val = 0;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_IntOne: {
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_IntConst;
                ins.source_byte_offset = src_off;
                ins.int_val = 1;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_FloatConst: {
                float v = 0.0f;
                if (!stream.Read(v)) { error = "Truncated EX_FloatConst"; return false; }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_FloatConst;
                ins.source_byte_offset = src_off;
                ins.float_val = v;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_DoubleConst: {
                double v = 0.0;
                if (!stream.Read(v)) { error = "Truncated EX_DoubleConst"; return false; }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_DoubleConst;
                ins.source_byte_offset = src_off;
                ins.double_val = v;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_StringConst: {
                std::string s;
                if (!stream.ReadCString(s)) { error = "Unterminated EX_StringConst"; return false; }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_StringConst;
                ins.source_byte_offset = src_off;
                ins.str_val = std::move(s);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_UnicodeStringConst: {
                std::string s;
                if (!stream.ReadUnicodeCString(s)) { error = "Unterminated EX_UnicodeStringConst"; return false; }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_StringConst;
                ins.source_byte_offset = src_off;
                ins.str_val = std::move(s);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_TextConst: {
                uint8_t text_type = 0;
                if (!stream.Read(text_type)) { error = "Truncated EX_TextConst type"; return false; }
                if (text_type == 0u) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_StringConst;
                    ins.source_byte_offset = src_off;
                    ins.str_val.clear();
                    Emit(ins);
                    return true;
                }
                if (text_type == 1u) {
                    // LocalizedText: source_expr, key_expr, namespace_expr -> keep source_expr on stack
                    bool sub_end = false;
                    if (!DecodeExpression(depth + 1, sub_end)) return false;
                    const size_t keep_len = result.program.instructions.size();
                    const size_t keep_jumps = pending_jumps.size();
                    if (!DecodeExpression(depth + 1, sub_end)) return false;
                    if (!DecodeExpression(depth + 1, sub_end)) return false;
                    result.program.instructions.resize(keep_len);
                    pending_jumps.resize(keep_jumps);
                    return true;
                }
                if (text_type == 2u || text_type == 3u) {
                    bool sub_end = false;
                    return DecodeExpression(depth + 1, sub_end);
                }
                if (text_type == 4u) {
                    // StringTableEntry: table ref + table_id expr + key expr
                    std::string table_ref;
                    if (!ReadPackageOrNameRef(table_ref)) return false;
                    bool sub_end = false;
                    const size_t before_tid = result.program.instructions.size();
                    const size_t before_jumps = pending_jumps.size();
                    if (!DecodeExpression(depth + 1, sub_end)) return false;
                    result.program.instructions.resize(before_tid);
                    pending_jumps.resize(before_jumps);
                    return DecodeExpression(depth + 1, sub_end);
                }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_StringConst;
                ins.source_byte_offset = src_off;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_SoftObjectConst:
            case EVioBinaryOp::EX_FieldPathConst: {
                bool sub_end = false;
                return DecodeExpression(depth + 1, sub_end);
            }

            case EVioBinaryOp::EX_NameConst:
            case EVioBinaryOp::EX_ObjectConst:
            case EVioBinaryOp::EX_PropertyConst: {
                std::string s;
                if (!ReadPackageOrNameRef(s)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_StringConst;
                ins.source_byte_offset = src_off;
                ins.str_val = std::move(s);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_SkipOffsetConst: {
                uint32_t off_val = 0;
                if (!stream.Read(off_val)) { error = "Truncated EX_SkipOffsetConst"; return false; }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_IntConst;
                ins.source_byte_offset = src_off;
                ins.int_val = static_cast<int64_t>(off_val);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_BitFieldConst: {
                std::string pname;
                uint8_t bval = 0;
                if (!ReadPackageOrNameRef(pname) || !stream.Read(bval)) {
                    error = "Truncated EX_BitFieldConst";
                    return false;
                }
                VioScriptInstruction ins;
                ins.op = (bval != 0u) ? EExprToken::EX_BoolTrue : EExprToken::EX_BoolFalse;
                ins.source_byte_offset = src_off;
                ins.bool_val = (bval != 0u);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_VectorConst:
            case EVioBinaryOp::EX_RotationConst: {
                float x = 0.f, y = 0.f, z = 0.f;
                if (!stream.Read(x) || !stream.Read(y) || !stream.Read(z)) {
                    error = "Truncated EX_VectorConst/EX_RotationConst";
                    return false;
                }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_VectorConst;
                ins.source_byte_offset = src_off;
                ins.vector_val = FVector(x, y, z);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_TransformConst: {
                float vals[10]{};
                for (int i = 0; i < 10; ++i) {
                    if (!stream.Read(vals[i])) {
                        error = "Truncated EX_TransformConst";
                        return false;
                    }
                }
                // Quat(0..3), Translation(4..6), Scale(7..9) -> emit translation vector
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_VectorConst;
                ins.source_byte_offset = src_off;
                ins.vector_val = FVector(vals[4], vals[5], vals[6]);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_True: {
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_BoolTrue;
                ins.source_byte_offset = src_off;
                ins.bool_val = true;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_False:
            case EVioBinaryOp::EX_NoObject: {
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_BoolFalse;
                ins.source_byte_offset = src_off;
                ins.bool_val = false;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_Self: {
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_Self;
                ins.source_byte_offset = src_off;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_Let:
            case EVioBinaryOp::EX_LetObj:
            case EVioBinaryOp::EX_LetBool:
            case EVioBinaryOp::EX_LetDelegate:
            case EVioBinaryOp::EX_LetMulticastDelegate: {
                uint8_t dst_raw = 0;
                if (!stream.Read(dst_raw)) {
                    error = "Truncated EX_Let destination opcode";
                    return false;
                }
                result.op_count++;
                const auto dst_op = static_cast<EVioBinaryOp>(dst_raw);
                bool is_prop = false;
                uint16_t slot = 0;
                std::string target_name;
                if (dst_op == EVioBinaryOp::EX_LocalVariable || dst_op == EVioBinaryOp::EX_LocalOutVariable) {
                    if (!ReadPackageOrNameRef(target_name)) return false;
                    slot = ResolveLocalSlot(target_name);
                    is_prop = false;
                } else if (dst_op == EVioBinaryOp::EX_InstanceVariable ||
                           dst_op == EVioBinaryOp::EX_DefaultVariable) {
                    if (!ReadPackageOrNameRef(target_name)) return false;
                    is_prop = true;
                } else {
                    error = "Unsupported EX_Let destination opcode: " + std::to_string(static_cast<int>(dst_raw));
                    return false;
                }

                // Evaluate RHS onto the VM stack first, then store into LHS
                bool rhs_end = false;
                if (!DecodeExpression(depth + 1, rhs_end)) return false;

                VioScriptInstruction store;
                store.op = EExprToken::EX_Let;
                store.source_byte_offset = src_off;
                store.store_is_instance_prop = is_prop;
                store.local_slot = slot;
                store.str_val = target_name;
                Emit(store);
                return true;
            }

            case EVioBinaryOp::EX_LetValueOnPersistentFrame: {
                std::string target_name;
                if (!ReadPackageOrNameRef(target_name)) return false;
                bool rhs_end = false;
                if (!DecodeExpression(depth + 1, rhs_end)) return false;
                VioScriptInstruction store;
                store.op = EExprToken::EX_Let;
                store.source_byte_offset = src_off;
                store.store_is_instance_prop = true;
                store.str_val = target_name;
                Emit(store);
                return true;
            }

            case EVioBinaryOp::EX_Jump: {
                uint32_t target_off = 0;
                if (!stream.Read(target_off)) {
                    error = "Truncated EX_Jump target offset";
                    return false;
                }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_Jump;
                ins.source_byte_offset = src_off;
                const size_t idx = Emit(ins);
                pending_jumps.push_back(PendingJumpPatch{idx, target_off});
                return true;
            }

            case EVioBinaryOp::EX_JumpIfNot: {
                uint32_t target_off = 0;
                if (!stream.Read(target_off)) {
                    error = "Truncated EX_JumpIfNot target offset";
                    return false;
                }
                // Evaluate condition onto stack before emitting conditional jump
                bool cond_end = false;
                if (!DecodeExpression(depth + 1, cond_end)) return false;

                VioScriptInstruction ins;
                ins.op = EExprToken::EX_JumpIfNot;
                ins.source_byte_offset = src_off;
                const size_t idx = Emit(ins);
                pending_jumps.push_back(PendingJumpPatch{idx, target_off});
                return true;
            }

            case EVioBinaryOp::EX_Return: {
                if (!stream.AtEnd() && static_cast<EVioBinaryOp>(stream.PeekU8()) == EVioBinaryOp::EX_Nothing) {
                    uint8_t nothing = 0;
                    stream.Read(nothing);
                    result.op_count++;
                } else if (!stream.AtEnd()) {
                    bool ret_end = false;
                    if (!DecodeExpression(depth + 1, ret_end)) return false;
                }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_Return;
                ins.source_byte_offset = src_off;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_CallMath:
            case EVioBinaryOp::EX_FinalFunction:
            case EVioBinaryOp::EX_VirtualFunction:
            case EVioBinaryOp::EX_LocalVirtualFunction:
            case EVioBinaryOp::EX_LocalFinalFunction: {
                std::string func_name;
                if (!ReadPackageOrNameRef(func_name)) return false;

                uint8_t arg_count = 0;
                while (true) {
                    if (stream.AtEnd()) {
                        error = "Missing EX_EndFunctionParms for call: " + func_name;
                        return false;
                    }
                    if (static_cast<EVioBinaryOp>(stream.PeekU8()) == EVioBinaryOp::EX_EndFunctionParms) {
                        uint8_t end_tok = 0;
                        stream.Read(end_tok);
                        result.op_count++;
                        break;
                    }
                    bool arg_end = false;
                    if (!DecodeExpression(depth + 1, arg_end)) return false;
                    if (arg_count == 255u) {
                        error = "Too many function arguments in call: " + func_name;
                        return false;
                    }
                    arg_count++;
                }

                return EmitTranslatedCall(op, func_name, arg_count, src_off);
            }

            case EVioBinaryOp::EX_CallMulticastDelegate: {
                std::string disp_name;
                if (!ReadPackageOrNameRef(disp_name)) return false;

                uint8_t arg_count = 0;
                while (true) {
                    if (stream.AtEnd()) {
                        error = "Missing EX_EndFunctionParms for multicast delegate: " + disp_name;
                        return false;
                    }
                    if (static_cast<EVioBinaryOp>(stream.PeekU8()) == EVioBinaryOp::EX_EndFunctionParms) {
                        uint8_t end_tok = 0;
                        stream.Read(end_tok);
                        result.op_count++;
                        break;
                    }
                    bool arg_end = false;
                    if (!DecodeExpression(depth + 1, arg_end)) return false;
                    if (arg_count == 255u) {
                        error = "Too many arguments in EX_CallMulticastDelegate: " + disp_name;
                        return false;
                    }
                    arg_count++;
                }

                VioScriptInstruction ins;
                ins.op = EExprToken::EX_BroadcastDispatcher;
                ins.source_byte_offset = src_off;
                ins.str_val = std::move(disp_name);
                ins.arg_count = arg_count;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_BindDelegate: {
                std::string fn_name;
                if (!ReadPackageOrNameRef(fn_name)) return false;
                bool sub_end = false;
                if (!DecodeExpression(depth + 1, sub_end)) return false; // delegate expr
                if (!DecodeExpression(depth + 1, sub_end)) return false; // object expr
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_StringConst;
                ins.source_byte_offset = src_off;
                ins.str_val = std::move(fn_name);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_AddMulticastDelegate:
            case EVioBinaryOp::EX_RemoveMulticastDelegate: {
                bool sub_end = false;
                if (!DecodeExpression(depth + 1, sub_end)) return false;
                if (!DecodeExpression(depth + 1, sub_end)) return false;
                if (op == EVioBinaryOp::EX_AddMulticastDelegate) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_CallNative;
                    ins.source_byte_offset = src_off;
                    ins.str_val = "K2_Dispatcher_Bind";
                    ins.arg_count = 2;
                    Emit(ins);
                }
                return true;
            }

            case EVioBinaryOp::EX_ClearMulticastDelegate: {
                bool sub_end = false;
                return DecodeExpression(depth + 1, sub_end);
            }

            case EVioBinaryOp::EX_Assert: {
                uint16_t line = 0;
                uint8_t in_debug = 0;
                if (!stream.Read(line) || !stream.Read(in_debug)) {
                    error = "Truncated EX_Assert header";
                    return false;
                }
                bool cond_end = false;
                return DecodeExpression(depth + 1, cond_end);
            }

            case EVioBinaryOp::EX_Skip: {
                uint32_t skip_off = 0;
                if (!stream.Read(skip_off)) {
                    error = "Truncated EX_Skip offset";
                    return false;
                }
                bool sub_end = false;
                return DecodeExpression(depth + 1, sub_end);
            }

            case EVioBinaryOp::EX_Context:
            case EVioBinaryOp::EX_Context_FailSilent:
            case EVioBinaryOp::EX_ClassContext: {
                bool obj_end = false;
                if (!DecodeExpression(depth + 1, obj_end)) return false;
                uint32_t skip_off = 0;
                int32_t rval_prop = 0;
                if (!stream.Read(skip_off) || !stream.Read(rval_prop)) {
                    error = "Truncated EX_Context header";
                    return false;
                }
                VioScriptInstruction push_ctx;
                push_ctx.op = EExprToken::EX_PushContext;
                push_ctx.source_byte_offset = src_off;
                Emit(push_ctx);

                bool ctx_end = false;
                if (!DecodeExpression(depth + 1, ctx_end)) return false;

                VioScriptInstruction pop_ctx;
                pop_ctx.op = EExprToken::EX_PopContext;
                pop_ctx.source_byte_offset = src_off;
                Emit(pop_ctx);
                return true;
            }

            case EVioBinaryOp::EX_PushExecutionFlow: {
                uint32_t target_off = 0;
                if (!stream.Read(target_off)) {
                    error = "Truncated EX_PushExecutionFlow offset";
                    return false;
                }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_PushExecFlow;
                ins.source_byte_offset = src_off;
                const size_t idx = Emit(ins);
                pending_jumps.push_back(PendingJumpPatch{idx, target_off});
                return true;
            }

            case EVioBinaryOp::EX_PopExecutionFlow: {
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_PopExecFlow;
                ins.source_byte_offset = src_off;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_PopExecutionFlowIfNot: {
                bool cond_end = false;
                if (!DecodeExpression(depth + 1, cond_end)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_PopExecFlowIfNot;
                ins.source_byte_offset = src_off;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_ComputedJump: {
                bool expr_end = false;
                if (!DecodeExpression(depth + 1, expr_end)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_ComputedJump;
                ins.source_byte_offset = src_off;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_SwitchValue: {
                uint16_t num_cases = 0;
                uint32_t end_off = 0;
                if (!stream.Read(num_cases) || !stream.Read(end_off)) {
                    error = "Truncated EX_SwitchValue header";
                    return false;
                }
                // Evaluate index expression and cache into a synthetic local slot
                bool idx_end = false;
                if (!DecodeExpression(depth + 1, idx_end)) return false;
                const uint16_t idx_slot = ResolveLocalSlot("__switch_idx_" + std::to_string(src_off));
                {
                    VioScriptInstruction store;
                    store.op = EExprToken::EX_Let;
                    store.source_byte_offset = src_off;
                    store.store_is_instance_prop = false;
                    store.local_slot = idx_slot;
                    Emit(store);
                }

                std::vector<size_t> end_jumps;
                end_jumps.reserve(num_cases);
                for (uint16_t c = 0; c < num_cases; ++c) {
                    VioScriptInstruction load_idx;
                    load_idx.op = EExprToken::EX_LocalVariable;
                    load_idx.source_byte_offset = src_off;
                    load_idx.local_slot = idx_slot;
                    Emit(load_idx);

                    bool case_end = false;
                    if (!DecodeExpression(depth + 1, case_end)) return false;

                    VioScriptInstruction eq;
                    eq.op = EExprToken::EX_Equal;
                    eq.source_byte_offset = src_off;
                    Emit(eq);

                    uint32_t next_case_off = 0;
                    if (!stream.Read(next_case_off)) {
                        error = "Truncated EX_SwitchValue case offset";
                        return false;
                    }

                    VioScriptInstruction jif;
                    jif.op = EExprToken::EX_JumpIfNot;
                    jif.source_byte_offset = src_off;
                    const size_t miss_jump_idx = Emit(jif);

                    bool val_end = false;
                    if (!DecodeExpression(depth + 1, val_end)) return false;

                    VioScriptInstruction jend;
                    jend.op = EExprToken::EX_Jump;
                    jend.source_byte_offset = src_off;
                    end_jumps.push_back(Emit(jend));

                    result.program.instructions[miss_jump_idx].jump_target_index = result.program.instructions.size();
                }

                // Default expression
                bool def_end = false;
                if (!DecodeExpression(depth + 1, def_end)) return false;

                const size_t switch_end_idx = result.program.instructions.size();
                for (size_t ji : end_jumps) {
                    result.program.instructions[ji].jump_target_index = switch_end_idx;
                }
                return true;
            }

            case EVioBinaryOp::EX_DynamicCast:
            case EVioBinaryOp::EX_ObjToInterfaceCast:
            case EVioBinaryOp::EX_InterfaceToObjCast:
            case EVioBinaryOp::EX_CrossInterfaceCast:
            case EVioBinaryOp::EX_MetaCast: {
                std::string cls_name;
                if (!ReadPackageOrNameRef(cls_name)) return false;
                bool obj_end = false;
                if (!DecodeExpression(depth + 1, obj_end)) return false;
                VioScriptInstruction ins;
                ins.op = (op == EVioBinaryOp::EX_MetaCast) ? EExprToken::EX_MetaCast : EExprToken::EX_DynamicCast;
                ins.source_byte_offset = src_off;
                ins.str_val = std::move(cls_name);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_PrimitiveCast: {
                uint8_t conv_token = 0;
                if (!stream.Read(conv_token)) {
                    error = "Truncated EX_PrimitiveCast token";
                    return false;
                }
                bool sub_end = false;
                return DecodeExpression(depth + 1, sub_end);
            }

            case EVioBinaryOp::EX_ArrayConst: {
                uint16_t elem_count = 0;
                while (true) {
                    if (stream.AtEnd()) {
                        error = "Missing EX_EndArrayConst for EX_ArrayConst";
                        return false;
                    }
                    if (static_cast<EVioBinaryOp>(stream.PeekU8()) == EVioBinaryOp::EX_EndArrayConst) {
                        uint8_t end_tok = 0;
                        stream.Read(end_tok);
                        result.op_count++;
                        break;
                    }
                    bool el_end = false;
                    if (!DecodeExpression(depth + 1, el_end)) return false;
                    if (elem_count == 65535u) {
                        error = "Too many elements in EX_ArrayConst";
                        return false;
                    }
                    elem_count++;
                }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_MakeArray;
                ins.source_byte_offset = src_off;
                ins.element_count = elem_count;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_SetArray: {
                bool has_target = false;
                bool is_prop = false;
                uint16_t slot = 0;
                std::string target_name;
                if (!stream.AtEnd()) {
                    const auto peek = static_cast<EVioBinaryOp>(stream.PeekU8());
                    if (peek == EVioBinaryOp::EX_LocalVariable || peek == EVioBinaryOp::EX_LocalOutVariable) {
                        uint8_t tok = 0;
                        stream.Read(tok);
                        result.op_count++;
                        if (!ReadPackageOrNameRef(target_name)) return false;
                        slot = ResolveLocalSlot(target_name);
                        has_target = true;
                        is_prop = false;
                    } else if (peek == EVioBinaryOp::EX_InstanceVariable || peek == EVioBinaryOp::EX_DefaultVariable) {
                        uint8_t tok = 0;
                        stream.Read(tok);
                        result.op_count++;
                        if (!ReadPackageOrNameRef(target_name)) return false;
                        has_target = true;
                        is_prop = true;
                    } else {
                        bool lhs_end = false;
                        if (!DecodeExpression(depth + 1, lhs_end)) return false;
                    }
                }
                uint16_t elem_count = 0;
                while (true) {
                    if (stream.AtEnd()) {
                        error = "Missing EX_EndArrayConst for EX_SetArray";
                        return false;
                    }
                    if (static_cast<EVioBinaryOp>(stream.PeekU8()) == EVioBinaryOp::EX_EndArrayConst) {
                        uint8_t end_tok = 0;
                        stream.Read(end_tok);
                        result.op_count++;
                        break;
                    }
                    bool el_end = false;
                    if (!DecodeExpression(depth + 1, el_end)) return false;
                    if (elem_count == 65535u) {
                        error = "Too many elements in EX_SetArray";
                        return false;
                    }
                    elem_count++;
                }
                VioScriptInstruction mk;
                mk.op = EExprToken::EX_MakeArray;
                mk.source_byte_offset = src_off;
                mk.element_count = elem_count;
                Emit(mk);
                if (has_target) {
                    VioScriptInstruction store;
                    store.op = EExprToken::EX_Let;
                    store.source_byte_offset = src_off;
                    store.store_is_instance_prop = is_prop;
                    store.local_slot = slot;
                    store.str_val = target_name;
                    Emit(store);
                }
                return true;
            }

            case EVioBinaryOp::EX_ArrayGetByRef: {
                bool arr_end = false;
                if (!DecodeExpression(depth + 1, arr_end)) return false;
                bool idx_end = false;
                if (!DecodeExpression(depth + 1, idx_end)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_ArrayGet;
                ins.source_byte_offset = src_off;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_StructConst: {
                std::string struct_name;
                if (!ReadPackageOrNameRef(struct_name)) return false;

                std::vector<std::pair<size_t, size_t>> expr_ranges;
                while (true) {
                    if (stream.AtEnd()) {
                        error = "Missing EX_EndStructConst for EX_StructConst: " + struct_name;
                        return false;
                    }
                    if (static_cast<EVioBinaryOp>(stream.PeekU8()) == EVioBinaryOp::EX_EndStructConst) {
                        uint8_t end_tok = 0;
                        stream.Read(end_tok);
                        result.op_count++;
                        break;
                    }
                    const size_t e_begin = result.program.instructions.size();
                    bool field_end = false;
                    if (!DecodeExpression(depth + 1, field_end)) return false;
                    const size_t e_end = result.program.instructions.size();
                    expr_ranges.push_back({e_begin, e_end});
                }

                // Detect whether stream provided explicit (key_string, value) pairs or positional field values
                bool is_kv_pairs = (!expr_ranges.empty() && (expr_ranges.size() % 2u == 0u));
                if (is_kv_pairs) {
                    for (size_t k = 0; k < expr_ranges.size(); k += 2u) {
                        const auto [b, e] = expr_ranges[k];
                        if (e != b + 1u || result.program.instructions[b].op != EExprToken::EX_StringConst) {
                            is_kv_pairs = false;
                            break;
                        }
                    }
                }

                uint16_t field_count = 0;
                if (is_kv_pairs) {
                    field_count = static_cast<uint16_t>(expr_ranges.size() / 2u);
                } else {
                    // Synthesize positional field keys ("field_0", "field_1", ...) before each value expression
                    if (!expr_ranges.empty()) {
                        const size_t base = expr_ranges.front().first;
                        std::vector<VioScriptInstruction> rebuilt;
                        rebuilt.reserve(result.program.instructions.size() - base + expr_ranges.size());
                        for (size_t k = 0; k < expr_ranges.size(); ++k) {
                            VioScriptInstruction key_ins;
                            key_ins.op = EExprToken::EX_StringConst;
                            key_ins.source_byte_offset = src_off;
                            key_ins.str_val = "field_" + std::to_string(k);
                            rebuilt.push_back(std::move(key_ins));
                            for (size_t idx = expr_ranges[k].first; idx < expr_ranges[k].second; ++idx) {
                                rebuilt.push_back(std::move(result.program.instructions[idx]));
                            }
                        }
                        result.program.instructions.resize(base);
                        for (auto& ins : rebuilt) result.program.instructions.push_back(std::move(ins));
                    }
                    field_count = static_cast<uint16_t>(expr_ranges.size());
                }

                VioScriptInstruction mk;
                mk.op = EExprToken::EX_MakeStruct;
                mk.source_byte_offset = src_off;
                mk.str_val = std::move(struct_name);
                mk.element_count = field_count;
                Emit(mk);
                return true;
            }

            case EVioBinaryOp::EX_StructMemberContext: {
                std::string field_name;
                if (!ReadPackageOrNameRef(field_name)) return false;
                bool struct_end = false;
                if (!DecodeExpression(depth + 1, struct_end)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_StructGetField;
                ins.source_byte_offset = src_off;
                ins.str_val = std::move(field_name);
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_SetSet: {
                uint16_t elem_count = 0;
                while (true) {
                    if (stream.AtEnd()) {
                        error = "Missing EX_EndSet for EX_SetSet";
                        return false;
                    }
                    if (static_cast<EVioBinaryOp>(stream.PeekU8()) == EVioBinaryOp::EX_EndSet) {
                        uint8_t end_tok = 0;
                        stream.Read(end_tok);
                        result.op_count++;
                        break;
                    }
                    bool el_end = false;
                    if (!DecodeExpression(depth + 1, el_end)) return false;
                    elem_count++;
                }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_MakeSet;
                ins.source_byte_offset = src_off;
                ins.element_count = elem_count;
                Emit(ins);
                return true;
            }

            case EVioBinaryOp::EX_SetMap: {
                uint16_t pair_count = 0;
                while (true) {
                    if (stream.AtEnd()) {
                        error = "Missing EX_EndMap for EX_SetMap";
                        return false;
                    }
                    if (static_cast<EVioBinaryOp>(stream.PeekU8()) == EVioBinaryOp::EX_EndMap) {
                        uint8_t end_tok = 0;
                        stream.Read(end_tok);
                        result.op_count++;
                        break;
                    }
                    bool k_end = false;
                    if (!DecodeExpression(depth + 1, k_end)) return false;
                    bool v_end = false;
                    if (!DecodeExpression(depth + 1, v_end)) return false;
                    pair_count++;
                }
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_MakeMap;
                ins.source_byte_offset = src_off;
                ins.element_count = pair_count;
                Emit(ins);
                return true;
            }

            default:
                error = "Unsupported binary graph bytecode opcode: 0x" +
                        std::to_string(static_cast<int>(raw_op));
                return false;
        }
    }
};

// ============================================================================
// File & WAV / .uasset tagged property helpers
// ============================================================================
bool LoadBinaryFile(const std::string& path, std::vector<uint8_t>& out, std::string* out_err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        if (out_err) *out_err = "Failed to open file: " + path;
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz <= 0) {
        if (out_err) *out_err = "Empty file: " + path;
        return false;
    }
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (!f.read(reinterpret_cast<char*>(out.data()), sz)) {
        if (out_err) *out_err = "Failed to read file: " + path;
        return false;
    }
    return true;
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

bool DecodeWavBuffer(const uint8_t* data,
                     size_t size,
                     std::vector<float>& out_pcm,
                     int& out_sample_rate,
                     int& out_channels) {
    if (!data || size < 44u) return false;
    if (std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) return false;

    uint16_t audio_format = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t* pcm_ptr = nullptr;
    uint32_t pcm_bytes = 0;

    size_t offset = 12;
    while (offset + 8 <= size) {
        const uint8_t* hdr = data + offset;
        uint32_t chunk_size = ReadLE32(hdr + 4);
        offset += 8;
        if (offset + chunk_size > size) {
            chunk_size = static_cast<uint32_t>(size - offset);
        }
        if (std::memcmp(hdr, "fmt ", 4) == 0 && chunk_size >= 16) {
            audio_format = ReadLE16(data + offset + 0);
            num_channels = ReadLE16(data + offset + 2);
            sample_rate = ReadLE32(data + offset + 4);
            bits_per_sample = ReadLE16(data + offset + 14);
        } else if (std::memcmp(hdr, "data", 4) == 0) {
            pcm_ptr = data + offset;
            pcm_bytes = chunk_size;
        }
        offset += chunk_size;
        if (chunk_size & 1u) ++offset;
    }

    if (!pcm_ptr || pcm_bytes == 0 || num_channels == 0 || sample_rate == 0) return false;
    if (audio_format == 0x0011 && bits_per_sample == 4) {
        // Clean-room IMA-ADPCM 4-bit decoder
        static constexpr int kIndexTable[16] = {-1,-1,-1,-1,2,4,6,8,-1,-1,-1,-1,2,4,6,8};
        static constexpr int kStepTable[89] = {
            7,8,9,10,11,12,13,14,16,17,19,21,23,25,28,31,34,37,41,45,50,55,60,66,73,80,88,97,107,
            118,130,143,157,173,190,209,230,253,279,307,337,371,408,449,494,544,598,658,724,796,
            876,963,1060,1166,1282,1411,1552,1707,1878,2066,2272,2499,2749,3024,3327,3660,4026,
            4428,4871,5358,5894,6484,7132,7845,8630,9493,10442,11487,12635,13899,15289,16818,
            18500,20350,22385,24623,27086,29794,32767
        };
        int predictor = 0;
        int step_idx = 0;
        size_t pos = 0;
        if (pcm_bytes >= 4u) {
            predictor = static_cast<int16_t>(ReadLE16(pcm_ptr));
            step_idx = std::clamp<int>(pcm_ptr[2], 0, 88);
            pos = 4u;
            out_pcm.clear();
            out_pcm.push_back(static_cast<float>(predictor) / 32768.0f);
        }
        auto decodeNibble = [&](uint8_t nib) {
            int step = kStepTable[step_idx];
            int diff = step >> 3;
            if (nib & 1u) diff += step >> 2;
            if (nib & 2u) diff += step >> 1;
            if (nib & 4u) diff += step;
            if (nib & 8u) predictor -= diff;
            else predictor += diff;
            predictor = std::clamp(predictor, -32768, 32767);
            step_idx = std::clamp(step_idx + kIndexTable[nib & 15u], 0, 88);
            out_pcm.push_back(static_cast<float>(predictor) / 32768.0f);
        };
        for (; pos < pcm_bytes; ++pos) {
            decodeNibble(pcm_ptr[pos] & 0x0Fu);
            decodeNibble((pcm_ptr[pos] >> 4u) & 0x0Fu);
        }
        out_sample_rate = static_cast<int>(sample_rate);
        out_channels = static_cast<int>(num_channels);
        return !out_pcm.empty();
    }
    if (audio_format != 1 && audio_format != 3) return false;
    const size_t bps = bits_per_sample / 8u;
    if (bps == 0) return false;

    const size_t total_samples = pcm_bytes / bps;
    const size_t frames = total_samples / num_channels;
    if (frames == 0) return false;

    out_pcm.resize(frames * num_channels);
    for (size_t i = 0; i < frames * num_channels; ++i) {
        const uint8_t* p = pcm_ptr + i * bps;
        if (audio_format == 3 && bits_per_sample == 32) {
            float f = 0.0f;
            std::memcpy(&f, p, sizeof(float));
            out_pcm[i] = f;
        } else if (audio_format == 1 && bits_per_sample == 8) {
            out_pcm[i] = (static_cast<float>(p[0]) - 128.0f) / 128.0f;
        } else if (audio_format == 1 && bits_per_sample == 16) {
            const int16_t s = static_cast<int16_t>(ReadLE16(p));
            out_pcm[i] = static_cast<float>(s) / 32768.0f;
        } else if (audio_format == 1 && bits_per_sample == 24) {
            int32_t v = static_cast<int32_t>(p[0]) |
                        (static_cast<int32_t>(p[1]) << 8) |
                        (static_cast<int32_t>(p[2]) << 16);
            if (v & 0x800000) v |= ~0xFFFFFF;
            out_pcm[i] = static_cast<float>(v) / 8388608.0f;
        } else if (audio_format == 1 && bits_per_sample == 32) {
            const int32_t s = static_cast<int32_t>(ReadLE32(p));
            out_pcm[i] = static_cast<float>(static_cast<double>(s) / 2147483648.0);
        } else {
            return false;
        }
    }

    out_sample_rate = static_cast<int>(sample_rate);
    out_channels = static_cast<int>(num_channels);
    return true;
}

bool FindAndDecodeEmbeddedWav(const uint8_t* data,
                              size_t size,
                              std::vector<float>& out_pcm,
                              int& out_sample_rate,
                              int& out_channels) {
    if (!data || size < 44u) return false;
    for (size_t i = 0; i + 44u <= size; ++i) {
        if (data[i] == 'R' && data[i + 1] == 'I' && data[i + 2] == 'F' && data[i + 3] == 'F' &&
            data[i + 8] == 'W' && data[i + 9] == 'A' && data[i + 10] == 'V' && data[i + 11] == 'E') {
            if (DecodeWavBuffer(data + i, size - i, out_pcm, out_sample_rate, out_channels)) {
                return true;
            }
        }
    }
    return false;
}

// Delegates directly to full clean-room Ogg Vorbis I / Opus audio decoder (no placeholder!)
bool FindAndParseEmbeddedOgg(const uint8_t* data,
                             size_t size,
                             std::vector<float>& out_pcm,
                             int& out_sample_rate,
                             int& out_channels) {
    return FindAndDecodeEmbeddedOggAudio(data, size, out_pcm, out_sample_rate, out_channels);
}

struct SimplePropTag {
    std::string name;
    std::string type_name;
    int32_t size = 0;
    int32_t array_index = 0;
    size_t value_offset = 0;
    bool bool_val = false;
};

bool SkipPropTypeNode(ByteStream& r, const std::vector<std::string>& names, std::string& out_root, int depth = 0) {
    if (depth > 16 || !r.Ok(12)) return false;
    const std::string tname = r.ReadFName(names);
    if (depth == 0) out_root = tname;
    int32_t inner_cnt = 0;
    if (!r.Read(inner_cnt) || inner_cnt < 0 || inner_cnt > 16) return false;
    for (int32_t i = 0; i < inner_cnt; ++i) {
        std::string dummy;
        if (!SkipPropTypeNode(r, names, dummy, depth + 1)) return false;
    }
    return true;
}

size_t ParseUAssetTaggedProps(const uint8_t* data,
                              size_t start,
                              size_t end,
                              const std::vector<std::string>& names,
                              std::vector<SimplePropTag>& out_props,
                              bool skip_overridable_byte) {
    out_props.clear();
    if (start >= end) return start;
    ByteStream r(data, end, start);
    if (skip_overridable_byte) {
        if (!r.Ok(1)) return start;
        r.Skip(1);
    }
    while (r.Pos() + 8 <= end) {
        const std::string pname = r.ReadFName(names);
        if (pname.empty() || pname == "None") break;
        SimplePropTag tag;
        tag.name = pname;
        if (!SkipPropTypeNode(r, names, tag.type_name)) break;
        uint8_t flags = 0;
        if (!r.Read(tag.size) || !r.Read(flags) || tag.size < 0) break;
        if (flags & 0x01) {
            if (!r.Read(tag.array_index)) break;
        }
        if (flags & 0x02) r.Skip(16);
        if (flags & 0x04) {
            uint8_t ext = 0;
            if (!r.Read(ext)) break;
            if (ext & 0x02) r.Skip(1);
        }
        tag.bool_val = (flags & 0x10) != 0;
        tag.value_offset = r.Pos();
        if (r.Pos() + static_cast<size_t>(tag.size) > end) break;
        r.Skip(static_cast<size_t>(tag.size));
        out_props.push_back(std::move(tag));
    }
    return r.Pos();
}

size_t ParseClassicUE4TaggedProps(const uint8_t* data,
                                  size_t start,
                                  size_t end,
                                  const std::vector<std::string>& names,
                                  std::vector<SimplePropTag>& out_props) {
    out_props.clear();
    if (start >= end) return start;
    ByteStream r(data, end, start);
    while (r.Pos() + 8 <= end) {
        const std::string pname = r.ReadFName(names);
        if (pname.empty() || pname == "None") break;
        const std::string tname = r.ReadFName(names);
        if (tname.size() < 8u || tname.compare(tname.size() - 8u, 8u, "Property") != 0) {
            return start;
        }
        SimplePropTag tag;
        tag.name = pname;
        tag.type_name = tname;
        if (!r.Read(tag.size) || !r.Read(tag.array_index) || tag.size < 0) return start;

        if (tname == "StructProperty") {
            r.ReadFName(names); // StructName
            r.Skip(16);         // StructGuid
        } else if (tname == "BoolProperty") {
            uint8_t bv = 0;
            if (!r.Read(bv)) return start;
            tag.bool_val = (bv != 0u);
        } else if (tname == "ByteProperty" || tname == "EnumProperty") {
            r.ReadFName(names); // EnumName
        } else if (tname == "ArrayProperty" || tname == "SetProperty") {
            r.ReadFName(names); // InnerType
        } else if (tname == "MapProperty") {
            r.ReadFName(names); // KeyType
            r.ReadFName(names); // ValueType
        }

        uint8_t has_guid = 0;
        if (!r.Read(has_guid)) return start;
        if (has_guid != 0u) r.Skip(16);

        tag.value_offset = r.Pos();
        if (r.Pos() + static_cast<size_t>(tag.size) > end) return start;
        r.Skip(static_cast<size_t>(tag.size));
        out_props.push_back(std::move(tag));
    }
    return r.Pos();
}

bool DecodeAndTranslateGraphBytecodeInternal(const uint8_t* bytes,
                                             size_t size,
                                             const std::vector<std::string>& name_table,
                                             const std::vector<UAssetImport>* imports,
                                             const std::vector<UAssetExport>* exports,
                                             bool tolerant_package_refs,
                                             FDecodedBytecodeResult& out) {
    out = FDecodedBytecodeResult{};
    out.decode_id = Uuid7::New();
    out.program.program_id = Uuid7::New();

    if (!bytes || size == 0) {
        out.error = "Empty bytecode buffer";
        return false;
    }

    DecoderContext ctx(bytes, size, name_table, out, imports, exports, tolerant_package_refs);

    bool hit_end = false;
    while (!ctx.stream.AtEnd() && !hit_end) {
        if (!ctx.DecodeExpression(0, hit_end)) {
            out.error = ctx.error;
            return false;
        }
    }

    ctx.byte_to_instr[ctx.stream.Pos()] = out.program.instructions.size();
    ctx.byte_to_instr[size] = out.program.instructions.size();

    if (out.program.instructions.empty() ||
        out.program.instructions.back().op != EExprToken::EX_EndOfScript) {
        VioScriptInstruction end_ins;
        end_ins.op = EExprToken::EX_EndOfScript;
        end_ins.source_byte_offset = static_cast<uint32_t>(ctx.stream.Pos());
        out.program.instructions.push_back(end_ins);
    }

    for (const auto& jp : ctx.pending_jumps) {
        auto it = ctx.byte_to_instr.find(static_cast<size_t>(jp.target_byte_offset));
        if (it == ctx.byte_to_instr.end()) {
            if (tolerant_package_refs) {
                // Clamp unresolved targets in serialized script streams to the end-of-script instruction
                out.program.instructions[jp.instruction_index].jump_target_index =
                    out.program.instructions.size() - 1u;
                continue;
            }
            out.error = "Unresolved jump target byte offset: " + std::to_string(jp.target_byte_offset);
            return false;
        }
        out.program.instructions[jp.instruction_index].jump_target_index = it->second;
    }

    if (!out.program.CompileToBytecode(&out.error)) {
        return false;
    }

    out.ok = true;
    return true;
}

// Parse UE 5.x FMovieSceneFloatChannel binary payload:
//   uint8 PreInfinityExtrap, uint8 PostInfinityExtrap
//   int32 TimesElemSize (4), int32 TimesCount, TimesCount * TimesElemSize bytes
//   int32 ValuesElemSize (28), int32 ValuesCount, ValuesCount * ValuesElemSize bytes (float Value at offset +0)
//   float DefaultValue (optional if remaining >= 4)
bool ParseMovieSceneFloatChannel(const uint8_t* data, size_t size,
                                 std::vector<float>& out_values, float& out_default) {
    out_values.clear();
    if (!data || size < 18u) return false;
    ByteStream s(data, size, 0);
    uint8_t pre_ext = 0, post_ext = 0;
    int32_t t_esz = 0, t_cnt = 0;
    if (!s.Read(pre_ext) || !s.Read(post_ext) || !s.Read(t_esz) || !s.Read(t_cnt)) return false;
    if (t_esz < 0 || t_esz > 64 || t_cnt < 0 || t_cnt > 1000000) return false;
    size_t t_bytes = static_cast<size_t>(t_esz) * static_cast<size_t>(t_cnt);
    if (!s.Ok(t_bytes + 8u)) return false;
    s.Skip(t_bytes);

    int32_t v_esz = 0, v_cnt = 0;
    if (!s.Read(v_esz) || !s.Read(v_cnt)) return false;
    if (v_esz < 4 || v_esz > 128 || v_cnt < 0 || v_cnt > 1000000) return false;
    size_t v_bytes = static_cast<size_t>(v_esz) * static_cast<size_t>(v_cnt);
    if (!s.Ok(v_bytes)) return false;

    out_values.reserve(static_cast<size_t>(v_cnt));
    for (int32_t i = 0; i < v_cnt; ++i) {
        float val = 0.0f;
        std::memcpy(&val, s.Data() + s.Pos() + static_cast<size_t>(i) * static_cast<size_t>(v_esz), 4);
        out_values.push_back(std::isfinite(val) ? val : 0.0f);
    }
    s.Skip(v_bytes);

    if (s.Ok(4u)) {
        float def_v = out_default;
        if (s.Read(def_v) && std::isfinite(def_v)) out_default = def_v;
    } else if (!out_values.empty()) {
        out_default = out_values[0];
    }
    return true;
}

bool ParseControlRigAnimSection(const std::vector<uint8_t>& bytes,
                                const ParsedUAsset& parsed,
                                UAnimSequence* anim) {
    if (!anim) return false;
    const bool is_modern = (parsed.package_format_version >= 1012);
    auto parsePropsFlex = [&](size_t start, size_t end, std::vector<SimplePropTag>& out, bool allow_overridable) -> size_t {
        if (is_modern) {
            if (allow_overridable) {
                size_t p = ParseUAssetTaggedProps(bytes.data(), start, end, parsed.names, out, true);
                if (!out.empty()) return p;
            }
            size_t p = ParseUAssetTaggedProps(bytes.data(), start, end, parsed.names, out, false);
            if (!out.empty()) return p;
        }
        size_t pc = ParseClassicUE4TaggedProps(bytes.data(), start, end, parsed.names, out);
        if (!out.empty()) return pc;
        if (!is_modern) {
            size_t pm = ParseUAssetTaggedProps(bytes.data(), start, end, parsed.names, out, false);
            if (!out.empty()) return pm;
        }
        return start;
    };

    for (const auto& exp : parsed.exports) {
        if (exp.class_name != "MovieSceneControlRigParameterSection") continue;
        const size_t s0 = static_cast<size_t>(exp.serial_offset);
        const size_t s1 = s0 + static_cast<size_t>(exp.serial_size);
        if (s1 > bytes.size() || s0 >= s1) continue;

        std::vector<SimplePropTag> props;
        parsePropsFlex(s0, s1, props, true);

        for (const auto& pr : props) {
            if (pr.name != "TransformParameterNamesAndCurves" || pr.size < 4) continue;
            const size_t arr_start = pr.value_offset;
            const size_t arr_end = pr.value_offset + static_cast<size_t>(pr.size);
            if (arr_end > bytes.size()) continue;

            int32_t count = 0;
            std::memcpy(&count, bytes.data() + arr_start, 4);
            if (count <= 0 || count > 4096) continue;

            size_t cur = arr_start + 4u;
            // UE 5.0-5.3 classic ArrayProperty<StructProperty> embeds an inner FPropertyTag header right after count
            if (!is_modern && cur + 24u < arr_end) {
                ByteStream ir(bytes.data(), arr_end, cur);
                std::string inner_pname = ir.ReadFName(parsed.names);
                std::string inner_tname = ir.ReadFName(parsed.names);
                if (inner_tname == "StructProperty") {
                    int32_t inner_sz = 0, inner_idx = 0;
                    if (ir.Read(inner_sz) && ir.Read(inner_idx)) {
                        (void)ir.ReadFName(parsed.names); // StructName
                        ir.Skip(16);                      // StructGuid
                        uint8_t has_guid = 0;
                        if (ir.Read(has_guid)) {
                            if (has_guid != 0u) ir.Skip(16);
                            if (ir.Pos() < arr_end) cur = ir.Pos();
                        }
                    }
                }
            }

            TArray<FRawAnimSequenceTrack> tracks;
            for (int32_t ei = 0; ei < count && cur < arr_end; ++ei) {
                std::vector<SimplePropTag> eprops;
                size_t next_cur = parsePropsFlex(cur, arr_end, eprops, false);
                if (next_cur <= cur) break;
                cur = next_cur;

                std::string bone_name;
                std::vector<float> t_ch[3], r_ch[3], s_ch[3];
                float t_def[3] = {0.f, 0.f, 0.f};
                float r_def[3] = {0.f, 0.f, 0.f};
                float s_def[3] = {1.f, 1.f, 1.f};
                int t_seen = 0, r_seen = 0, s_seen = 0;

                for (const auto& ep : eprops) {
                    if (ep.name == "ParameterName" && ep.size >= 8) {
                        ByteStream nr(bytes.data(), arr_end, ep.value_offset);
                        bone_name = nr.ReadFName(parsed.names);
                    } else if (ep.name == "Translation" && ep.size >= 18) {
                        int idx = (ep.array_index >= 0 && ep.array_index < 3) ? ep.array_index : std::min(t_seen, 2);
                        t_seen++;
                        ParseMovieSceneFloatChannel(bytes.data() + ep.value_offset, static_cast<size_t>(ep.size),
                                                    t_ch[idx], t_def[idx]);
                    } else if (ep.name == "Rotation" && ep.size >= 18) {
                        int idx = (ep.array_index >= 0 && ep.array_index < 3) ? ep.array_index : std::min(r_seen, 2);
                        r_seen++;
                        ParseMovieSceneFloatChannel(bytes.data() + ep.value_offset, static_cast<size_t>(ep.size),
                                                    r_ch[idx], r_def[idx]);
                    } else if (ep.name == "Scale" && ep.size >= 18) {
                        int idx = (ep.array_index >= 0 && ep.array_index < 3) ? ep.array_index : std::min(s_seen, 2);
                        s_seen++;
                        ParseMovieSceneFloatChannel(bytes.data() + ep.value_offset, static_cast<size_t>(ep.size),
                                                    s_ch[idx], s_def[idx]);
                    }
                }

                if (bone_name.empty()) continue;
                static const std::string kCtrlSuffix = "_CONTROL";
                if (bone_name.size() > kCtrlSuffix.size() &&
                    bone_name.compare(bone_name.size() - kCtrlSuffix.size(), kCtrlSuffix.size(), kCtrlSuffix) == 0) {
                    bone_name.resize(bone_name.size() - kCtrlSuffix.size());
                }

                size_t nkeys = 1u;
                for (int c = 0; c < 3; ++c) {
                    nkeys = std::max(nkeys, t_ch[c].size());
                    nkeys = std::max(nkeys, r_ch[c].size());
                    nkeys = std::max(nkeys, s_ch[c].size());
                }

                auto sampleCh = [](const std::vector<float>& ch, float def_v, size_t k) -> float {
                    if (ch.empty()) return def_v;
                    return (k < ch.size()) ? ch[k] : ch.back();
                };

                FRawAnimSequenceTrack tr;
                tr.BoneName = FName(bone_name.c_str());
                tr.PosKeys.Reserve(static_cast<int32>(nkeys));
                tr.RotKeys.Reserve(static_cast<int32>(nkeys));
                tr.ScaleKeys.Reserve(static_cast<int32>(nkeys));
                for (size_t k = 0; k < nkeys; ++k) {
                    float tx = sampleCh(t_ch[0], t_def[0], k);
                    float ty = sampleCh(t_ch[1], t_def[1], k);
                    float tz = sampleCh(t_ch[2], t_def[2], k);
                    float rx = sampleCh(r_ch[0], r_def[0], k);
                    float ry = sampleCh(r_ch[1], r_def[1], k);
                    float rz = sampleCh(r_ch[2], r_def[2], k);
                    float sx = sampleCh(s_ch[0], s_def[0], k);
                    float sy = sampleCh(s_ch[1], s_def[1], k);
                    float sz = sampleCh(s_ch[2], s_def[2], k);
                    tr.PosKeys.Add(FVector(tx, ty, tz));
                    tr.RotKeys.Add(FRotator(ry, rz, rx).Quaternion().GetNormalized());
                    tr.ScaleKeys.Add(FVector(sx, sy, sz));
                }
                tracks.Add(std::move(tr));
            }

            if (!tracks.IsEmpty()) {
                anim->BoneTracks = std::move(tracks);
                return true;
            }
        }
    }
    return false;
}

bool LocatePackageTrailerPayloadsBase(const std::vector<uint8_t>& bytes,
                                      const ParsedUAsset& parsed,
                                      size_t& out_payloads_base) {
    size_t end_of_exports = static_cast<size_t>(parsed.total_header_size);
    for (const auto& exp : parsed.exports) {
        const size_t eend = static_cast<size_t>(exp.serial_offset + exp.serial_size);
        if (eend > end_of_exports) end_of_exports = eend;
    }
    const size_t trailer_pos = end_of_exports + 4u;
    if (trailer_pos + 24u > bytes.size()) return false;
    uint64_t ttag = 0;
    std::memcpy(&ttag, bytes.data() + trailer_pos, 8);
    if (ttag != 0xD1C43B2E80A5F697ULL) return false;
    uint32_t hlen = 0;
    std::memcpy(&hlen, bytes.data() + trailer_pos + 12u, 4);
    out_payloads_base = trailer_pos + static_cast<size_t>(hlen);
    return out_payloads_base <= bytes.size();
}

bool ExtractTrailerEntryBytes(const std::vector<uint8_t>& file_bytes,
                              size_t payloads_base,
                              const UAssetTrailerEntry& ent,
                              std::vector<uint8_t>& out_raw) {
    const size_t off = payloads_base + static_cast<size_t>(ent.offset);
    const size_t csz = static_cast<size_t>(ent.compressed_size);
    if (off + csz > file_bytes.size()) return false;
    if (csz >= 4u &&
        file_bytes[off] == 0xB7 && file_bytes[off + 1] == 0x75 &&
        file_bytes[off + 2] == 0x63 && file_bytes[off + 3] == 0x62) {
        return DecompressCompressedBuffer(file_bytes.data() + off, csz, out_raw, nullptr, true, nullptr);
    }
    out_raw.assign(file_bytes.data() + off, file_bytes.data() + off + csz);
    return true;
}

// Decodes a compact "VANI" animation track payload:
//   magic[4] = "VANI"
//   float sequence_length
//   uint32 track_count
//   for each track:
//     uint32 name_len, char name[name_len]
//     uint32 pos_count, float[3 * pos_count]
//     uint32 rot_count, float[4 * rot_count] (x, y, z, w)
//     uint32 scale_count, float[3 * scale_count]
bool ParseVaniTrackChunk(const uint8_t* data, size_t size, UAnimSequence* anim) {
    if (!data || !anim || size < 12u) return false;
    for (size_t start = 0; start + 12u <= size; ++start) {
        if (std::memcmp(data + start, "VANI", 4) != 0) continue;
        ByteStream s(data, size, start + 4u);
        float seq_len = 0.0f;
        uint32_t track_count = 0;
        if (!s.Read(seq_len) || !s.Read(track_count) || track_count > 10000u) continue;
        if (seq_len > 1e-5f) anim->SequenceLength = seq_len;

        TArray<FRawAnimSequenceTrack> tracks;
        bool ok = true;
        for (uint32_t t = 0; t < track_count; ++t) {
            uint32_t nlen = 0;
            if (!s.Read(nlen) || nlen > 1024u || !s.Ok(nlen)) { ok = false; break; }
            std::string bname(reinterpret_cast<const char*>(s.Data() + s.Pos()), nlen);
            s.Skip(nlen);

            FRawAnimSequenceTrack tr;
            tr.BoneName = FName(bname.c_str());

            uint32_t pcnt = 0;
            if (!s.Read(pcnt) || pcnt > 1000000u) { ok = false; break; }
            for (uint32_t i = 0; i < pcnt; ++i) {
                float x = 0.f, y = 0.f, z = 0.f;
                if (!s.Read(x) || !s.Read(y) || !s.Read(z)) { ok = false; break; }
                tr.PosKeys.Add(FVector(x, y, z));
            }
            if (!ok) break;

            uint32_t rcnt = 0;
            if (!s.Read(rcnt) || rcnt > 1000000u) { ok = false; break; }
            for (uint32_t i = 0; i < rcnt; ++i) {
                float x = 0.f, y = 0.f, z = 0.f, w = 1.f;
                if (!s.Read(x) || !s.Read(y) || !s.Read(z) || !s.Read(w)) { ok = false; break; }
                tr.RotKeys.Add(FQuat(x, y, z, w).GetNormalized());
            }
            if (!ok) break;

            uint32_t scnt = 0;
            if (!s.Read(scnt) || scnt > 1000000u) { ok = false; break; }
            for (uint32_t i = 0; i < scnt; ++i) {
                float x = 1.f, y = 1.f, z = 1.f;
                if (!s.Read(x) || !s.Read(y) || !s.Read(z)) { ok = false; break; }
                tr.ScaleKeys.Add(FVector(x, y, z));
            }
            if (!ok) break;

            tracks.Add(std::move(tr));
        }

        if (ok) {
            anim->BoneTracks = std::move(tracks);
            return true;
        }
    }
    return false;
}

} // namespace

// ============================================================================
// VioScriptProgram
// ============================================================================
bool VioScriptProgram::CompileToBytecode(std::string* out_error) {
    FVioScriptBytecodeBuilder builder;
    std::vector<uint32_t> instr_byte_offsets(instructions.size() + 1u, 0u);
    std::vector<std::pair<uint32_t, size_t>> jump_patches;
    source_offset_to_vm_pc.clear();

    for (size_t i = 0; i < instructions.size(); ++i) {
        instr_byte_offsets[i] = builder.CurrentOffset();
        const auto& ins = instructions[i];
        if (source_offset_to_vm_pc.find(ins.source_byte_offset) == source_offset_to_vm_pc.end()) {
            source_offset_to_vm_pc[ins.source_byte_offset] = instr_byte_offsets[i];
        }

        switch (ins.op) {
            case EExprToken::EX_EndOfScript:
                builder.EmitEnd();
                break;
            case EExprToken::EX_Return:
                builder.EmitReturn();
                break;
            case EExprToken::EX_Jump: {
                uint32_t patch = builder.EmitJump(0u);
                jump_patches.push_back({patch, ins.jump_target_index});
                break;
            }
            case EExprToken::EX_JumpIfNot: {
                uint32_t patch = builder.EmitJumpIfNot(0u);
                jump_patches.push_back({patch, ins.jump_target_index});
                break;
            }
            case EExprToken::EX_Let:
                if (ins.store_is_instance_prop) {
                    builder.EmitStoreProp(ins.str_val.c_str());
                } else {
                    builder.EmitStoreLocal(ins.local_slot);
                }
                break;
            case EExprToken::EX_LocalVariable:
                builder.EmitLoadLocal(ins.local_slot);
                break;
            case EExprToken::EX_InstanceVariable:
                builder.EmitLoadProp(ins.str_val.c_str());
                break;
            case EExprToken::EX_IntConst:
                builder.EmitIntConst(ins.int_val);
                break;
            case EExprToken::EX_FloatConst:
                builder.EmitFloatConst(ins.float_val);
                break;
            case EExprToken::EX_DoubleConst:
                builder.EmitDoubleConst(ins.double_val);
                break;
            case EExprToken::EX_StringConst:
                builder.EmitStringConst(ins.str_val.c_str());
                break;
            case EExprToken::EX_BoolTrue:
                builder.EmitBool(true);
                break;
            case EExprToken::EX_BoolFalse:
                builder.EmitBool(false);
                break;
            case EExprToken::EX_Add:
                builder.EmitAdd();
                break;
            case EExprToken::EX_Sub:
                builder.EmitSub();
                break;
            case EExprToken::EX_Mul:
                builder.EmitMul();
                break;
            case EExprToken::EX_Div:
                builder.EmitDiv();
                break;
            case EExprToken::EX_Less:
                builder.EmitLess();
                break;
            case EExprToken::EX_Greater:
                builder.EmitGreater();
                break;
            case EExprToken::EX_Equal:
                builder.EmitEqual();
                break;
            case EExprToken::EX_Not:
                builder.EmitNot();
                break;
            case EExprToken::EX_CallNative:
                builder.EmitCallNative(ins.str_val.c_str(), ins.arg_count);
                break;
            case EExprToken::EX_CallScript:
                builder.EmitCallScript(ins.str_val.c_str(), ins.arg_count);
                break;
            case EExprToken::EX_SetActorLocation:
                builder.EmitSetActorLocation();
                break;
            case EExprToken::EX_VectorConst:
                builder.EmitVectorConst(ins.vector_val);
                break;
            case EExprToken::EX_PushExecFlow: {
                uint32_t patch = builder.EmitPushExecFlow(0u);
                jump_patches.push_back({patch, ins.jump_target_index});
                break;
            }
            case EExprToken::EX_PopExecFlow:
                builder.EmitPopExecFlow();
                break;
            case EExprToken::EX_PopExecFlowIfNot:
                builder.EmitPopExecFlowIfNot();
                break;
            case EExprToken::EX_ComputedJump:
                builder.EmitComputedJump();
                break;
            case EExprToken::EX_Self:
                builder.EmitSelf();
                break;
            case EExprToken::EX_PushContext:
                builder.EmitPushContext();
                break;
            case EExprToken::EX_PopContext:
                builder.EmitPopContext();
                break;
            case EExprToken::EX_DynamicCast:
                builder.EmitDynamicCast(ins.str_val);
                break;
            case EExprToken::EX_MakeArray:
                builder.EmitMakeArray(ins.element_count);
                break;
            case EExprToken::EX_ArrayGet:
                builder.EmitArrayGet();
                break;
            case EExprToken::EX_MakeStruct:
                builder.EmitMakeStruct(ins.str_val, ins.element_count);
                break;
            case EExprToken::EX_StructGetField:
                builder.EmitStructGetField(ins.str_val);
                break;
            case EExprToken::EX_BroadcastDispatcher:
                builder.EmitBroadcastDispatcher(ins.str_val, ins.arg_count);
                break;
            case EExprToken::EX_ArrayAdd:
                builder.EmitArrayAdd();
                break;
            case EExprToken::EX_ArrayRemove:
                builder.EmitArrayRemove();
                break;
            case EExprToken::EX_ArrayClear:
                builder.EmitArrayClear();
                break;
            case EExprToken::EX_ArrayFind:
                builder.EmitArrayFind();
                break;
            case EExprToken::EX_ArrayLength:
                builder.EmitArrayLength();
                break;
            case EExprToken::EX_MakeMap:
                builder.EmitMakeMap(ins.element_count);
                break;
            case EExprToken::EX_MapAdd:
                builder.EmitMapAdd();
                break;
            case EExprToken::EX_MapFind:
                builder.EmitMapFind();
                break;
            case EExprToken::EX_MapRemove:
                builder.EmitMapRemove();
                break;
            case EExprToken::EX_MakeSet:
                builder.EmitMakeSet(ins.element_count);
                break;
            case EExprToken::EX_SetAdd:
                builder.EmitSetAdd();
                break;
            case EExprToken::EX_SetContains:
                builder.EmitSetContains();
                break;
            case EExprToken::EX_StructSetField:
                builder.EmitStructSetField(ins.str_val);
                break;
            case EExprToken::EX_MetaCast:
                builder.EmitMetaCast(ins.str_val);
                break;
        }
    }
    instr_byte_offsets[instructions.size()] = builder.CurrentOffset();

    for (const auto& [patch_offset, target_idx] : jump_patches) {
        if (target_idx > instructions.size()) {
            if (out_error) *out_error = "Jump target instruction index out of bounds";
            return false;
        }
        builder.PatchJump(patch_offset, instr_byte_offsets[target_idx]);
    }

    bytecode = builder.Build();
    return true;
}

UFunction VioScriptProgram::BuildFunction(FName func_name) const {
    UFunction fn;
    fn.FunctionId = Uuid7::New();
    fn.Name = func_name;
    fn.Script = bytecode;
    return fn;
}

bool VioScriptProgram::ExecuteOnVM(UObject* context,
                                   FVioScriptValue* out_return,
                                   const std::vector<FVioScriptValue>& args) const {
    UFunction fn = BuildFunction();
    return VioScriptVM::Get().ExecuteFunction(context, &fn, out_return, args);
}

bool VioScriptProgram::ExecuteOnVMAtOffset(UObject* context,
                                           uint32_t source_byte_offset,
                                           FVioScriptValue* out_return,
                                           const std::vector<FVioScriptValue>& args) const {
    uint32_t vm_pc = 0u;
    auto it = source_offset_to_vm_pc.find(source_byte_offset);
    if (it != source_offset_to_vm_pc.end()) {
        vm_pc = it->second;
    } else if (source_byte_offset > 0u) {
        // Fallback: pick nearest compiled instruction at or after source_byte_offset
        uint32_t best_src = UINT32_MAX;
        for (const auto& [src_off, pc] : source_offset_to_vm_pc) {
            if (src_off >= source_byte_offset && src_off < best_src) {
                best_src = src_off;
                vm_pc = pc;
            }
        }
    }
    UFunction fn = BuildFunction();
    return VioScriptVM::Get().ExecuteFunctionAtPC(context, &fn, vm_pc, out_return, args);
}

// ============================================================================
// Binary Graph Script Bytecode Decoder & Translator
// ============================================================================
bool DecodeAndTranslateGraphBytecode(const uint8_t* bytes,
                                     size_t size,
                                     const std::vector<std::string>& name_table,
                                     FDecodedBytecodeResult& out) {
    return DecodeAndTranslateGraphBytecodeInternal(bytes, size, name_table, nullptr, nullptr, false, out);
}

// ============================================================================
// .uasset AnimSequence Extractor
// ============================================================================
bool ExtractUAssetAnimSequence(const std::string& file_path,
                               UAnimSequence*& out_anim,
                               std::string* out_error) {
    out_anim = nullptr;

    std::vector<uint8_t> bytes;
    if (!LoadBinaryFile(file_path, bytes, out_error)) {
        return false;
    }

    ParsedUAsset parsed;
    if (!LoadUAssetFile(file_path, parsed, false, out_error)) {
        return false;
    }

    const UAssetExport* anim_exp = nullptr;
    for (const auto& exp : parsed.exports) {
        if (exp.class_name == "AnimSequence" || exp.class_name == "AnimSequenceBase") {
            anim_exp = &exp;
            break;
        }
    }
    if (!anim_exp) {
        if (out_error) *out_error = "No AnimSequence export found in uasset: " + file_path;
        return false;
    }

    const size_t s0 = static_cast<size_t>(anim_exp->serial_offset);
    const size_t s1 = s0 + static_cast<size_t>(anim_exp->serial_size);
    if (s1 > bytes.size()) {
        if (out_error) *out_error = "AnimSequence export range exceeds file bounds";
        return false;
    }

    std::string anim_name = !anim_exp->object_name.empty()
        ? anim_exp->object_name
        : fs::path(file_path).stem().string();
    auto* anim = NewObject<UAnimSequence>(nullptr, FName(anim_name.c_str()));

    // Parse tagged metadata properties (try with and without overridable serialization byte)
    std::vector<SimplePropTag> props;
    ParseUAssetTaggedProps(bytes.data(), s0, s1, parsed.names, props, true);
    if (props.empty()) {
        ParseUAssetTaggedProps(bytes.data(), s0, s1, parsed.names, props, false);
    }
    bool got_seq_len = false;
    for (const auto& pr : props) {
        if ((pr.name == "SequenceLength" || pr.name == "PlayLength") && pr.size == 4) {
            float v = 1.0f;
            std::memcpy(&v, bytes.data() + pr.value_offset, 4);
            if (v > 0.0f) { anim->SequenceLength = v; got_seq_len = true; }
        } else if (pr.name == "RateScale" && pr.size == 4) {
            float v = 1.0f;
            std::memcpy(&v, bytes.data() + pr.value_offset, 4);
            if (v > 0.0f) anim->RateScale = v;
        } else if (pr.name == "bLooping") {
            anim->bLooping = pr.bool_val;
        }
    }
    if (!got_seq_len) {
        for (const auto& exp : parsed.exports) {
            if (exp.class_name != "AnimDataModel") continue;
            const size_t ds0 = static_cast<size_t>(exp.serial_offset);
            const size_t ds1 = ds0 + static_cast<size_t>(exp.serial_size);
            if (ds1 > bytes.size() || ds0 >= ds1) continue;
            std::vector<SimplePropTag> dprops;
            ParseUAssetTaggedProps(bytes.data(), ds0, ds1, parsed.names, dprops, true);
            for (const auto& dp : dprops) {
                if (dp.name == "PlayLength" && dp.size == 4) {
                    float v = 1.0f;
                    std::memcpy(&v, bytes.data() + dp.value_offset, 4);
                    if (v > 0.0f) { anim->SequenceLength = v; got_seq_len = true; }
                }
            }
            if (got_seq_len) break;
        }
    }

    // Attempt to parse compact VANI track payload, embedded ACL v2.0/v2.1 compressed_tracks,
    // and UE 5.0-5.9 MovieSceneControlRigParameterSection float channels
    bool got_tracks = false;
    std::vector<std::string> candidate_bones;
    for (const auto& nm : parsed.names) {
        if (nm.size() > 8 && nm.compare(nm.size() - 8, 8, "_CONTROL") == 0) {
            candidate_bones.push_back(nm.substr(0, nm.size() - 8));
        }
    }
    size_t payloads_base = 0;
    if (!parsed.trailer_entries.empty() && LocatePackageTrailerPayloadsBase(bytes, parsed, payloads_base)) {
        for (const auto& ent : parsed.trailer_entries) {
            std::vector<uint8_t> raw;
            if (ExtractTrailerEntryBytes(bytes, payloads_base, ent, raw)) {
                if (ParseVaniTrackChunk(raw.data(), raw.size(), anim) ||
                    ScanAndDecodeEmbeddedAcl(raw.data(), raw.size(), candidate_bones, anim)) {
                    got_tracks = true;
                    break;
                }
            }
        }
    }
    if (!got_tracks) {
        got_tracks = ParseVaniTrackChunk(bytes.data() + s0, s1 - s0, anim);
    }
    if (!got_tracks) {
        got_tracks = ScanAndDecodeEmbeddedAcl(bytes.data() + s0, s1 - s0, candidate_bones, anim);
    }
    if (!got_tracks) {
        got_tracks = ParseControlRigAnimSection(bytes, parsed, anim);
    }

    out_anim = anim;
    return true;
}

// ============================================================================
// .uasset BlendSpace Extractor
// ============================================================================
bool ExtractUAssetBlendSpace(const std::string& file_path,
                             UBlendSpace*& out_blendspace,
                             std::string* out_error) {
    out_blendspace = nullptr;
    std::vector<uint8_t> bytes;
    if (!LoadBinaryFile(file_path, bytes, out_error)) return false;

    ParsedUAsset parsed;
    if (!LoadUAssetFile(file_path, parsed, false, out_error)) return false;

    const UAssetExport* bs_exp = nullptr;
    for (const auto& exp : parsed.exports) {
        if (exp.class_name == "BlendSpace" || exp.class_name == "BlendSpace1D" ||
            exp.class_name == "AimOffsetBlendSpace" || exp.class_name == "AimOffsetBlendSpace1D") {
            bs_exp = &exp;
            break;
        }
    }
    if (!bs_exp) {
        if (out_error) *out_error = "No BlendSpace export found in: " + file_path;
        return false;
    }

    std::string bs_name = !bs_exp->object_name.empty() ? bs_exp->object_name : fs::path(file_path).stem().string();
    auto* bs = NewObject<UBlendSpace>(nullptr, FName(bs_name.c_str()));

    auto resolveImportPath = [&](int32_t pkg_idx) -> std::string {
        if (pkg_idx >= 0) return {};
        int32_t ii = -pkg_idx - 1;
        if (ii < 0 || static_cast<size_t>(ii) >= parsed.imports.size()) return {};
        const auto& imp = parsed.imports[static_cast<size_t>(ii)];
        if (imp.outer_index < 0) {
            int32_t oi = -imp.outer_index - 1;
            if (oi >= 0 && static_cast<size_t>(oi) < parsed.imports.size()) {
                const auto& pkg = parsed.imports[static_cast<size_t>(oi)];
                if (!pkg.object_name.empty() && pkg.object_name[0] == '/') {
                    return pkg.object_name + "." + imp.object_name;
                }
            }
        }
        return imp.object_name;
    };

    const size_t s0 = static_cast<size_t>(bs_exp->serial_offset);
    const size_t s1 = s0 + static_cast<size_t>(bs_exp->serial_size);
    if (s1 <= bytes.size() && s0 < s1) {
        std::vector<SimplePropTag> props;
        ParseUAssetTaggedProps(bytes.data(), s0, s1, parsed.names, props, true);
        if (props.empty()) ParseUAssetTaggedProps(bytes.data(), s0, s1, parsed.names, props, false);

        for (const auto& pr : props) {
            if (pr.name != "SampleData" || pr.size < 4) continue;
            int32_t cnt = 0;
            std::memcpy(&cnt, bytes.data() + pr.value_offset, 4);
            size_t cur = pr.value_offset + 4u;
            size_t arr_end = pr.value_offset + static_cast<size_t>(pr.size);
            for (int32_t k = 0; k < cnt && k < 256 && cur < arr_end; ++k) {
                std::vector<SimplePropTag> eprops;
                size_t next = ParseUAssetTaggedProps(bytes.data(), cur, arr_end, parsed.names, eprops, false);
                if (next <= cur) break;
                cur = next;

                std::string anim_path;
                FVector2D sample_val = FVector2D::ZeroVector;
                for (const auto& ep : eprops) {
                    if (ep.name == "Animation" && ep.size == 4) {
                        int32_t ref = 0;
                        std::memcpy(&ref, bytes.data() + ep.value_offset, 4);
                        anim_path = resolveImportPath(ref);
                    } else if (ep.name == "SampleValue") {
                        if (ep.size == 24) {
                            double v[3]{};
                            std::memcpy(v, bytes.data() + ep.value_offset, 24);
                            sample_val = FVector2D(v[0], v[1]);
                        } else if (ep.size == 12) {
                            float v[3]{};
                            std::memcpy(v, bytes.data() + ep.value_offset, 12);
                            sample_val = FVector2D(v[0], v[1]);
                        }
                    }
                }
                if (!anim_path.empty()) {
                    if (auto* seq = LoadObject<UAnimSequence>(nullptr, anim_path.c_str())) {
                        bs->Samples.Add({seq, sample_val});
                    }
                }
            }
        }
    }

    // Structured UE5 SampleData fallback via InspectBlendSpaceSamples
    if (bs->Samples.IsEmpty()) {
        std::vector<ParsedBlendSpaceSample> decoded_samples;
        if (InspectBlendSpaceSamples(file_path, decoded_samples)) {
            for (const auto& ds : decoded_samples) {
                if (ds.sequence_path.empty()) continue;
                if (auto* seq = LoadObject<UAnimSequence>(nullptr, ds.sequence_path.c_str())) {
                    bs->Samples.Add({seq, FVector2D(static_cast<double>(ds.x), static_cast<double>(ds.y))});
                }
            }
        }
    }

    // Fallback: collect imported AnimSequence clips if SampleData wasn't tagged
    if (bs->Samples.IsEmpty()) {
        int idx = 0;
        for (size_t i = 0; i < parsed.imports.size(); ++i) {
            if (parsed.imports[i].class_name == "AnimSequence") {
                std::string ap = resolveImportPath(-static_cast<int32_t>(i) - 1);
                if (auto* seq = LoadObject<UAnimSequence>(nullptr, ap.c_str())) {
                    bs->Samples.Add({seq, FVector2D(static_cast<double>(idx * 100), 0.0)});
                    idx++;
                }
            }
        }
    }

    out_blendspace = bs;
    return true;
}

// ============================================================================
// UE5.3 Package-Mode FFieldPath Kismet Deserializer + In-Memory Offset Tracker
// ============================================================================
namespace {

struct UE5KismetDecoder {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    uint32_t mem_off = 0;
    const ParsedUAsset& asset;
    FDecodedBytecodeResult& out;
    bool is_ubergraph = false;
    std::unordered_map<std::string, uint16_t> local_slots;
    std::unordered_map<uint32_t, size_t> mem_to_instr;
    std::vector<PendingJumpPatch> pending_jumps;
    std::string error;

    bool Ok(size_t n) const { return pos + n <= size; }
    bool ReadU8(uint8_t& v) { if (!Ok(1)) return false; v = data[pos++]; mem_off += 1u; return true; }
    bool ReadU16(uint16_t& v) { if (!Ok(2)) return false; std::memcpy(&v, data + pos, 2); pos += 2; mem_off += 2u; return true; }
    bool ReadI32(int32_t& v) { if (!Ok(4)) return false; std::memcpy(&v, data + pos, 4); pos += 4; mem_off += 4u; return true; }
    bool ReadU32(uint32_t& v) { if (!Ok(4)) return false; std::memcpy(&v, data + pos, 4); pos += 4; mem_off += 4u; return true; }
    bool ReadI64(int64_t& v) { if (!Ok(8)) return false; std::memcpy(&v, data + pos, 8); pos += 8; mem_off += 8u; return true; }
    bool ReadF32(float& v) { if (!Ok(4)) return false; std::memcpy(&v, data + pos, 4); pos += 4; mem_off += 4u; return true; }
    bool ReadF64(double& v) { if (!Ok(8)) return false; std::memcpy(&v, data + pos, 8); pos += 8; mem_off += 8u; return true; }
    bool Skip(size_t n) { if (!Ok(n)) return false; pos += n; mem_off += static_cast<uint32_t>(n); return true; }

    bool ReadFName(std::string& out_name) {
        if (!Ok(8)) return false;
        int32_t idx = 0, num = 0;
        std::memcpy(&idx, data + pos, 4);
        std::memcpy(&num, data + pos + 4, 4);
        pos += 8;
        mem_off += 12u; // FScriptName in-memory size
        if (idx >= 0 && static_cast<size_t>(idx) < asset.names.size()) {
            out_name = asset.names[static_cast<size_t>(idx)];
            if (num > 0) out_name += "_" + std::to_string(num - 1);
        } else {
            out_name.clear();
        }
        return true;
    }

    std::string ResolvePkgIndexPath(int32_t idx, bool prefer_full_path) const {
        if (idx < 0) {
            const size_t ii = static_cast<size_t>(-idx - 1);
            if (ii < asset.imports.size()) {
                const auto& imp = asset.imports[ii];
                if (prefer_full_path) {
                    if (imp.outer_index < 0) {
                        const size_t oi = static_cast<size_t>(-imp.outer_index - 1);
                        if (oi < asset.imports.size() && !asset.imports[oi].object_name.empty() &&
                            asset.imports[oi].object_name[0] == '/') {
                            return asset.imports[oi].object_name + "." + imp.object_name;
                        }
                    }
                    if (!imp.package_name.empty() && imp.package_name[0] == '/') {
                        return imp.package_name + "." + imp.object_name;
                    }
                }
                return imp.object_name;
            }
        } else if (idx > 0) {
            const size_t ei = static_cast<size_t>(idx - 1);
            if (ei < asset.exports.size()) return asset.exports[ei].object_name;
        }
        return {};
    }

    bool ReadPkgRef(std::string& out_name, bool prefer_full_path = false) {
        if (!Ok(4)) return false;
        int32_t idx = 0;
        std::memcpy(&idx, data + pos, 4);
        pos += 4;
        mem_off += 8u; // UObject* pointer in memory
        out_name = ResolvePkgIndexPath(idx, prefer_full_path);
        return true;
    }

    bool ReadFieldPath(std::string& out_name) {
        if (!Ok(4)) return false;
        int32_t cnt = 0;
        std::memcpy(&cnt, data + pos, 4);
        pos += 4;
        if (cnt < 0 || cnt > 32 || !Ok(static_cast<size_t>(cnt) * 8u + 4u)) {
            error = "Invalid FFieldPath segment count";
            return false;
        }
        out_name.clear();
        for (int32_t i = 0; i < cnt; ++i) {
            int32_t ni = 0, num = 0;
            std::memcpy(&ni, data + pos, 4);
            std::memcpy(&num, data + pos + 4, 4);
            pos += 8;
            if (ni >= 0 && static_cast<size_t>(ni) < asset.names.size()) {
                out_name = asset.names[static_cast<size_t>(ni)];
                if (num > 0) out_name += "_" + std::to_string(num - 1);
            }
        }
        pos += 4;       // ResolvedOwner FPackageIndex
        mem_off += 8u;  // FProperty* pointer in memory
        return true;
    }

    bool ReadCString(std::string& out_s) {
        out_s.clear();
        while (pos < size) {
            uint8_t c = data[pos++];
            mem_off += 1u;
            if (c == 0) return true;
            out_s.push_back(static_cast<char>(c));
        }
        return false;
    }

    bool ReadUCString(std::string& out_s) {
        out_s.clear();
        while (Ok(2)) {
            uint16_t ch = 0;
            std::memcpy(&ch, data + pos, 2);
            pos += 2;
            mem_off += 2u;
            if (ch == 0) return true;
            if (ch < 0x80u) out_s.push_back(static_cast<char>(ch));
        }
        return false;
    }

    uint16_t ResolveLocal(const std::string& nm) {
        auto it = local_slots.find(nm);
        if (it != local_slots.end()) return it->second;
        uint16_t slot = static_cast<uint16_t>(out.program.local_names.size());
        local_slots[nm] = slot;
        out.program.local_names.push_back(nm);
        return slot;
    }

    size_t Emit(VioScriptInstruction ins) {
        const size_t idx = out.program.instructions.size();
        out.program.instructions.push_back(std::move(ins));
        return idx;
    }

    bool DecodeExpr(int depth, bool emit_value = true) {
        if (depth > 96 || pos >= size) return false;
        const uint32_t op_mem = mem_off;
        if (mem_to_instr.find(op_mem) == mem_to_instr.end()) {
            mem_to_instr[op_mem] = out.program.instructions.size();
        }
        uint8_t op = 0;
        if (!ReadU8(op)) return false;
        out.op_count++;

        auto pushVoid = [&]() {
            if (!emit_value) return;
            VioScriptInstruction ins;
            ins.op = EExprToken::EX_IntConst;
            ins.source_byte_offset = op_mem;
            ins.int_val = 0;
            Emit(std::move(ins));
        };

        std::string s;
        switch (op) {
            case 0x00: // EX_LocalVariable
            case 0x48: // EX_LocalOutVariable
            {
                if (!ReadFieldPath(s)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.source_byte_offset = op_mem;
                    if (is_ubergraph && s != "EntryPoint" && !s.empty()) {
                        ins.op = EExprToken::EX_InstanceVariable;
                        ins.str_val = s;
                    } else {
                        ins.op = EExprToken::EX_LocalVariable;
                        ins.local_slot = ResolveLocal(s.empty() ? "__local" : s);
                        ins.str_val = s;
                    }
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x01: // EX_InstanceVariable
            case 0x02: // EX_DefaultVariable
            case 0x33: // EX_PropertyConst
            case 0x62: // EX_ClassSparseDataVariable
            {
                if (!ReadFieldPath(s)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_InstanceVariable;
                    ins.source_byte_offset = op_mem;
                    ins.str_val = s;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x04: { // EX_Return
                if (!DecodeExpr(depth + 1, true)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_Return;
                ins.source_byte_offset = op_mem;
                Emit(std::move(ins));
                return true;
            }
            case 0x06: { // EX_Jump
                uint32_t tgt = 0;
                if (!ReadU32(tgt)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_Jump;
                ins.source_byte_offset = op_mem;
                size_t idx = Emit(std::move(ins));
                pending_jumps.push_back({idx, tgt});
                return true;
            }
            case 0x07: { // EX_JumpIfNot
                uint32_t tgt = 0;
                if (!ReadU32(tgt)) return false;
                if (!DecodeExpr(depth + 1, true)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_JumpIfNot;
                ins.source_byte_offset = op_mem;
                size_t idx = Emit(std::move(ins));
                pending_jumps.push_back({idx, tgt});
                return true;
            }
            case 0x09: { // EX_Assert
                uint16_t line = 0; uint8_t dbg = 0;
                return ReadU16(line) && ReadU8(dbg) && DecodeExpr(depth + 1, false);
            }
            case 0x0B: // EX_Nothing
            case 0x16: // EX_EndFunctionParms
            case 0x30: // EX_EndStructConst
            case 0x32: // EX_EndArray
            case 0x3A: // EX_EndSet
            case 0x3C: // EX_EndMap
            case 0x3E: // EX_EndSetConst
            case 0x40: // EX_EndMapConst
            case 0x5A: // EX_WireTracepoint
            case 0x5E: // EX_Tracepoint
            case 0x66: // EX_EndArrayConst
            case 0x6F: case 0x71: case 0x73: case 0x75:
                return true;
            case 0x0C: return Skip(4); // EX_NothingInt32
            case 0x53: { // EX_EndOfScript
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_EndOfScript;
                ins.source_byte_offset = op_mem;
                Emit(std::move(ins));
                return true;
            }
            case 0x17: { // EX_Self
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_Self;
                    ins.source_byte_offset = op_mem;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x25: // EX_IntZero
            case 0x2A: // EX_NoObject
            case 0x2C: // EX_IntOne
            {
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_IntConst;
                    ins.source_byte_offset = op_mem;
                    ins.int_val = (op == 0x2C) ? 1 : 0;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x2B: { // EX_TransformConst (10 doubles: Quat4 + Trans3 + Scale3 = 80 bytes)
                double qx = 0, qy = 0, qz = 0, qw = 1, tx = 0, ty = 0, tz = 0, sx = 1, sy = 1, sz = 1;
                if (!ReadF64(qx) || !ReadF64(qy) || !ReadF64(qz) || !ReadF64(qw) ||
                    !ReadF64(tx) || !ReadF64(ty) || !ReadF64(tz) ||
                    !ReadF64(sx) || !ReadF64(sy) || !ReadF64(sz)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_VectorConst;
                    ins.source_byte_offset = op_mem;
                    ins.vector_val = FVector(tx, ty, tz);
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x27: // EX_True
            case 0x28: // EX_False
            {
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = (op == 0x27) ? EExprToken::EX_BoolTrue : EExprToken::EX_BoolFalse;
                    ins.source_byte_offset = op_mem;
                    ins.bool_val = (op == 0x27);
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x0F: // EX_Let (FFieldPath + lhs + rhs)
            case 0x14: // EX_LetBool (lhs + rhs)
            case 0x43: // EX_LetMulticastDelegate (lhs + rhs)
            case 0x44: // EX_LetDelegate (lhs + rhs)
            case 0x47: // EX_LetBool alt
            case 0x4B: // EX_LetDelegate alt
            case 0x50: // EX_LetWeakObjPtr
            case 0x54: // EX_LetMulticastDelegate alt
            case 0x5F: // EX_LetObj (UE5.3)
            {
                std::string prop_hint;
                if (op == 0x0F && !ReadFieldPath(prop_hint)) return false;
                const size_t before_lhs = out.program.instructions.size();
                if (!DecodeExpr(depth + 1, true)) return false;
                bool is_inst = is_ubergraph;
                uint16_t slot = 0;
                std::string target_name = prop_hint;
                if (out.program.instructions.size() > before_lhs) {
                    const auto& lhs_ins = out.program.instructions.back();
                    if (lhs_ins.op == EExprToken::EX_InstanceVariable) {
                        is_inst = true;
                        target_name = lhs_ins.str_val;
                        out.program.instructions.resize(before_lhs);
                    } else if (lhs_ins.op == EExprToken::EX_LocalVariable) {
                        is_inst = (is_ubergraph && lhs_ins.str_val != "EntryPoint" && !lhs_ins.str_val.empty());
                        slot = lhs_ins.local_slot;
                        target_name = lhs_ins.str_val;
                        out.program.instructions.resize(before_lhs);
                    }
                }
                if (!DecodeExpr(depth + 1, true)) return false;
                if (!target_name.empty() || !is_inst) {
                    VioScriptInstruction store;
                    store.op = EExprToken::EX_Let;
                    store.source_byte_offset = op_mem;
                    store.store_is_instance_prop = is_inst;
                    store.local_slot = is_inst ? 0u : (slot ? slot : ResolveLocal(target_name.empty() ? "__tmp" : target_name));
                    store.str_val = target_name;
                    Emit(std::move(store));
                }
                return true;
            }
            case 0x64: { // EX_LetValueOnPersistentFrame (FFieldPath + Expr)
                if (!ReadFieldPath(s)) return false;
                if (!DecodeExpr(depth + 1, true)) return false;
                VioScriptInstruction store;
                store.op = EExprToken::EX_Let;
                store.source_byte_offset = op_mem;
                store.store_is_instance_prop = true;
                store.str_val = s;
                Emit(std::move(store));
                return true;
            }
            case 0x10: // EX_BitFieldConst alt
            case 0x41: // EX_BitFieldConst (UE5.3)
            {
                uint8_t b = 0;
                if (!ReadFieldPath(s) || !ReadU8(b)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = b ? EExprToken::EX_BoolTrue : EExprToken::EX_BoolFalse;
                    ins.source_byte_offset = op_mem;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x12: // EX_ClassContext
            case 0x19: // EX_Context
            case 0x1A: // EX_Context_FailSilent
            {
                if (!DecodeExpr(depth + 1, true)) return false;
                uint32_t skip_off = 0;
                if (!ReadU32(skip_off) || !ReadFieldPath(s)) return false;
                {
                    VioScriptInstruction pc;
                    pc.op = EExprToken::EX_PushContext;
                    pc.source_byte_offset = op_mem;
                    Emit(std::move(pc));
                }
                if (!DecodeExpr(depth + 1, emit_value)) return false;
                {
                    VioScriptInstruction pop;
                    pop.op = EExprToken::EX_PopContext;
                    pop.source_byte_offset = op_mem;
                    Emit(std::move(pop));
                }
                return true;
            }
            case 0x15: // EX_VirtualFunction alt
            case 0x1B: // EX_VirtualFunction (UE5.3)
            case 0x45: // EX_LocalVirtualFunction (UE5.3)
            case 0x1C: // EX_FinalFunction (UE5.3)
            case 0x46: // EX_LocalFinalFunction (UE5.3)
            case 0x68: // EX_CallMath (UE5.3)
            {
                const bool use_fname = (op == 0x15 || op == 0x1B || op == 0x45);
                if (use_fname) {
                    if (!ReadFName(s)) return false;
                } else {
                    if (!ReadPkgRef(s, false)) return false;
                }
                uint8_t argc = 0;
                while (pos < size && data[pos] != 0x16) {
                    if (!DecodeExpr(depth + 1, true)) return false;
                    argc++;
                }
                uint8_t endp = 0;
                if (!ReadU8(endp) || endp != 0x16) return false;

                VioScriptInstruction call;
                call.op = EExprToken::EX_CallNative;
                call.source_byte_offset = op_mem;
                call.str_val = s;
                call.arg_count = argc;
                Emit(std::move(call));
                return true;
            }
            case 0x63: // EX_CallMulticastDelegate (FPackageIndex + Expr delegate + args... + 0x16)
            case 0x55: // EX_CallMulticastDelegate alt
            {
                std::string sig_name;
                if (!ReadPkgRef(sig_name, false)) return false;
                const size_t before_del = out.program.instructions.size();
                if (!DecodeExpr(depth + 1, true)) return false;
                std::string disp_name;
                if (out.program.instructions.size() > before_del) {
                    const auto& dins = out.program.instructions.back();
                    if ((dins.op == EExprToken::EX_InstanceVariable || dins.op == EExprToken::EX_LocalVariable) &&
                        !dins.str_val.empty()) {
                        disp_name = dins.str_val;
                    }
                    out.program.instructions.resize(before_del);
                }
                if (disp_name.empty()) {
                    disp_name = sig_name;
                    const std::string suf = "__DelegateSignature";
                    if (disp_name.size() > suf.size() &&
                        disp_name.compare(disp_name.size() - suf.size(), suf.size(), suf) == 0) {
                        disp_name.resize(disp_name.size() - suf.size());
                    }
                }
                uint8_t argc = 0;
                while (pos < size && data[pos] != 0x16) {
                    if (!DecodeExpr(depth + 1, true)) return false;
                    argc++;
                }
                uint8_t endp = 0;
                if (!ReadU8(endp) || endp != 0x16) return false;
                if (!disp_name.empty()) {
                    VioScriptInstruction bcast;
                    bcast.op = EExprToken::EX_BroadcastDispatcher;
                    bcast.source_byte_offset = op_mem;
                    bcast.str_val = std::move(disp_name);
                    bcast.arg_count = argc;
                    Emit(std::move(bcast));
                }
                return true;
            }
            case 0x1D: case 0x5B: { // EX_IntConst / EX_SkipOffsetConst (4B)
                int32_t iv = 0;
                if (!ReadI32(iv)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_IntConst;
                    ins.source_byte_offset = op_mem;
                    ins.int_val = iv;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x1E: { // EX_FloatConst (4B)
                float fv = 0.0f;
                if (!ReadF32(fv)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_FloatConst;
                    ins.source_byte_offset = op_mem;
                    ins.float_val = fv;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x35: case 0x36: { // EX_Int64Const / EX_UInt64Const (8B)
                int64_t iv = 0;
                if (!ReadI64(iv)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_IntConst;
                    ins.source_byte_offset = op_mem;
                    ins.int_val = iv;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x37: case 0x76: { // EX_DoubleConst (8B)
                double dv = 0.0;
                if (!ReadF64(dv)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_DoubleConst;
                    ins.source_byte_offset = op_mem;
                    ins.double_val = dv;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x1F: { // EX_StringConst
                if (!ReadCString(s)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_StringConst;
                    ins.source_byte_offset = op_mem;
                    ins.str_val = s;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x34: { // EX_UnicodeStringConst
                if (!ReadUCString(s)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_StringConst;
                    ins.source_byte_offset = op_mem;
                    ins.str_val = s;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x20: { // EX_ObjectConst -> full /Game/ or /Plugin/ path string!
                if (!ReadPkgRef(s, true)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_StringConst;
                    ins.source_byte_offset = op_mem;
                    ins.str_val = s;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x21: { // EX_NameConst
                if (!ReadFName(s)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_StringConst;
                    ins.source_byte_offset = op_mem;
                    ins.str_val = s;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x22: // EX_RotationConst (3 doubles in UE5 LWC)
            case 0x23: // EX_VectorConst (3 doubles in UE5 LWC)
            {
                double x = 0, y = 0, z = 0;
                if (!ReadF64(x) || !ReadF64(y) || !ReadF64(z)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_VectorConst;
                    ins.source_byte_offset = op_mem;
                    ins.vector_val = FVector(x, y, z);
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x24: // EX_ByteConst
            case 0x26: // EX_IntConstByte
            {
                uint8_t bv = 0;
                if (!ReadU8(bv)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_IntConst;
                    ins.source_byte_offset = op_mem;
                    ins.int_val = bv;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x29: { // EX_TextConst
                uint8_t ttype = 0;
                if (!ReadU8(ttype)) return false;
                if (ttype == 0) { pushVoid(); return true; }
                if (ttype == 1) { return DecodeExpr(depth + 1, emit_value) && DecodeExpr(depth + 1, false) && DecodeExpr(depth + 1, false); }
                if (ttype == 2 || ttype == 3) { return DecodeExpr(depth + 1, emit_value); }
                if (ttype == 4) { return ReadFName(s) && DecodeExpr(depth + 1, emit_value); }
                return false;
            }
            case 0x13: // EX_DynamicCast
            case 0x2D: // EX_MetaCast
            case 0x2E: // EX_InterfaceCast
            case 0x52: // EX_ObjToInterfaceCast
            case 0x6A: // EX_InterfaceToObjCast
            case 0x6C: // EX_CrossInterfaceCast (UE5.3)
            case 0x6D: // EX_InterfaceToObjCast alt
            {
                if (!ReadPkgRef(s, false)) return false;
                return DecodeExpr(depth + 1, emit_value);
            }
            case 0x67: // EX_SoftObjectConst (UE5.3: 1 child expr, e.g. EX_StringConst "/Game/Village.Village")
            case 0x6E: // EX_FieldPathConst (1 child expr)
            {
                return DecodeExpr(depth + 1, emit_value);
            }
            case 0x38: { // EX_PrimitiveCast (uint8 type + Expr)
                uint8_t ct = 0;
                return ReadU8(ct) && DecodeExpr(depth + 1, emit_value);
            }
            case 0x2F: { // EX_StructConst (FPackageIndex + int32 size + fields... + 0x30)
                int32_t ssz = 0;
                if (!ReadPkgRef(s, false) || !ReadI32(ssz)) return false;
                uint16_t cnt = 0;
                while (pos < size && data[pos] != 0x30) {
                    if (!DecodeExpr(depth + 1, emit_value)) return false;
                    cnt++;
                }
                uint8_t endt = 0;
                if (!ReadU8(endt) || endt != 0x30) return false;
                if (emit_value && cnt == 0) pushVoid();
                else if (emit_value && cnt > 1) {
                    VioScriptInstruction mk;
                    mk.op = EExprToken::EX_MakeArray;
                    mk.source_byte_offset = op_mem;
                    mk.element_count = cnt;
                    Emit(std::move(mk));
                }
                return true;
            }
            case 0x31: { // EX_SetArray (UE5.3: target expr + elements... + 0x32)
                if (!DecodeExpr(depth + 1, false)) return false;
                while (pos < size && data[pos] != 0x32) {
                    if (!DecodeExpr(depth + 1, false)) return false;
                }
                uint8_t endt = 0;
                return ReadU8(endt) && endt == 0x32;
            }
            case 0x39: { // EX_SetSet (UE5.3: target expr + int32 n + elements... + 0x3A)
                if (!DecodeExpr(depth + 1, false)) return false;
                int32_t n = 0; if (!ReadI32(n)) return false;
                while (pos < size && data[pos] != 0x3A) { if (!DecodeExpr(depth + 1, false)) return false; }
                uint8_t e = 0; return ReadU8(e) && e == 0x3A;
            }
            case 0x3B: { // EX_SetMap (UE5.3: target expr + int32 n + pairs... + 0x3C)
                if (!DecodeExpr(depth + 1, false)) return false;
                int32_t n = 0; if (!ReadI32(n)) return false;
                while (pos < size && data[pos] != 0x3C) { if (!DecodeExpr(depth + 1, false)) return false; }
                uint8_t e = 0; return ReadU8(e) && e == 0x3C;
            }
            case 0x3D: { // EX_SetConst (UE5.3: FFieldPath + int32 n + elements... + 0x3E)
                if (!ReadFieldPath(s)) return false;
                int32_t n = 0; if (!ReadI32(n)) return false;
                while (pos < size && data[pos] != 0x3E) { if (!DecodeExpr(depth + 1, false)) return false; }
                uint8_t e = 0; return ReadU8(e) && e == 0x3E;
            }
            case 0x3F: { // EX_MapConst (UE5.3: KeyPath + ValPath + int32 n + k/v... + 0x40)
                std::string k, v;
                if (!ReadFieldPath(k) || !ReadFieldPath(v)) return false;
                int32_t n = 0; if (!ReadI32(n)) return false;
                while (pos < size && data[pos] != 0x40) { if (!DecodeExpr(depth + 1, false)) return false; }
                uint8_t e = 0; return ReadU8(e) && e == 0x40;
            }
            case 0x42: { // EX_StructMemberContext
                if (!ReadFieldPath(s)) return false;
                if (!DecodeExpr(depth + 1, emit_value)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_StructGetField;
                    ins.source_byte_offset = op_mem;
                    ins.str_val = s;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x6B: { // EX_ArrayGetByRef (UE5.3: ArrayExpr + IndexExpr)
                if (!DecodeExpr(depth + 1, emit_value)) return false;
                if (!DecodeExpr(depth + 1, emit_value)) return false;
                if (emit_value) {
                    VioScriptInstruction ins;
                    ins.op = EExprToken::EX_ArrayGet;
                    ins.source_byte_offset = op_mem;
                    Emit(std::move(ins));
                }
                return true;
            }
            case 0x49: { // EX_AddMulticastDelegate (multicast_lval + delegate_expr)
                const size_t before_mc = out.program.instructions.size();
                if (!DecodeExpr(depth + 1, true)) return false;
                std::string disp_name;
                if (out.program.instructions.size() > before_mc) {
                    const auto& mins = out.program.instructions.back();
                    if ((mins.op == EExprToken::EX_InstanceVariable || mins.op == EExprToken::EX_LocalVariable) &&
                        !mins.str_val.empty()) {
                        disp_name = mins.str_val;
                        out.program.instructions.resize(before_mc);
                    }
                }
                if (!disp_name.empty()) {
                    VioScriptInstruction dn;
                    dn.op = EExprToken::EX_StringConst;
                    dn.source_byte_offset = op_mem;
                    dn.str_val = std::move(disp_name);
                    Emit(std::move(dn));
                } else if (out.program.instructions.size() == before_mc) {
                    pushVoid();
                }
                if (!DecodeExpr(depth + 1, true)) return false;
                VioScriptInstruction bind_call;
                bind_call.op = EExprToken::EX_CallNative;
                bind_call.source_byte_offset = op_mem;
                bind_call.str_val = "K2_Dispatcher_Bind";
                bind_call.arg_count = 2;
                Emit(std::move(bind_call));
                return true;
            }
            case 0x4A: case 0x5C: { // RemoveMulticastDelegate / Delegate op
                return DecodeExpr(depth + 1, false) && DecodeExpr(depth + 1, false);
            }
            case 0x4C: { // EX_PushExecutionFlow
                uint32_t tgt = 0;
                if (!ReadU32(tgt)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_PushExecFlow;
                ins.source_byte_offset = op_mem;
                size_t idx = Emit(std::move(ins));
                pending_jumps.push_back({idx, tgt});
                return true;
            }
            case 0x4D: { // EX_PopExecutionFlow
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_PopExecFlow;
                ins.source_byte_offset = op_mem;
                Emit(std::move(ins));
                return true;
            }
            case 0x4E: { // EX_ComputedJump
                if (!DecodeExpr(depth + 1, true)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_ComputedJump;
                ins.source_byte_offset = op_mem;
                Emit(std::move(ins));
                return true;
            }
            case 0x4F: { // EX_PopExecutionFlowIfNot
                if (!DecodeExpr(depth + 1, true)) return false;
                VioScriptInstruction ins;
                ins.op = EExprToken::EX_PopExecFlowIfNot;
                ins.source_byte_offset = op_mem;
                Emit(std::move(ins));
                return true;
            }
            case 0x51: // EX_InterfaceContext
            case 0x5D: // EX_ClearMulticastDelegate
                return DecodeExpr(depth + 1, emit_value);
            case 0x60: { // EX_InstrumentationEvent
                uint8_t ev = 0;
                if (!ReadU8(ev)) return false;
                if (ev == 7) return ReadFName(s);
                return true;
            }
            case 0x61: { // EX_BindDelegate (FName fn_name + delegate_lval + obj_expr)
                std::string fn_name;
                if (!ReadFName(fn_name)) return false;
                const size_t before_lhs = out.program.instructions.size();
                if (!DecodeExpr(depth + 1, true)) return false;
                bool is_inst = is_ubergraph;
                uint16_t slot = 0;
                std::string target_name;
                if (out.program.instructions.size() > before_lhs) {
                    const auto& lhs_ins = out.program.instructions.back();
                    if (lhs_ins.op == EExprToken::EX_InstanceVariable) {
                        is_inst = true;
                        target_name = lhs_ins.str_val;
                        out.program.instructions.resize(before_lhs);
                    } else if (lhs_ins.op == EExprToken::EX_LocalVariable) {
                        is_inst = (is_ubergraph && lhs_ins.str_val != "EntryPoint" && !lhs_ins.str_val.empty());
                        slot = lhs_ins.local_slot;
                        target_name = lhs_ins.str_val;
                        out.program.instructions.resize(before_lhs);
                    } else {
                        out.program.instructions.resize(before_lhs);
                    }
                }
                if (!DecodeExpr(depth + 1, true)) return false; // pushes obj_expr
                {
                    VioScriptInstruction fn_ins;
                    fn_ins.op = EExprToken::EX_StringConst;
                    fn_ins.source_byte_offset = op_mem;
                    fn_ins.str_val = fn_name;
                    Emit(std::move(fn_ins));
                }
                {
                    VioScriptInstruction mk;
                    mk.op = EExprToken::EX_MakeArray;
                    mk.source_byte_offset = op_mem;
                    mk.element_count = 2;
                    Emit(std::move(mk));
                }
                if (!target_name.empty() || !is_inst) {
                    VioScriptInstruction store;
                    store.op = EExprToken::EX_Let;
                    store.source_byte_offset = op_mem;
                    store.store_is_instance_prop = is_inst;
                    store.local_slot = is_inst ? 0u : (slot ? slot : ResolveLocal(target_name.empty() ? "__del" : target_name));
                    store.str_val = target_name;
                    Emit(std::move(store));
                    if (emit_value) {
                        VioScriptInstruction reload;
                        reload.op = is_inst ? EExprToken::EX_InstanceVariable : EExprToken::EX_LocalVariable;
                        reload.source_byte_offset = op_mem;
                        reload.local_slot = store.local_slot;
                        reload.str_val = target_name;
                        Emit(std::move(reload));
                    }
                }
                return true;
            }
            case 0x65: { // EX_ArrayConst
                if (!ReadFieldPath(s)) return false;
                int32_t n = 0; if (!ReadI32(n)) return false;
                uint16_t cnt = 0;
                while (pos < size && data[pos] != 0x66) { if (!DecodeExpr(depth + 1, emit_value)) return false; cnt++; }
                uint8_t e = 0; if (!ReadU8(e) || e != 0x66) return false;
                if (emit_value) {
                    VioScriptInstruction mk;
                    mk.op = EExprToken::EX_MakeArray;
                    mk.source_byte_offset = op_mem;
                    mk.element_count = cnt;
                    Emit(std::move(mk));
                }
                return true;
            }
            case 0x69: { // EX_SwitchValue (uint16 ncases + uint32 end_off + IndexExpr + cases + DefaultExpr)
                uint16_t ncases = 0; uint32_t end_off = 0;
                if (!ReadU16(ncases) || !ReadU32(end_off)) return false;
                if (!DecodeExpr(depth + 1, false)) return false;
                for (uint16_t i = 0; i < ncases; ++i) {
                    uint32_t next_off = 0;
                    if (!DecodeExpr(depth + 1, false) || !ReadU32(next_off) || !DecodeExpr(depth + 1, false)) return false;
                }
                return DecodeExpr(depth + 1, emit_value);
            }
            case 0x70: return Skip(4);
            default:
                return false;
        }
    }

    bool Run() {
        while (pos < size) {
            if (!DecodeExpr(0, false)) return false;
        }
        // Patch jumps from UE5 in-memory CodeOffset -> translated instruction index
        for (const auto& pj : pending_jumps) {
            auto it = mem_to_instr.find(pj.target_byte_offset);
            if (it != mem_to_instr.end()) {
                out.program.instructions[pj.instruction_index].jump_target_index = it->second;
            } else {
                // Find nearest instruction at or after target_byte_offset
                size_t best_idx = out.program.instructions.size();
                uint32_t best_mem = UINT32_MAX;
                for (const auto& [mo, ii] : mem_to_instr) {
                    if (mo >= pj.target_byte_offset && mo < best_mem) {
                        best_mem = mo;
                        best_idx = ii;
                    }
                }
                out.program.instructions[pj.instruction_index].jump_target_index =
                    (best_idx < out.program.instructions.size()) ? best_idx : out.program.instructions.size();
            }
        }
        // Stamp the FIRST emitted instruction of each UE5 statement with that statement's entry mem_off
        // (because postfix emission puts RHS expressions before EX_Let / EX_CallNative!)
        std::vector<uint32_t> first_mem_for_instr(out.program.instructions.size(), UINT32_MAX);
        for (const auto& [mo, ii] : mem_to_instr) {
            if (ii < first_mem_for_instr.size() && mo < first_mem_for_instr[ii]) {
                first_mem_for_instr[ii] = mo;
            }
        }
        for (size_t ii = 0; ii < out.program.instructions.size(); ++ii) {
            if (first_mem_for_instr[ii] != UINT32_MAX) {
                out.program.instructions[ii].source_byte_offset = first_mem_for_instr[ii];
            }
        }
        out.ok = out.program.CompileToBytecode(&out.error);
        if (out.ok) {
            // Also record every exact UE5 in-memory CodeOffset -> VM PC mapping from mem_to_instr
            std::vector<uint32_t> instr_pc(out.program.instructions.size(), 0u);
            for (size_t ii = 0; ii < out.program.instructions.size(); ++ii) {
                auto it = out.program.source_offset_to_vm_pc.find(out.program.instructions[ii].source_byte_offset);
                if (it != out.program.source_offset_to_vm_pc.end()) instr_pc[ii] = it->second;
            }
            for (const auto& [mo, ii] : mem_to_instr) {
                if (ii < instr_pc.size()) {
                    out.program.source_offset_to_vm_pc[mo] = instr_pc[ii];
                }
            }
        }
        return out.ok;
    }
};

} // namespace

// ============================================================================
// .uasset Blueprint Function Bytecode Extractor
// ============================================================================
bool ExtractUAssetBlueprintFunctions(const std::string& file_path,
                                     std::unordered_map<std::string, VioScriptProgram>& out_functions,
                                     std::string* out_error) {
    out_functions.clear();
    std::vector<uint8_t> bytes;
    if (!LoadBinaryFile(file_path, bytes, out_error)) return false;

    ParsedUAsset parsed;
    if (!LoadUAssetFile(file_path, parsed, false, out_error)) return false;

    for (const auto& exp : parsed.exports) {
        if (exp.class_name != "Function" || exp.object_name.empty()) continue;
        const size_t s0 = static_cast<size_t>(exp.serial_offset);
        const size_t s1 = s0 + static_cast<size_t>(exp.serial_size);
        if (s1 > bytes.size() || s0 >= s1) continue;

        // Skip tagged properties (supporting both modern FPropertyTypeName and classic FPropertyTag formats)
        // to locate serialized UStruct::Script bytecode block:
        // [int32 BytecodeBufferSize][int32 SerializedScriptSize][uint8 script[SerializedScriptSize]]
        std::vector<SimplePropTag> props;
        size_t after_props = ParseUAssetTaggedProps(bytes.data(), s0, s1, parsed.names, props, true);
        if (props.empty()) {
            std::vector<SimplePropTag> props_no_ovr;
            size_t after_no_ovr = ParseUAssetTaggedProps(bytes.data(), s0, s1, parsed.names, props_no_ovr, false);
            if (!props_no_ovr.empty() && after_no_ovr < s1) {
                after_props = after_no_ovr;
                props = std::move(props_no_ovr);
            }
        }
        if (props.empty()) {
            std::vector<SimplePropTag> props_classic;
            size_t after_classic = ParseClassicUE4TaggedProps(bytes.data(), s0, s1, parsed.names, props_classic);
            if (!props_classic.empty() && after_classic < s1) {
                after_props = after_classic;
                props = std::move(props_classic);
            }
        }
        if (after_props >= s1) after_props = s0;

        // Pass 1: Authentic UE5.3 FFieldPath Kismet Script block near export tail (ending with EX_EndOfScript 0x53)
        bool decoded_fn = false;
        const bool is_uber = (exp.object_name.rfind("ExecuteUbergraph", 0) == 0);
        {
            VioScriptProgram best_prog;
            size_t best_script_sz = 0;
            bool best_exact_mem = false;
            for (size_t off = s0; off + 9u <= s1; ++off) {
                int32_t buf_sz = 0, script_sz = 0;
                std::memcpy(&buf_sz, bytes.data() + off, 4);
                std::memcpy(&script_sz, bytes.data() + off + 4, 4);
                if (buf_sz <= 0 || script_sz <= 0 || buf_sz > 262144 || script_sz > 262144) continue;
                const size_t ssz = static_cast<size_t>(script_sz);
                if (off + 8u + ssz > s1) continue;
                const size_t rem = s1 - (off + 8u + ssz);
                if (rem > 48u) continue;
                const uint8_t* sc_ptr = bytes.data() + off + 8u;
                if (sc_ptr[ssz - 1u] != static_cast<uint8_t>(EVioBinaryOp::EX_EndOfScript)) continue;
                if (buf_sz < script_sz / 4 || buf_sz > script_sz * 4 + 64) continue;

                FDecodedBytecodeResult decoded;
                decoded.decode_id = Uuid7::New();
                decoded.program.program_id = Uuid7::New();
                UE5KismetDecoder ue5_dec{sc_ptr, ssz, 0, 0, parsed, decoded, is_uber, {}, {}, {}, {}};
                // Pre-seed function parameter local slots in exact UE5 UStruct::ChildProperties declaration order
                // so caller arguments (Locals[0..N-1]) bind to their authentic CPF_Parm parameters instead of
                // first-use temporary locals (Temp_int_Variable, CallFunc_*, etc.).
                if (!is_uber && off > s0 + 36u) {
                    auto isFPropType = [](const std::string& tn) {
                        return tn == "BoolProperty" || tn == "ByteProperty" || tn == "IntProperty" ||
                               tn == "Int64Property" || tn == "UInt32Property" || tn == "UInt64Property" ||
                               tn == "FloatProperty" || tn == "DoubleProperty" || tn == "StrProperty" ||
                               tn == "NameProperty" || tn == "TextProperty" || tn == "ObjectProperty" ||
                               tn == "ClassProperty" || tn == "SoftObjectProperty" || tn == "SoftClassProperty" ||
                               tn == "WeakObjectProperty" || tn == "InterfaceProperty" || tn == "StructProperty" ||
                               tn == "ArrayProperty" || tn == "MapProperty" || tn == "SetProperty" ||
                               tn == "EnumProperty" || tn == "DelegateProperty" || tn == "MulticastInlineDelegateProperty" ||
                               tn == "MulticastSparseDelegateProperty" || tn == "FieldPathProperty";
                    };
                    std::vector<std::string> parm_names;
                    std::unordered_set<std::string> seen_parms;
                    for (size_t p = s0; p + 36u <= off; ++p) {
                        int32_t t_idx = 0, t_num = 0, n_idx = 0, n_num = 0;
                        std::memcpy(&t_idx, bytes.data() + p, 4);
                        std::memcpy(&t_num, bytes.data() + p + 4, 4);
                        if (t_num != 0 || t_idx < 0 || static_cast<size_t>(t_idx) >= parsed.names.size()) continue;
                        const std::string& tn = parsed.names[static_cast<size_t>(t_idx)];
                        if (!isFPropType(tn)) continue;
                        std::memcpy(&n_idx, bytes.data() + p + 8, 4);
                        std::memcpy(&n_num, bytes.data() + p + 12, 4);
                        if (n_idx < 0 || static_cast<size_t>(n_idx) >= parsed.names.size() || n_num < 0 || n_num > 64) continue;
                        std::string pn = parsed.names[static_cast<size_t>(n_idx)];
                        if (pn.empty() || pn == "None" || isFPropType(pn)) continue;
                        if (n_num > 0) pn += "_" + std::to_string(n_num - 1);
                        // FField::Serialize (UE5): [FName PropType][FName PropName][uint32 Flags][int32 bHasMetaData][optional MetaDataMap][int32 ArrayDim][int32 ElementSize][uint64 PropertyFlags]
                        size_t cur = p + 20u;
                        int32_t has_md = 0;
                        std::memcpy(&has_md, bytes.data() + cur, 4);
                        if (has_md == 0) {
                            cur += 4u;
                        } else if (has_md == 1) {
                            cur += 4u;
                            if (cur + 4u > off) continue;
                            int32_t md_cnt = 0;
                            std::memcpy(&md_cnt, bytes.data() + cur, 4);
                            cur += 4u;
                            if (md_cnt < 0 || md_cnt > 64) continue;
                            bool md_ok = true;
                            for (int32_t mi = 0; mi < md_cnt; ++mi) {
                                if (cur + 12u > off) { md_ok = false; break; }
                                cur += 8u; // key FName
                                int32_t sl = 0;
                                std::memcpy(&sl, bytes.data() + cur, 4);
                                cur += 4u;
                                size_t sbytes = (sl > 0) ? static_cast<size_t>(sl) : (sl < 0 ? static_cast<size_t>(-sl) * 2u : 0u);
                                if (sbytes > 4096u || cur + sbytes > off) { md_ok = false; break; }
                                cur += sbytes;
                            }
                            if (!md_ok) continue;
                        } else {
                            // Cooked asset without bHasMetaData (ArrayDim directly at p+20)
                            cur = p + 20u;
                        }
                        if (cur + 16u > off) continue;
                        int32_t arr_dim = 0, elem_sz = 0;
                        uint64_t prop_flags = 0;
                        std::memcpy(&arr_dim, bytes.data() + cur, 4);
                        std::memcpy(&elem_sz, bytes.data() + cur + 4u, 4);
                        std::memcpy(&prop_flags, bytes.data() + cur + 8u, 8);
                        if (arr_dim < 1 || arr_dim > 64 || elem_sz < 0 || elem_sz > 65536) continue;
                        const bool is_parm = (prop_flags & 0x80ULL) != 0ULL; // CPF_Parm
                        const bool is_ret  = (prop_flags & 0x400ULL) != 0ULL; // CPF_ReturnParm
                        if (is_parm && !is_ret && seen_parms.insert(pn).second) {
                            parm_names.push_back(std::move(pn));
                        }
                    }
                    for (const auto& pn : parm_names) {
                        ue5_dec.ResolveLocal(pn);
                    }
                }
                if (ue5_dec.Run() && decoded.ok) {
                    const bool exact_mem = (ue5_dec.mem_off == static_cast<uint32_t>(buf_sz));
                    if ((exact_mem && !best_exact_mem) ||
                        (exact_mem == best_exact_mem && ssz > best_script_sz)) {
                        best_script_sz = ssz;
                        best_exact_mem = exact_mem;
                        best_prog = std::move(decoded.program);
                        decoded_fn = true;
                    }
                } else if (!best_exact_mem &&
                           DecodeAndTranslateGraphBytecodeInternal(sc_ptr, ssz,
                                                                   parsed.names,
                                                                   &parsed.imports,
                                                                   &parsed.exports,
                                                                   true, decoded) && decoded.ok) {
                    if (ssz > best_script_sz) {
                        best_script_sz = ssz;
                        best_prog = std::move(decoded.program);
                        decoded_fn = true;
                    }
                }
            }
            if (decoded_fn) {
                out_functions.emplace(exp.object_name, std::move(best_prog));
            }
        }

        // Pass 2: Fallback scan for clean-room / synthetic UFunction streams without trailing FunctionFlags
        if (!decoded_fn) {
            for (size_t off = after_props; off + 9u <= s1; ++off) {
                int32_t buf_sz = 0, script_sz = 0;
                std::memcpy(&buf_sz, bytes.data() + off, 4);
                std::memcpy(&script_sz, bytes.data() + off + 4, 4);
                if (buf_sz > 0 && script_sz > 0 && script_sz <= 65536 &&
                    buf_sz >= script_sz && off + 8u + static_cast<size_t>(script_sz) <= s1) {
                    FDecodedBytecodeResult decoded;
                    if (DecodeAndTranslateGraphBytecode(bytes.data() + off + 8u,
                                                        static_cast<size_t>(script_sz),
                                                        parsed.names, decoded) && decoded.ok) {
                        out_functions.emplace(exp.object_name, std::move(decoded.program));
                        break;
                    }
                }
            }
        }
    }
    return !out_functions.empty();
}

// ============================================================================
// .uasset SoundWave / WAV Extractor
// ============================================================================
bool ExtractUAssetSoundWave(const std::string& file_path,
                            std::vector<float>& out_pcm,
                            int& out_sample_rate,
                            int& out_channels,
                            std::string* out_error) {
    out_pcm.clear();
    out_sample_rate = 0;
    out_channels = 0;

    std::vector<uint8_t> bytes;
    if (!LoadBinaryFile(file_path, bytes, out_error)) {
        return false;
    }

    // 1. Direct WAV file support
    if (bytes.size() >= 44u &&
        std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
        std::memcmp(bytes.data() + 8, "WAVE", 4) == 0) {
        if (DecodeWavBuffer(bytes.data(), bytes.size(), out_pcm, out_sample_rate, out_channels)) {
            return true;
        }
        if (out_error) *out_error = "Corrupt WAV payload in: " + file_path;
        return false;
    }

    // 2. .uasset SoundWave package support
    ParsedUAsset parsed;
    if (!LoadUAssetFile(file_path, parsed, false, out_error)) {
        return false;
    }

    const UAssetExport* sound_exp = nullptr;
    for (const auto& exp : parsed.exports) {
        if (exp.class_name == "SoundWave" || exp.class_name == "SoundWaveProcedural") {
            sound_exp = &exp;
            break;
        }
    }
    if (!sound_exp) {
        if (out_error) *out_error = "No SoundWave export found in uasset: " + file_path;
        return false;
    }

    const size_t s0 = static_cast<size_t>(sound_exp->serial_offset);
    const size_t s1 = s0 + static_cast<size_t>(sound_exp->serial_size);
    if (s1 > bytes.size()) {
        if (out_error) *out_error = "SoundWave export range exceeds file bounds";
        return false;
    }

    int meta_sample_rate = 0;
    int meta_channels = 0;
    std::vector<SimplePropTag> props;
    ParseUAssetTaggedProps(bytes.data(), s0, s1, parsed.names, props, true);
    if (props.empty()) {
        ParseUAssetTaggedProps(bytes.data(), s0, s1, parsed.names, props, false);
    }
    for (const auto& pr : props) {
        if ((pr.name == "SampleRate" || pr.name == "__SampleRate") && pr.size == 4) {
            int32_t v = 0;
            std::memcpy(&v, bytes.data() + pr.value_offset, 4);
            if (v > 0) meta_sample_rate = v;
        } else if (pr.name == "NumChannels" && pr.size == 4) {
            int32_t v = 0;
            std::memcpy(&v, bytes.data() + pr.value_offset, 4);
            if (v > 0) meta_channels = v;
        }
    }

    // 2a. Check package trailer payloads (decompressed VioLZ or raw WAV/PCM16)
    size_t payloads_base = 0;
    if (!parsed.trailer_entries.empty() && LocatePackageTrailerPayloadsBase(bytes, parsed, payloads_base)) {
        for (const auto& ent : parsed.trailer_entries) {
            std::vector<uint8_t> raw;
            if (!ExtractTrailerEntryBytes(bytes, payloads_base, ent, raw)) continue;
            if (FindAndDecodeEmbeddedWav(raw.data(), raw.size(), out_pcm, out_sample_rate, out_channels) ||
                FindAndParseEmbeddedOgg(raw.data(), raw.size(), out_pcm, out_sample_rate, out_channels)) {
                return true;
            }
            if (meta_sample_rate > 0 && meta_channels > 0 && raw.size() >= 2u && (raw.size() % 2u) == 0) {
                const size_t samples = raw.size() / 2u;
                out_pcm.resize(samples);
                for (size_t i = 0; i < samples; ++i) {
                    const int16_t s = static_cast<int16_t>(ReadLE16(raw.data() + i * 2u));
                    out_pcm[i] = static_cast<float>(s) / 32768.0f;
                }
                out_sample_rate = meta_sample_rate;
                out_channels = meta_channels;
                return true;
            }
        }
    }

    // 2b. Check inline RIFF/WAVE or OggS chunk inside export bytes
    if (FindAndDecodeEmbeddedWav(bytes.data() + s0, s1 - s0, out_pcm, out_sample_rate, out_channels) ||
        FindAndParseEmbeddedOgg(bytes.data() + s0, s1 - s0, out_pcm, out_sample_rate, out_channels)) {
        return true;
    }

    // 2c. Check companion .ubulk file if present
    fs::path ubulk_path = fs::path(file_path);
    ubulk_path.replace_extension(".ubulk");
    std::error_code ec;
    if (fs::is_regular_file(ubulk_path, ec)) {
        std::vector<uint8_t> bulk;
        if (LoadBinaryFile(ubulk_path.string(), bulk, nullptr)) {
            if (FindAndDecodeEmbeddedWav(bulk.data(), bulk.size(), out_pcm, out_sample_rate, out_channels)) {
                return true;
            }
            if (meta_sample_rate > 0 && meta_channels > 0 && bulk.size() >= 2u && (bulk.size() % 2u) == 0) {
                const size_t samples = bulk.size() / 2u;
                out_pcm.resize(samples);
                for (size_t i = 0; i < samples; ++i) {
                    const int16_t s = static_cast<int16_t>(ReadLE16(bulk.data() + i * 2u));
                    out_pcm[i] = static_cast<float>(s) / 32768.0f;
                }
                out_sample_rate = meta_sample_rate;
                out_channels = meta_channels;
                return true;
            }
        }
    }

    if (out_error) *out_error = "No decodable WAV or PCM payload found in SoundWave uasset: " + file_path;
    return false;
}

} // namespace ooovio
