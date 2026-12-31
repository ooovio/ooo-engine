#include "ooovio/uht.h"

#include <cstring>
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>

namespace fs = std::filesystem;

namespace ooovio {
namespace {

static std::string SanitizeFileId(const std::string& stem) {
    std::string r = "FID_";
    for (char c : stem) {
        r.push_back(std::isalnum(static_cast<unsigned char>(c)) ? c : '_');
    }
    return r;
}

static std::string Trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

static bool ContainsTokenCI(const std::string& hay, const std::string& needle) {
    std::string h = hay;
    std::string n = needle;
    for (char& c : h) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (char& c : n) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    size_t pos = h.find(n);
    while (pos != std::string::npos) {
        bool left_ok = (pos == 0) || !(std::isalnum(static_cast<unsigned char>(h[pos - 1])) || h[pos - 1] == '_');
        size_t end = pos + n.size();
        bool right_ok = (end == h.size()) || !(std::isalnum(static_cast<unsigned char>(h[end])) || h[end] == '_');
        if (left_ok && right_ok) return true;
        pos = h.find(n, pos + 1);
    }
    return false;
}

static bool ContainsSubstrCI(const std::string& hay, const std::string& needle) {
    std::string h = hay;
    std::string n = needle;
    for (char& c : h) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (char& c : n) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return h.find(n) != std::string::npos;
}

// Strip /* ... */ and // ... comments while preserving exact 1-based line count
static std::vector<std::string> StripCommentsPreserveLines(const std::vector<std::string>& lines) {
    std::vector<std::string> out(lines.size());
    bool in_block = false;
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string& L = lines[i];
        std::string cur;
        cur.reserve(L.size());
        bool in_str = false;
        for (size_t j = 0; j < L.size(); ++j) {
            if (in_block) {
                if (L[j] == '*' && j + 1 < L.size() && L[j + 1] == '/') {
                    in_block = false;
                    ++j;
                }
                continue;
            }
            if (in_str) {
                cur.push_back(L[j]);
                if (L[j] == '\\' && j + 1 < L.size()) {
                    cur.push_back(L[++j]);
                } else if (L[j] == '"') {
                    in_str = false;
                }
                continue;
            }
            if (L[j] == '"') {
                in_str = true;
                cur.push_back(L[j]);
            } else if (L[j] == '/' && j + 1 < L.size() && L[j + 1] == '/') {
                break;
            } else if (L[j] == '/' && j + 1 < L.size() && L[j + 1] == '*') {
                in_block = true;
                ++j;
            } else {
                cur.push_back(L[j]);
            }
        }
        out[i] = std::move(cur);
    }
    return out;
}

static std::vector<std::string> SplitParams(const std::string& param_list) {
    std::vector<std::string> parts;
    std::string cur;
    int depth_paren = 0;
    int depth_angle = 0;
    int depth_brace = 0;
    for (char c : param_list) {
        if (c == '(') ++depth_paren;
        else if (c == ')') --depth_paren;
        else if (c == '<') ++depth_angle;
        else if (c == '>') --depth_angle;
        else if (c == '{') ++depth_brace;
        else if (c == '}') --depth_brace;

        if (c == ',' && depth_paren == 0 && depth_angle == 0 && depth_brace == 0) {
            std::string t = Trim(cur);
            if (!t.empty()) parts.push_back(t);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    std::string t = Trim(cur);
    if (!t.empty()) parts.push_back(t);
    return parts;
}

// Strip default value (= ...) from one parameter and extract parameter name
static void ParseOneParam(const std::string& raw, int index,
                          std::string& out_clean_with_name,
                          std::string& out_arg_name) {
    // Strip UPARAM(...) prefix if present
    std::string s = Trim(raw);
    if (s.rfind("UPARAM", 0) == 0) {
        size_t lp = s.find('(');
        if (lp != std::string::npos) {
            int depth = 1;
            size_t j = lp + 1;
            for (; j < s.size() && depth > 0; ++j) {
                if (s[j] == '(') ++depth;
                else if (s[j] == ')') --depth;
            }
            s = Trim(s.substr(j));
        }
    }

    // Find top-level '='
    int dp = 0, da = 0, db = 0;
    size_t eq_pos = std::string::npos;
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (c == '(') ++dp;
        else if (c == ')') --dp;
        else if (c == '<') ++da;
        else if (c == '>') --da;
        else if (c == '{') ++db;
        else if (c == '}') --db;
        else if (c == '=' && dp == 0 && da == 0 && db == 0) {
            eq_pos = i;
            break;
        }
    }
    std::string no_def = Trim(eq_pos == std::string::npos ? s : s.substr(0, eq_pos));

    // Extract trailing identifier as param name
    size_t end = no_def.size();
    while (end > 0 && std::isspace(static_cast<unsigned char>(no_def[end - 1]))) --end;
    size_t id_start = end;
    while (id_start > 0 && (std::isalnum(static_cast<unsigned char>(no_def[id_start - 1])) || no_def[id_start - 1] == '_')) {
        --id_start;
    }
    std::string candidate = no_def.substr(id_start, end - id_start);
    std::string prefix = Trim(no_def.substr(0, id_start));

    // If no prefix (e.g. just "int" or "void") or candidate is a C++ type keyword/qualifier, synthesize name
    if (prefix.empty() || candidate.empty() ||
        candidate == "const" || candidate == "int" || candidate == "float" ||
        candidate == "double" || candidate == "bool" || candidate == "void" ||
        candidate == "char" || candidate == "long" || candidate == "short" ||
        candidate == "unsigned" || candidate == "signed") {
        out_arg_name = "_p" + std::to_string(index);
        out_clean_with_name = no_def + " " + out_arg_name;
    } else {
        out_arg_name = candidate;
        out_clean_with_name = no_def;
    }
}

static bool ParseFunctionSignature(const std::string& decl_str, UhtFunctionDecl& fn) {
    // Strip leading virtual / static / FORCEINLINE / inline / explicit
    std::string s = Trim(decl_str);
    // Stop at ';' or '{'
    size_t term = s.find_first_of(";{");
    if (term != std::string::npos) s = Trim(s.substr(0, term));
    if (s.empty()) return false;

    size_t lp = s.find('(');
    size_t rp = s.rfind(')');
    if (lp == std::string::npos || rp == std::string::npos || rp < lp) return false;

    std::string before = Trim(s.substr(0, lp));
    std::string inside = Trim(s.substr(lp + 1, rp - lp - 1));
    std::string after = Trim(s.substr(rp + 1));

    // Check const qualifier in trailing specifiers
    fn.is_const = ContainsTokenCI(after, "const");

    // Extract function name (last identifier in `before`)
    size_t end = before.size();
    while (end > 0 && std::isspace(static_cast<unsigned char>(before[end - 1]))) --end;
    size_t id_start = end;
    while (id_start > 0 && (std::isalnum(static_cast<unsigned char>(before[id_start - 1])) || before[id_start - 1] == '_')) {
        --id_start;
    }
    if (id_start == end) return false;
    fn.func_name = before.substr(id_start, end - id_start);

    std::string ret = Trim(before.substr(0, id_start));
    // Remove leading specifiers from return type
    static const char* kSpecs[] = {"virtual", "static", "inline", "FORCEINLINE", "explicit"};
    bool stripped = true;
    while (stripped) {
        stripped = false;
        for (const char* sp : kSpecs) {
            size_t slen = std::strlen(sp);
            if (ret.size() >= slen && ret.compare(0, slen, sp) == 0 &&
                (ret.size() == slen || std::isspace(static_cast<unsigned char>(ret[slen])))) {
                ret = Trim(ret.substr(slen));
                stripped = true;
            }
        }
    }
    fn.return_type = ret.empty() ? "void" : ret;
    fn.params_with_defaults = inside;

    if (inside.empty() || inside == "void") {
        fn.params_no_defaults.clear();
        fn.arg_names.clear();
        return true;
    }

    auto params = SplitParams(inside);
    std::ostringstream p_clean;
    std::ostringstream a_names;
    for (size_t i = 0; i < params.size(); ++i) {
        std::string pn, an;
        ParseOneParam(params[i], static_cast<int>(i), pn, an);
        if (i > 0) {
            p_clean << ", ";
            a_names << ", ";
        }
        p_clean << pn;
        a_names << an;
    }
    fn.params_no_defaults = p_clean.str();
    fn.arg_names = a_names.str();
    return true;
}

static bool WriteFileIfChanged(const fs::path& path, const std::string& content) {
    std::error_code ec;
    if (path.has_parent_path()) fs::create_directories(path.parent_path(), ec);
    if (fs::is_regular_file(path, ec)) {
        std::ifstream prev(path, std::ios::binary);
        std::ostringstream prev_ss;
        prev_ss << prev.rdbuf();
        if (prev_ss.str() == content) return true;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs << content;
    return true;
}

static bool ExtractBalancedMacroArgs(const std::string& code,
                                     const char* macro_name,
                                     std::string& out_meta,
                                     std::string& out_tail) {
    const size_t nlen = std::strlen(macro_name);
    size_t pos = 0;
    while ((pos = code.find(macro_name, pos)) != std::string::npos) {
        bool left_ok = (pos == 0) || !(std::isalnum(static_cast<unsigned char>(code[pos - 1])) || code[pos - 1] == '_');
        size_t after = pos + nlen;
        bool right_ok = (after < code.size()) && !(std::isalnum(static_cast<unsigned char>(code[after])) || code[after] == '_');
        if (left_ok && right_ok) {
            size_t p = after;
            while (p < code.size() && std::isspace(static_cast<unsigned char>(code[p]))) ++p;
            if (p < code.size() && code[p] == '(') {
                int depth = 1;
                size_t start_args = p + 1;
                size_t q = start_args;
                bool in_str = false;
                while (q < code.size() && depth > 0) {
                    char ch = code[q];
                    if (ch == '"' && (q == 0 || code[q - 1] != '\\')) in_str = !in_str;
                    else if (!in_str) {
                        if (ch == '(') ++depth;
                        else if (ch == ')') --depth;
                    }
                    ++q;
                }
                if (depth == 0) {
                    out_meta = code.substr(start_args, (q - 1) - start_args);
                    out_tail = code.substr(q);
                    return true;
                }
            }
        }
        pos = after;
    }
    return false;
}

} // namespace

UhtResult RunUhtOnHeader(const std::string& header_path,
                         const std::string& out_generated_h,
                         const std::string& module_name) {
    UhtResult res;
    std::ifstream in(header_path);
    if (!in) {
        res.error = "Failed to open header: " + header_path;
        return res;
    }

    std::vector<std::string> raw_lines;
    std::string line;
    while (std::getline(in, line)) raw_lines.push_back(line);
    std::vector<std::string> lines = StripCommentsPreserveLines(raw_lines);

    std::regex class_re(R"(\bclass\s+(?:[A-Z0-9_]+_API\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:final\s*)?:\s*(?:public|protected|private)\s+([A-Za-z_][A-Za-z0-9_:]*))");
    std::regex iface_body_re(R"(\bclass\s+(?:[A-Z0-9_]+_API\s+)?(I[A-Za-z0-9_]+)\b)");
    std::regex struct_re(R"(\bstruct\s+(?:[A-Z0-9_]+_API\s+)?([A-Za-z_][A-Za-z0-9_]*)(?:\s*:\s*public\s+([A-Za-z_][A-Za-z0-9_:]*))?)");
    std::regex uclass_re(R"(\bUCLASS\s*\()");
    std::regex uiface_re(R"(\bUINTERFACE\s*\()");
    std::regex ustruct_re(R"(\bUSTRUCT\s*\()");
    std::regex ufunc_re(R"(\bUFUNCTION\s*\(([^)]*)\)\s*(.*))");
    std::regex genbody_re(R"(\b(?:GENERATED_BODY|GENERATED_USTRUCT_BODY)\s*\()");
    std::regex prop_decl_re(R"(([A-Za-z_][A-Za-z0-9_:<>\*,\s]+?)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|;|\{))");
    std::regex impl_decl_re(R"(\b([A-Za-z_][A-Za-z0-9_]*)_Implementation\s*\()");
    std::regex get_rep_re(R"(\bGetLifetimeReplicatedProps\s*\()");

    bool saw_uclass = false;
    bool saw_uiface = false;
    bool saw_ustruct = false;
    bool in_class_hdr = false;
    bool in_struct_hdr = false;
    bool pending_uprop = false;
    bool pending_uprop_rep = false;
    bool pending_ufunc = false;
    std::string pending_ufunc_meta;
    std::string pending_ufunc_sig;
    int pending_ufunc_line = 0;

    int active_class_idx = -1;
    int active_struct_idx = -1;
    UhtClassDecl cur{};
    UhtStructDecl cur_struct{};
    std::vector<std::string> seen_uinterfaces;

    auto flushPendingUFunc = [&]() {
        if (!pending_ufunc || active_class_idx < 0) return;
        UhtFunctionDecl fn;
        fn.line = pending_ufunc_line;
        fn.is_native_event = ContainsSubstrCI(pending_ufunc_meta, "NativeEvent");
        fn.is_impl_event = ContainsSubstrCI(pending_ufunc_meta, "ImplementableEvent");
        fn.is_rpc = ContainsTokenCI(pending_ufunc_meta, "Server") ||
                    ContainsTokenCI(pending_ufunc_meta, "Client") ||
                    ContainsTokenCI(pending_ufunc_meta, "NetMulticast");
        fn.with_validation = ContainsTokenCI(pending_ufunc_meta, "WithValidation");
        if (ParseFunctionSignature(pending_ufunc_sig, fn)) {
            res.classes[static_cast<size_t>(active_class_idx)].functions.push_back(std::move(fn));
        }
        pending_ufunc = false;
        pending_ufunc_meta.clear();
        pending_ufunc_sig.clear();
    };

    enum class PpBranch { Active, SkipEditor, Other };
    std::vector<PpBranch> pp_stack;

    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string& code = lines[i];

        // Track preprocessor conditionals so #if WITH_EDITORONLY_DATA / #if WITH_EDITOR properties are never emitted
        {
            std::string t = Trim(code);
            if (!t.empty() && t[0] == '#') {
                std::string dir = Trim(t.substr(1));
                auto isEditorCond = [](const std::string& expr) -> int {
                    bool has_ed = (expr.find("WITH_EDITORONLY_DATA") != std::string::npos) ||
                                  (expr.find("WITH_EDITOR") != std::string::npos);
                    if (!has_ed) return 0;
                    bool negated = (expr.find('!') != std::string::npos) ||
                                   (expr.find("== 0") != std::string::npos) ||
                                   (expr.find("==0") != std::string::npos);
                    return negated ? -1 : 1;
                };
                if (dir.rfind("ifdef", 0) == 0 || dir.rfind("ifndef", 0) == 0 ||
                    (dir.rfind("if", 0) == 0 && (dir.size() == 2 || std::isspace(static_cast<unsigned char>(dir[2])) || dir[2] == '('))) {
                    int ec = isEditorCond(dir);
                    if (dir.rfind("ifndef", 0) == 0) ec = -ec;
                    pp_stack.push_back(ec > 0 ? PpBranch::SkipEditor : (ec < 0 ? PpBranch::Active : PpBranch::Other));
                } else if (dir.rfind("elif", 0) == 0) {
                    if (!pp_stack.empty()) {
                        int ec = isEditorCond(dir);
                        if (ec > 0) pp_stack.back() = PpBranch::SkipEditor;
                        else if (pp_stack.back() == PpBranch::SkipEditor) pp_stack.back() = PpBranch::Active;
                        else pp_stack.back() = PpBranch::Other;
                    }
                } else if (dir.rfind("else", 0) == 0) {
                    if (!pp_stack.empty()) {
                        if (pp_stack.back() == PpBranch::SkipEditor) pp_stack.back() = PpBranch::Active;
                        else if (pp_stack.back() == PpBranch::Active) pp_stack.back() = PpBranch::SkipEditor;
                    }
                } else if (dir.rfind("endif", 0) == 0) {
                    if (!pp_stack.empty()) pp_stack.pop_back();
                }
                continue;
            }
            bool skip_editor = false;
            for (PpBranch b : pp_stack) {
                if (b == PpBranch::SkipEditor) { skip_editor = true; break; }
            }
            if (skip_editor) {
                pending_ufunc = false;
                pending_uprop = false;
                continue;
            }
        }

        if (pending_ufunc) {
            std::string trimmed = Trim(code);
            if (!trimmed.empty()) {
                if (!pending_ufunc_sig.empty()) pending_ufunc_sig.push_back(' ');
                pending_ufunc_sig += trimmed;
                if (trimmed.find(';') != std::string::npos || trimmed.find('{') != std::string::npos) {
                    flushPendingUFunc();
                }
            }
            continue;
        }

        if (std::regex_search(code, uclass_re)) {
            saw_uclass = true;
            saw_uiface = false;
            saw_ustruct = false;
            active_class_idx = -1;
        } else if (std::regex_search(code, uiface_re)) {
            saw_uiface = true;
            saw_uclass = false;
            saw_ustruct = false;
            active_class_idx = -1;
        } else if (std::regex_search(code, ustruct_re)) {
            saw_ustruct = true;
            saw_uclass = false;
            saw_uiface = false;
            active_class_idx = -1;
        }

        if (saw_uclass || saw_uiface) {
            std::smatch m;
            if (std::regex_search(code, m, class_re)) {
                cur = UhtClassDecl{};
                cur.class_name = m[1].str();
                cur.base_name = m[2].str();
                cur.is_interface_uclass = saw_uiface;
                if (saw_uiface) seen_uinterfaces.push_back(cur.class_name);
                in_class_hdr = true;
                in_struct_hdr = false;
                saw_uclass = false;
                saw_uiface = false;
            }
        } else if (!seen_uinterfaces.empty() && !in_class_hdr && !in_struct_hdr) {
            std::smatch m;
            if (std::regex_search(code, m, iface_body_re) && code.find(';') == std::string::npos) {
                std::string iname = m[1].str();
                std::string uname = "U" + iname.substr(1);
                if (std::find(seen_uinterfaces.begin(), seen_uinterfaces.end(), uname) != seen_uinterfaces.end()) {
                    cur = UhtClassDecl{};
                    cur.class_name = iname;
                    cur.is_interface_body = true;
                    cur.companion_uclass = uname;
                    in_class_hdr = true;
                    active_class_idx = -1;
                }
            }
        }

        if (saw_ustruct) {
            std::smatch m;
            if (std::regex_search(code, m, struct_re) && code.find(';') == std::string::npos) {
                cur_struct = UhtStructDecl{};
                cur_struct.struct_name = m[1].str();
                cur_struct.base_name = m[2].matched ? m[2].str() : "";
                in_struct_hdr = true;
                in_class_hdr = false;
                saw_ustruct = false;
            }
        }

        if (in_class_hdr && std::regex_search(code, genbody_re)) {
            cur.generated_body_line = static_cast<int>(i + 1);
            res.classes.push_back(cur);
            active_class_idx = static_cast<int>(res.classes.size()) - 1;
            active_struct_idx = -1;
            in_class_hdr = false;
            continue;
        }
        if (in_struct_hdr && std::regex_search(code, genbody_re)) {
            cur_struct.generated_body_line = static_cast<int>(i + 1);
            res.structs.push_back(cur_struct);
            active_struct_idx = static_cast<int>(res.structs.size()) - 1;
            active_class_idx = -1;
            in_struct_hdr = false;
            continue;
        }

        if (active_struct_idx >= 0) {
            std::string pmeta_s, tail_s;
            if (ExtractBalancedMacroArgs(code, "UPROPERTY", pmeta_s, tail_s)) {
                auto tryRecordStructProp = [&](const std::string& decl_str, int line_no) {
                    if (decl_str.find(':') != std::string::npos && decl_str.find("::") == std::string::npos) return;
                    if (decl_str.find('[') != std::string::npos) return;
                    if (ContainsTokenCI(decl_str, "static") || ContainsTokenCI(decl_str, "constexpr")) return;
                    std::smatch dm;
                    if (std::regex_search(decl_str, dm, prop_decl_re)) {
                        std::string tname = Trim(dm[1].str());
                        std::string pname = Trim(dm[2].str());
                        if (!tname.empty() && !pname.empty() &&
                            tname.find("const ") != 0 && tname.find("static ") != 0 &&
                            pname != "operator") {
                            res.structs[static_cast<size_t>(active_struct_idx)].properties.push_back(
                                {tname, pname, line_no, false});
                        }
                    }
                };
                if (!Trim(tail_s).empty() && (tail_s.find(';') != std::string::npos || tail_s.find('=') != std::string::npos || tail_s.find('{') != std::string::npos)) {
                    tryRecordStructProp(tail_s, static_cast<int>(i + 1));
                    pending_uprop = false;
                } else {
                    pending_uprop = true;
                }
            } else if (pending_uprop) {
                std::string trimmed_code = Trim(code);
                if (!trimmed_code.empty()) {
                    if (!(trimmed_code.find(':') != std::string::npos && trimmed_code.find("::") == std::string::npos) &&
                        trimmed_code.find('[') == std::string::npos &&
                        !ContainsTokenCI(trimmed_code, "static") &&
                        !ContainsTokenCI(trimmed_code, "constexpr")) {
                        std::smatch dm;
                        if (std::regex_search(trimmed_code, dm, prop_decl_re)) {
                            std::string tname = Trim(dm[1].str());
                            std::string pname = Trim(dm[2].str());
                            if (!tname.empty() && !pname.empty() &&
                                tname.find("const ") != 0 && tname.find("static ") != 0 &&
                                pname != "operator") {
                                res.structs[static_cast<size_t>(active_struct_idx)].properties.push_back(
                                    {tname, pname, static_cast<int>(i + 1), false});
                            }
                        }
                    }
                    pending_uprop = false;
                }
            }
        }

        if (active_class_idx >= 0) {
            // Record explicit *_Implementation and GetLifetimeReplicatedProps declarations in class body
            std::smatch im;
            if (std::regex_search(code, im, impl_decl_re)) {
                res.classes[static_cast<size_t>(active_class_idx)].declared_impl_names.push_back(im[1].str());
            }
            if (std::regex_search(code, get_rep_re)) {
                res.classes[static_cast<size_t>(active_class_idx)].declares_get_lifetime_replicated_props = true;
            }

            std::string pmeta, tail;
            if (ExtractBalancedMacroArgs(code, "UPROPERTY", pmeta, tail)) {
                bool is_rep = ContainsSubstrCI(pmeta, "Replicated");
                if (is_rep) {
                    res.classes[static_cast<size_t>(active_class_idx)].has_replicated_props = true;
                }
                auto tryRecordProp = [&](const std::string& decl_str, int line_no) -> bool {
                    // Skip bitfields (": 1"), fixed C arrays ("[N]"), static/const/typedef/using
                    if (decl_str.find(':') != std::string::npos && decl_str.find("::") == std::string::npos) return false;
                    if (decl_str.find('[') != std::string::npos) return false;
                    if (ContainsTokenCI(decl_str, "static") || ContainsTokenCI(decl_str, "constexpr")) return false;
                    std::smatch dm;
                    if (std::regex_search(decl_str, dm, prop_decl_re)) {
                        std::string tname = Trim(dm[1].str());
                        std::string pname = Trim(dm[2].str());
                        if (!tname.empty() && !pname.empty() &&
                            tname.find("const ") != 0 && tname.find("static ") != 0 &&
                            pname != "operator") {
                            res.classes[static_cast<size_t>(active_class_idx)].properties.push_back(
                                {tname, pname, line_no, is_rep});
                        }
                        return true;
                    }
                    return false;
                };
                if (!Trim(tail).empty() && (tail.find(';') != std::string::npos || tail.find('=') != std::string::npos || tail.find('{') != std::string::npos)) {
                    tryRecordProp(tail, static_cast<int>(i + 1));
                    pending_uprop = false;
                    pending_uprop_rep = false;
                } else {
                    pending_uprop = true;
                    pending_uprop_rep = is_rep;
                }
            } else if (pending_uprop) {
                std::string trimmed_code = Trim(code);
                if (!trimmed_code.empty()) {
                    bool is_rep = pending_uprop_rep;
                    if (!(trimmed_code.find(':') != std::string::npos && trimmed_code.find("::") == std::string::npos) &&
                        trimmed_code.find('[') == std::string::npos &&
                        !ContainsTokenCI(trimmed_code, "static") &&
                        !ContainsTokenCI(trimmed_code, "constexpr")) {
                        std::smatch dm;
                        if (std::regex_search(trimmed_code, dm, prop_decl_re)) {
                            std::string tname = Trim(dm[1].str());
                            std::string pname = Trim(dm[2].str());
                            if (!tname.empty() && !pname.empty() &&
                                tname.find("const ") != 0 && tname.find("static ") != 0 &&
                                pname != "operator") {
                                res.classes[static_cast<size_t>(active_class_idx)].properties.push_back(
                                    {tname, pname, static_cast<int>(i + 1), is_rep});
                            }
                        }
                    }
                    pending_uprop = false;
                    pending_uprop_rep = false;
                }
            }

            std::smatch fm;
            if (std::regex_search(code, fm, ufunc_re)) {
                pending_ufunc = true;
                pending_ufunc_meta = fm[1].str();
                pending_ufunc_sig = Trim(fm[2].str());
                pending_ufunc_line = static_cast<int>(i + 1);
                if (!pending_ufunc_sig.empty() &&
                    (pending_ufunc_sig.find(';') != std::string::npos || pending_ufunc_sig.find('{') != std::string::npos)) {
                    flushPendingUFunc();
                }
            }
        }
    }

    if (res.classes.empty() && res.structs.empty()) {
        res.ok = true;
        res.generated = false;
        return res;
    }

    std::string stem = fs::path(header_path).stem().string();
    std::string file_id = SanitizeFileId(stem);

    std::ostringstream out;
    out << "// Auto-generated by ooovio-uht from " << fs::path(header_path).filename().string() << "\n"
        << "#pragma once\n"
        << "#include \"CoreMinimal.h\"\n"
        << "#ifdef CURRENT_FILE_ID\n"
        << "#undef CURRENT_FILE_ID\n"
        << "#endif\n"
        << "#define CURRENT_FILE_ID " << file_id << "\n\n";

    // Auto-forward-declare class/struct pointer & reference types referenced in UFUNCTION signatures
    {
        std::vector<std::string> fwd_classes;
        std::vector<std::string> fwd_structs;
        auto isKnownCore = [](const std::string& t) {
            static const char* kSkip[] = {
                "FString", "FName", "FText", "FVector", "FVector2D", "FVector3f", "FVector4", "FVector4f",
                "FRotator", "FQuat", "FTransform", "FColor", "FLinearColor", "FBox", "FBox2D", "FGuid",
                "FKey", "FHitResult", "FOverlapResult", "FGameplayTag", "FGameplayTagContainer",
                "FLifetimeProperty", "FActorSpawnParameters", "FTraceHandle", "FTraceDatum",
                "FTimerHandle", "FTimerDelegate", "FSoftObjectPath", "FPrimaryAssetId", "FPrimaryAssetType",
                "FObjectInitializer", "FArchive", "FVector_NetQuantize", "FVector_NetQuantize10",
                "FVector_NetQuantize100", "FVector_NetQuantizeNormal", "FPrimitiveInstanceId",
                "FActorTickFunction", "FActorComponentTickFunction", "FInstancedStruct", "FGeometry",
                "FAnchors", "FMargin", "FSlateColor", "FSlateBrush", "FInputActionValue", "FInputActionInstance",
                "FPoseSnapshot", "FRuntimeFloatCurve",
                "UObject", "UClass", "UWorld", "ULevel", "UGameInstance", "UEngine",
                "AActor", "APawn", "ACharacter", "AController", "APlayerController", "AGameModeBase",
                "AGameStateBase", "APlayerState", "UActorComponent", "USceneComponent", "UPrimitiveComponent",
                "UStaticMeshComponent", "USkeletalMeshComponent", "UStaticMesh", "USkeletalMesh",
                "UDataAsset", "UPrimaryDataAsset", "UAnimSequence", "UAnimMontage", "UAnimInstance",
                "UTexture2D", "UMaterialInterface", "UMaterialInstanceDynamic", "USoundBase", "USoundCue",
                "UAudioComponent", "UInputComponent", "UUserWidget", "UInterface", "IInterface"
            };
            for (const char* s : kSkip) if (t == s) return true;
            return false;
        };
        auto addUnique = [](std::vector<std::string>& v, const std::string& x) {
            if (std::find(v.begin(), v.end(), x) == v.end()) v.push_back(x);
        };
        std::regex ptr_ref_re(R"(\b([AUF][A-Z][A-Za-z0-9_]*)\s*[\*&])");
        for (const auto& c : res.classes) {
            for (const auto& f : c.functions) {
                std::string sig = f.return_type + " " + f.params_no_defaults;
                for (std::sregex_iterator it(sig.begin(), sig.end(), ptr_ref_re), end; it != end; ++it) {
                    std::string tn = (*it)[1].str();
                    if (isKnownCore(tn) || tn == c.class_name) continue;
                    bool is_local_struct = false;
                    for (const auto& s : res.structs) if (s.struct_name == tn) is_local_struct = true;
                    if (is_local_struct || tn[0] == 'F') addUnique(fwd_structs, tn);
                    else addUnique(fwd_classes, tn);
                }
            }
        }
        for (const auto& fc : fwd_classes) out << "class " << fc << ";\n";
        for (const auto& fs_name : fwd_structs) out << "struct " << fs_name << ";\n";
        if (!fwd_classes.empty() || !fwd_structs.empty()) out << "\n";
    }

    for (const auto& s : res.structs) {
        out << "#define " << file_id << "_" << s.generated_body_line << "_GENERATED_BODY \\\n";
        if (!s.base_name.empty()) {
            out << "    using Super = " << s.base_name << "; \\\n";
        }
        out << "    using ThisClass = " << s.struct_name << "; \\\n"
            << "    static UScriptStruct* StaticStruct() { \\\n"
            << "        static UScriptStruct* St = ::ooovio::ClassRegistry::Get().RegisterStruct(\""
            << s.struct_name << "\", sizeof(" << s.struct_name << ")); \\\n"
            << "        return St; \\\n"
            << "    } \\\n"
            << "    static void _ooovio_apply_struct_props(" << s.struct_name
            << "& _Dst, const std::unordered_map<std::string, ::ooovio::FReflectedPropValue>& _Props) { \\\n"
            << "        (void)_Dst; (void)_Props; \\\n";
        for (const auto& sp : s.properties) {
            out << "        if (auto _it = _Props.find(\"" << sp.prop_name << "\"); _it != _Props.end()) { "
                << "::ooovio::AssignReflectedField(_Dst." << sp.prop_name << ", _it->second); } \\\n";
        }
        out << "    }\n\n";
    }

    std::ostringstream gen_cpp;
    gen_cpp << "// Auto-generated by ooovio-uht from " << fs::path(header_path).filename().string() << "\n"
            << "#ifndef OOOVIO_GEN_CPP_" << file_id << "\n"
            << "#define OOOVIO_GEN_CPP_" << file_id << "\n"
            << "#include \"" << header_path << "\"\n\n";
    bool any_gen_cpp_body = false;

    for (const auto& c : res.classes) {
        if (c.is_interface_body) {
            out << "#define " << file_id << "_" << c.generated_body_line << "_GENERATED_BODY \\\n"
                << "public: \\\n"
                << "    using UClassType = " << c.companion_uclass << "; \\\n"
                << "    using ThisClass = " << c.class_name << "; \\\n"
                << "    static UClass* _getUObjectClass() { return " << c.companion_uclass << "::StaticClass(); } \\\n"
                << "    virtual ~" << c.class_name << "() = default; \\\n";
            for (const auto& f : c.functions) {
                if (!f.is_native_event) continue;
                const std::string cq = f.is_const ? " const" : "";
                bool already_decl = std::find(c.declared_impl_names.begin(), c.declared_impl_names.end(), f.func_name) != c.declared_impl_names.end();
                if (!already_decl) {
                    if (f.return_type == "void") {
                        out << "    virtual void " << f.func_name << "_Implementation(" << f.params_no_defaults << ")" << cq << " {} \\\n";
                    } else {
                        out << "    virtual " << f.return_type << " " << f.func_name << "_Implementation(" << f.params_no_defaults << ")" << cq << " { return " << f.return_type << "{}; } \\\n";
                    }
                }
                std::string exec_params = "UObject* _Obj";
                if (!f.params_with_defaults.empty() && f.params_with_defaults != "void") {
                    exec_params += ", " + f.params_with_defaults;
                }
                if (f.return_type == "void") {
                    out << "    static void Execute_" << f.func_name << "(" << exec_params << ") { if (auto* _I = dynamic_cast<" << c.class_name << "*>(_Obj)) { _I->" << f.func_name << "_Implementation(" << f.arg_names << "); } } \\\n";
                } else {
                    out << "    static " << f.return_type << " Execute_" << f.func_name << "(" << exec_params << ") { if (auto* _I = dynamic_cast<" << c.class_name << "*>(_Obj)) { return _I->" << f.func_name << "_Implementation(" << f.arg_names << "); } return " << f.return_type << "{}; } \\\n";
                }
                // Also define IName::Func forwarding to Func_Implementation in .gen.cpp
                any_gen_cpp_body = true;
                if (f.return_type == "void") {
                    gen_cpp << "void " << c.class_name << "::" << f.func_name << "(" << f.params_no_defaults << ")" << cq
                            << " { " << f.func_name << "_Implementation(" << f.arg_names << "); }\n";
                } else {
                    gen_cpp << f.return_type << " " << c.class_name << "::" << f.func_name << "(" << f.params_no_defaults << ")" << cq
                            << " { return " << f.func_name << "_Implementation(" << f.arg_names << "); }\n";
                }
            }
            out << "private:\n\n";
            continue;
        }

        out << "#define " << file_id << "_" << c.generated_body_line << "_GENERATED_BODY \\\n"
            << "public: \\\n"
            << "    using Super = " << c.base_name << "; \\\n"
            << "    using ThisClass = " << c.class_name << "; \\\n"
            << "    template <typename _T = " << c.class_name << "> \\\n"
            << "    static UObject* _ooovio_create_inst() { \\\n"
            << "        if constexpr (std::is_default_constructible_v<_T> && !std::is_abstract_v<_T>) { return new _T(); } \\\n"
            << "        else if constexpr (std::is_constructible_v<_T, const FObjectInitializer&> && !std::is_abstract_v<_T>) { return new _T(FObjectInitializer::Get()); } \\\n"
            << "        else { return nullptr; } \\\n"
            << "    } \\\n"
            << "    static UClass* StaticClass() { \\\n"
            << "        static UClass* Cls = []() { \\\n"
            << "            UClass* C = ::ooovio::ClassRegistry::Get().RegisterClass( \\\n"
            << "                \"/Script/" << module_name << "." << c.class_name << "\", \"" << c.class_name << "\", \\\n"
            << "                " << c.base_name << "::StaticClass(), \\\n"
            << "                []() -> UObject* { return _ooovio_create_inst<" << c.class_name << ">(); }); \\\n";
        for (const auto& f : c.functions) {
            out << "            C->AddFunction(FName(TEXT(\"" << f.func_name << "\"))); \\\n";
        }
        if (!c.properties.empty()) {
            out << "            _ooovio_register_properties(C); \\\n";
        }
        out << "            return C; \\\n"
            << "        }(); \\\n"
            << "        return Cls; \\\n"
            << "    } \\\n";
        if (!c.properties.empty()) {
            out << "    static void _ooovio_register_properties(UClass* C); \\\n";
            any_gen_cpp_body = true;
            gen_cpp << "void " << c.class_name << "::_ooovio_register_properties(UClass* C) {\n";
            for (const auto& p : c.properties) {
                gen_cpp << "    ::ooovio::RegisterReflectedProperty(C, \"" << p.prop_name
                        << "\", &" << c.class_name << "::" << p.prop_name
                        << ", " << (p.is_replicated ? "true" : "false") << ");\n";
            }
            gen_cpp << "}\n";
        }
        out << "    virtual UClass* GetClass() const override { return StaticClass(); } \\\n"
            << "    inline static const UClass* const _ooovio_reg_" << c.class_name << "_ = StaticClass(); \\\n";

        if (c.has_replicated_props && !c.declares_get_lifetime_replicated_props) {
            out << "    virtual void GetLifetimeReplicatedProps(TArray<class FLifetimeProperty>& OutLifetimeProps) const override; \\\n";
        }

        // Emit _Implementation / _Validate declarations for NativeEvent & RPC UFUNCTIONs
        for (const auto& f : c.functions) {
            const std::string cq = f.is_const ? " const" : "";
            if (f.is_native_event || f.is_rpc) {
                bool already_decl = std::find(c.declared_impl_names.begin(), c.declared_impl_names.end(), f.func_name) != c.declared_impl_names.end();
                if (!already_decl) {
                    out << "    virtual " << f.return_type << " " << f.func_name << "_Implementation(" << f.params_no_defaults << ")" << cq << "; \\\n";
                }
                if (f.is_rpc && f.with_validation) {
                    out << "    virtual bool " << f.func_name << "_Validate(" << f.params_no_defaults << "); \\\n";
                }
                any_gen_cpp_body = true;
                if (f.return_type == "void") {
                    gen_cpp << "void " << c.class_name << "::" << f.func_name << "(" << f.params_no_defaults << ")" << cq << " { ";
                    if (f.is_rpc && f.with_validation) {
                        gen_cpp << "if (!" << f.func_name << "_Validate(" << f.arg_names << ")) return; ";
                    }
                    gen_cpp << f.func_name << "_Implementation(" << f.arg_names << "); }\n";
                } else {
                    gen_cpp << f.return_type << " " << c.class_name << "::" << f.func_name << "(" << f.params_no_defaults << ")" << cq
                            << " { return " << f.func_name << "_Implementation(" << f.arg_names << "); }\n";
                }
            } else if (f.is_impl_event) {
                any_gen_cpp_body = true;
                if (f.return_type == "void") {
                    gen_cpp << "void " << c.class_name << "::" << f.func_name << "(" << f.params_no_defaults << ")" << cq << " {}\n";
                } else {
                    gen_cpp << f.return_type << " " << c.class_name << "::" << f.func_name << "(" << f.params_no_defaults << ")" << cq
                            << " { return " << f.return_type << "{}; }\n";
                }
            }
        }

        out << "private:\n\n";
    }

    gen_cpp << "#endif // OOOVIO_GEN_CPP_" << file_id << "\n";

    fs::path out_p(out_generated_h);
    if (!WriteFileIfChanged(out_p, out.str())) {
        res.error = "Failed to write generated header: " + out_generated_h;
        return res;
    }

    fs::path gen_cpp_p = out_p.parent_path() / (stem + ".gen.cpp");
    if (!WriteFileIfChanged(gen_cpp_p, gen_cpp.str())) {
        res.error = "Failed to write generated source: " + gen_cpp_p.string();
        return res;
    }

    res.ok = true;
    res.generated = true;
    res.has_gen_cpp_body = any_gen_cpp_body;
    res.gen_cpp_path = gen_cpp_p.string();
    return res;
}

} // namespace ooovio
