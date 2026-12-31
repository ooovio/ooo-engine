#include "CoreMinimal.h"
#include "Misc/CommandLine.h"
#include "Misc/Paths.h"
#include "Misc/FileHelper.h"
#include "Serialization/JsonSerializer.h"
#include "SQLiteDatabase.h"
#include "SQLitePreparedStatement.h"
#include "InputCoreTypes.h"
#include "ooovio/pak_vfs.h"
#include "ooovio/window.h"

#include <algorithm>
#include <sqlite3.h>
#include <sys/stat.h>
#include <time.h>

#include <atomic>
#include <cctype>
#include <cerrno>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <locale>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <vector>
#if defined(__APPLE__)
#include <xlocale.h>
#endif

namespace fs = std::filesystem;

// ============================================================================
// FName table (case-insensitive, UUIDv7-backed!)
// ============================================================================
namespace {

struct FNameEntry {
    ooovio::Uuid7 Id;
    std::string Display;
    std::string Lower;
};

struct FNameTable {
    std::mutex Mutex;
    std::vector<FNameEntry> Entries;
    std::unordered_map<std::string, int32> LowerToIndex;
    std::unordered_map<ooovio::Uuid7, int32> IdToIndex;

    FNameTable() {
        Entries.push_back({ooovio::Uuid7::Nil(), "None", "none"});
        LowerToIndex["none"] = 0;
    }

    static FNameTable& Get() {
        static FNameTable T;
        return T;
    }

    int32 FindOrAdd(const char* S) {
        if (!S || !*S) return 0;
        std::string disp(S);
        std::string low = disp;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (low == "none") return 0;
        std::lock_guard<std::mutex> lk(Mutex);
        auto it = LowerToIndex.find(low);
        if (it != LowerToIndex.end()) return it->second;
        int32 idx = static_cast<int32>(Entries.size());
        ooovio::Uuid7 id = ooovio::Uuid7::New();
        Entries.push_back({id, std::move(disp), low});
        LowerToIndex[std::move(low)] = idx;
        IdToIndex[id] = idx;
        return idx;
    }

    FString GetString(int32 Idx) {
        std::lock_guard<std::mutex> lk(Mutex);
        if (Idx <= 0 || Idx >= static_cast<int32>(Entries.size())) return FString("None");
        return FString(Entries[static_cast<size_t>(Idx)].Display);
    }

    ooovio::Uuid7 GetId(int32 Idx) {
        std::lock_guard<std::mutex> lk(Mutex);
        if (Idx <= 0 || Idx >= static_cast<int32>(Entries.size())) return ooovio::Uuid7::Nil();
        return Entries[static_cast<size_t>(Idx)].Id;
    }
};

} // namespace

FName::FName(const TCHAR* Str) : Index(FNameTable::Get().FindOrAdd(Str)) {}
FName::FName(const FString& Str) : Index(FNameTable::Get().FindOrAdd(*Str)) {}
FString FName::ToString() const { return FNameTable::Get().GetString(Index); }
ooovio::Uuid7 FName::GetEntryId() const { return FNameTable::Get().GetId(Index); }

// ============================================================================
// PlatformMisc & PlatformTime
// ============================================================================
namespace {
std::atomic<bool> g_exit_requested{false};
std::atomic<int32> g_exit_status{0};
} // namespace

void FPlatformMisc::RequestExit(bool Force) {
    g_exit_requested.store(true);
    if (Force) std::exit(g_exit_status.load());
}

void FPlatformMisc::RequestExitWithStatus(bool Force, uint8 ReturnCode) {
    g_exit_status.store(static_cast<int32>(ReturnCode));
    g_exit_requested.store(true);
    if (Force) std::exit(static_cast<int32>(ReturnCode));
}

bool FPlatformMisc::IsExitRequested() { return g_exit_requested.load(); }
int32 FPlatformMisc::GetExitStatus() { return g_exit_status.load(); }
void FPlatformMisc::ResetExitRequest() {
    g_exit_requested.store(false);
    g_exit_status.store(0);
}

double FPlatformTime::Seconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ============================================================================
// UObject / UClass Registries (UUIDv7-indexed!)
// ============================================================================
namespace ooovio {

struct ClassRegistryState {
    std::mutex Mutex;
    std::vector<std::unique_ptr<UClass>> Classes;
    std::unordered_map<Uuid7, UClass*> ById;
    std::unordered_map<std::string, UClass*> ByPath;
    std::unordered_map<std::string, UClass*> ByName;
    std::vector<std::unique_ptr<UScriptStruct>> Structs;
    std::unordered_map<std::string, UScriptStruct*> StructsByName;
};

static ClassRegistryState& GetClassRegState() {
    static ClassRegistryState S;
    return S;
}

ClassRegistry& ClassRegistry::Get() {
    static ClassRegistry R;
    return R;
}

UClass* ClassRegistry::RegisterClass(const char* ScriptPath, const char* ClassName,
                                     UClass* SuperClass, UObjectFactoryFn Factory) {
    auto& S = GetClassRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    std::string sp = ScriptPath ? ScriptPath : "";
    auto it = S.ByPath.find(sp);
    if (it != S.ByPath.end()) {
        // Hot-reload support: refresh factory & invalidate stale CDO while preserving UClass* and UUIDv7 ClassId
        UClass* existing = it->second;
        if (Factory && existing->Factory != Factory) {
            existing->Factory = Factory;
            existing->ClassDefaultObject = nullptr;
        }
        return existing;
    }

    auto Cls = std::make_unique<UClass>();
    Cls->ClassId = Uuid7::New();
    Cls->ScriptPath = FString(sp);
    Cls->ClassName = FString(ClassName ? ClassName : "");
    Cls->SuperClass = SuperClass;
    Cls->Factory = Factory;

    UClass* Raw = Cls.get();
    S.ById[Raw->ClassId] = Raw;
    if (!sp.empty()) S.ByPath[sp] = Raw;
    if (ClassName && *ClassName) {
        std::string cn(ClassName);
        S.ByName[cn] = Raw;
        // Also strip UE A/U prefix for script path lookups like /Script/SampleGame.ParkMode -> AParkMode
        if (cn.size() > 1 && (cn[0] == 'A' || cn[0] == 'U')) {
            std::string stripped = cn.substr(1);
            S.ByName[stripped] = Raw;
            auto dot = sp.rfind('.');
            if (dot != std::string::npos) {
                std::string strippedPath = sp.substr(0, dot + 1) + stripped;
                S.ByPath[strippedPath] = Raw;
            }
        }
    }
    S.Classes.push_back(std::move(Cls));
    return Raw;
}

UClass* ClassRegistry::FindClassById(const Uuid7& id) const {
    auto& S = GetClassRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    auto it = S.ById.find(id);
    return it != S.ById.end() ? it->second : nullptr;
}

UClass* ClassRegistry::FindClassByPath(const std::string& path) const {
    auto& S = GetClassRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    auto it = S.ByPath.find(path);
    return it != S.ByPath.end() ? it->second : nullptr;
}

UClass* ClassRegistry::FindClassByName(const std::string& name) const {
    auto& S = GetClassRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    auto it = S.ByName.find(name);
    return it != S.ByName.end() ? it->second : nullptr;
}

void ClassRegistry::GetAllClasses(std::vector<UClass*>& OutClasses) const {
    auto& S = GetClassRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    OutClasses.clear();
    OutClasses.reserve(S.Classes.size());
    for (const auto& c : S.Classes) {
        if (c) OutClasses.push_back(c.get());
    }
}

UScriptStruct* ClassRegistry::RegisterStruct(const char* StructName, size_t Size) {
    auto& S = GetClassRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    std::string key = StructName ? StructName : "";
    auto it = S.StructsByName.find(key);
    if (it != S.StructsByName.end()) return it->second;
    auto st = std::make_unique<UScriptStruct>();
    st->StructId = Uuid7::New();
    st->StructName = FString(key);
    st->StructSize = Size;
    UScriptStruct* raw = st.get();
    S.StructsByName[key] = raw;
    S.Structs.push_back(std::move(st));
    return raw;
}

UScriptStruct* ClassRegistry::FindStructByName(const std::string& name) const {
    auto& S = GetClassRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    auto it = S.StructsByName.find(name);
    return it != S.StructsByName.end() ? it->second : nullptr;
}

struct ObjectRegistryState {
    std::mutex Mutex;
    std::unordered_map<Uuid7, UObject*> Objects;
};

static ObjectRegistryState& GetObjRegState() {
    static ObjectRegistryState S;
    return S;
}

ObjectRegistry& ObjectRegistry::Get() {
    static ObjectRegistry R;
    return R;
}

Uuid7 ObjectRegistry::RegisterObject(UObject* Obj) {
    Uuid7 id = Uuid7::New();
    auto& S = GetObjRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    S.Objects[id] = Obj;
    return id;
}

void ObjectRegistry::UnregisterObject(const Uuid7& id) {
    auto& S = GetObjRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    S.Objects.erase(id);
}

bool ObjectRegistry::RebindObjectId(UObject* Obj, const Uuid7& NewId) {
    if (!Obj || !NewId.IsValid()) return false;
    auto& S = GetObjRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    if (Obj->ObjectId.IsValid()) {
        auto old_it = S.Objects.find(Obj->ObjectId);
        if (old_it != S.Objects.end() && old_it->second == Obj) {
            S.Objects.erase(old_it);
        }
    }
    Obj->ObjectId = NewId;
    S.Objects[NewId] = Obj;
    return true;
}

UObject* ObjectRegistry::FindObjectById(const Uuid7& id) const {
    auto& S = GetObjRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    auto it = S.Objects.find(id);
    return it != S.Objects.end() ? it->second : nullptr;
}

void ObjectRegistry::GetAllObjects(std::vector<UObject*>& OutObjects) const {
    auto& S = GetObjRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    OutObjects.clear();
    OutObjects.reserve(S.Objects.size());
    for (const auto& kv : S.Objects) OutObjects.push_back(kv.second);
}

size_t ObjectRegistry::Count() const {
    auto& S = GetObjRegState();
    std::lock_guard<std::mutex> lk(S.Mutex);
    return S.Objects.size();
}

void ObjectRegistry::DestroyAll() {
    std::vector<UObject*> to_delete;
    {
        auto& S = GetObjRegState();
        std::lock_guard<std::mutex> lk(S.Mutex);
        to_delete.reserve(S.Objects.size());
        for (auto& kv : S.Objects) to_delete.push_back(kv.second);
        S.Objects.clear();
    }
    for (UObject* o : to_delete) delete o;
}

} // namespace ooovio

UObject::UObject() {
    ObjectId = ooovio::ObjectRegistry::Get().RegisterObject(this);
}

UObject::~UObject() {
    ooovio::ObjectRegistry::Get().UnregisterObject(ObjectId);
}

UClass* UObject::StaticClass() {
    static UClass* Cls = ooovio::ClassRegistry::Get().RegisterClass(
        "/Script/CoreUObject.Object", "UObject", nullptr, []() -> UObject* { return new UObject(); });
    return Cls;
}

// ============================================================================
// FCommandLine & FParse
// ============================================================================
namespace {
std::string g_command_line;
} // namespace

const TCHAR* FCommandLine::Get() { return g_command_line.c_str(); }

void FCommandLine::Set(const TCHAR* NewCmdLine) {
    g_command_line = NewCmdLine ? NewCmdLine : "";
}

void FCommandLine::SetFromArgv(int argc, char** argv) {
    std::string out;
    for (int i = 1; i < argc; ++i) {
        if (!out.empty()) out.push_back(' ');
        std::string a = argv[i] ? argv[i] : "";
        if (a.find(' ') != std::string::npos) {
            out.push_back('"');
            out += a;
            out.push_back('"');
        } else {
            out += a;
        }
    }
    g_command_line = std::move(out);
}

static bool IsBoundaryChar(char c) {
    return c == '\0' || std::isspace(static_cast<unsigned char>(c)) || c == '"' || c == ',' || c == ')';
}

bool FParse::Param(const TCHAR* Stream, const TCHAR* Match) {
    if (!Stream || !Match || !*Match) return false;
    const size_t mlen = std::strlen(Match);
    const char* p = Stream;
    while (*p) {
        if (*p == '-' || *p == '/') {
            const char* start = p + 1;
            if (start == p + 1 && (p == Stream || std::isspace(static_cast<unsigned char>(*(p - 1))))) {
                bool eq = true;
                for (size_t i = 0; i < mlen; ++i) {
                    if (std::tolower(static_cast<unsigned char>(start[i])) !=
                        std::tolower(static_cast<unsigned char>(Match[i]))) {
                        eq = false;
                        break;
                    }
                }
                if (eq && (IsBoundaryChar(start[mlen]) || start[mlen] == '=')) return true;
            }
        }
        ++p;
    }
    return false;
}

bool FParse::Value(const TCHAR* Stream, const TCHAR* Match, FString& Value, bool bShouldStopOnSeparator) {
    if (!Stream || !Match || !*Match) return false;
    const size_t mlen = std::strlen(Match);
    const char* p = Stream;
    while (*p) {
        bool boundary = (p == Stream) || std::isspace(static_cast<unsigned char>(*(p - 1))) || *(p - 1) == '-' || *(p - 1) == '/';
        if (boundary) {
            bool eq = true;
            for (size_t i = 0; i < mlen; ++i) {
                if (std::tolower(static_cast<unsigned char>(p[i])) !=
                    std::tolower(static_cast<unsigned char>(Match[i]))) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                const char* val = p + mlen;
                if (*val == '"') {
                    ++val;
                    const char* end = std::strchr(val, '"');
                    Value = end ? FString(static_cast<int32>(end - val), val) : FString(val);
                    return true;
                }
                const char* end = val;
                while (*end && !std::isspace(static_cast<unsigned char>(*end))) {
                    if (bShouldStopOnSeparator && (*end == ',' || *end == ')' || *end == ';')) break;
                    ++end;
                }
                Value = FString(static_cast<int32>(end - val), val);
                return true;
            }
        }
        ++p;
    }
    return false;
}

bool FParse::Value(const TCHAR* Stream, const TCHAR* Match, int32& Out) {
    FString S;
    if (!Value(Stream, Match, S)) return false;
    Out = FCString::Atoi(*S);
    return true;
}
bool FParse::Value(const TCHAR* Stream, const TCHAR* Match, uint32& Out) {
    FString S;
    if (!Value(Stream, Match, S)) return false;
    Out = static_cast<uint32>(std::strtoul(*S, nullptr, 10));
    return true;
}
bool FParse::Value(const TCHAR* Stream, const TCHAR* Match, float& Out) {
    FString S;
    if (!Value(Stream, Match, S)) return false;
    Out = FCString::Atof(*S);
    return true;
}
bool FParse::Value(const TCHAR* Stream, const TCHAR* Match, double& Out) {
    FString S;
    if (!Value(Stream, Match, S)) return false;
    Out = FCString::Atod(*S);
    return true;
}

// ============================================================================
// FPaths & FFileHelper
// ============================================================================
namespace {
FString g_project_dir = ".";
FString g_engine_dir = ".";
} // namespace

FString FPaths::ProjectDir() { return g_project_dir; }
FString FPaths::ProjectContentDir() { return g_project_dir / TEXT("Content"); }
FString FPaths::ProjectSavedDir() { return g_project_dir / TEXT("Saved"); }
FString FPaths::ProjectConfigDir() { return g_project_dir / TEXT("Config"); }
FString FPaths::EngineDir() { return g_engine_dir; }

void FPaths::SetProjectDir(const FString& InDir) { g_project_dir = InDir; }
void FPaths::SetEngineDir(const FString& InDir) { g_engine_dir = InDir; }

bool FPaths::FileExists(const FString& InPath) {
    std::error_code ec;
    return fs::is_regular_file(fs::path(InPath.Std()), ec);
}

bool FPaths::DirectoryExists(const FString& InPath) {
    std::error_code ec;
    return fs::is_directory(fs::path(InPath.Std()), ec);
}

bool FPaths::CollapseRelativeDirectories(FString& InPath) {
    fs::path p = fs::path(InPath.Std()).lexically_normal();
    InPath = FString(p.string());
    return true;
}

FString FPaths::ConvertRelativePathToFull(const FString& InPath) {
    std::error_code ec;
    fs::path p = fs::absolute(fs::path(InPath.Std()), ec).lexically_normal();
    return FString(p.string());
}

FString FPaths::GetPath(const FString& InPath) {
    return FString(fs::path(InPath.Std()).parent_path().string());
}
FString FPaths::GetCleanFilename(const FString& InPath) {
    return FString(fs::path(InPath.Std()).filename().string());
}
FString FPaths::GetBaseFilename(const FString& InPath, bool bRemovePath) {
    fs::path p(InPath.Std());
    if (bRemovePath) return FString(p.stem().string());
    return FString((p.parent_path() / p.stem()).string());
}
FString FPaths::GetExtension(const FString& InPath, bool bIncludeDot) {
    std::string ext = fs::path(InPath.Std()).extension().string();
    if (!bIncludeDot && !ext.empty() && ext[0] == '.') ext.erase(ext.begin());
    return FString(ext);
}

bool FFileHelper::LoadFileToArray(TArray<uint8>& Result, const TCHAR* Filename) {
    if (!Filename) return false;
    std::ifstream f(Filename, std::ios::binary | std::ios::ate);
    if (!f) {
        std::vector<uint8_t> pak_bytes;
        if (ooovio::PakVFS::Get().ReadFile(Filename, pak_bytes)) {
            Result.SetNumUninitialized(static_cast<int32>(pak_bytes.size()));
            if (!pak_bytes.empty()) std::memcpy(Result.GetData(), pak_bytes.data(), pak_bytes.size());
            return true;
        }
        return false;
    }
    auto sz = f.tellg();
    if (sz < 0) return false;
    f.seekg(0, std::ios::beg);
    Result.SetNumUninitialized(static_cast<int32>(sz));
    if (sz > 0 && !f.read(reinterpret_cast<char*>(Result.GetData()), sz)) return false;
    return true;
}

bool FFileHelper::LoadFileToString(FString& Result, const TCHAR* Filename) {
    if (!Filename) return false;
    std::ifstream f(Filename, std::ios::binary);
    if (!f) {
        std::vector<uint8_t> pak_bytes;
        if (ooovio::PakVFS::Get().ReadFile(Filename, pak_bytes)) {
            Result = FString(static_cast<int32>(pak_bytes.size()), reinterpret_cast<const char*>(pak_bytes.data()));
            return true;
        }
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    Result = FString(ss.str());
    return true;
}

bool FFileHelper::SaveStringToFile(const FString& String, const TCHAR* Filename, EEncodingOptions) {
    if (!Filename) return false;
    std::error_code ec;
    fs::path p(Filename);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::ofstream f(Filename, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(String.Std().data(), static_cast<std::streamsize>(String.Std().size()));
    return static_cast<bool>(f);
}

bool FFileHelper::SaveArrayToFile(const TArray<uint8>& Array, const TCHAR* Filename) {
    if (!Filename) return false;
    std::error_code ec;
    fs::path p(Filename);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::ofstream f(Filename, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (Array.Num() > 0) {
        f.write(reinterpret_cast<const char*>(Array.GetData()), Array.Num());
    }
    return static_cast<bool>(f);
}

// ============================================================================
// RFC 8259 JSON Deserializer
// ============================================================================
namespace {

bool ParseFiniteDoubleClassic(const char* begin, size_t len, double& out) {
    if (!begin || len == 0) return false;
    char stack_buf[64];
    std::string heap_buf;
    const char* buf = nullptr;
    if (len < sizeof(stack_buf)) {
        std::memcpy(stack_buf, begin, len);
        stack_buf[len] = '\0';
        buf = stack_buf;
    } else {
        heap_buf.assign(begin, len);
        buf = heap_buf.c_str();
    }

    char* ep = nullptr;
    double v = 0.0;
    errno = 0;
#if defined(_WIN32)
    static _locale_t c_loc = _create_locale(LC_NUMERIC, "C");
    if (c_loc) {
        v = _strtod_l(buf, &ep, c_loc);
    } else {
        std::istringstream iss(std::string(buf, len));
        iss.imbue(std::locale::classic());
        if (!(iss >> v) || !iss.eof() || !std::isfinite(v)) return false;
        out = v;
        return true;
    }
#elif defined(__APPLE__) || defined(__linux__)
    static locale_t c_loc = newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(0));
    if (c_loc) {
        v = strtod_l(buf, &ep, c_loc);
    } else {
        std::istringstream iss(std::string(buf, len));
        iss.imbue(std::locale::classic());
        if (!(iss >> v) || !iss.eof() || !std::isfinite(v)) return false;
        out = v;
        return true;
    }
#else
    std::istringstream iss(std::string(buf, len));
    iss.imbue(std::locale::classic());
    if (!(iss >> v) || !iss.eof() || !std::isfinite(v)) return false;
    out = v;
    return true;
#endif
    if (ep != buf + len || errno == ERANGE || !std::isfinite(v)) {
        // Underflow to 0.0 sets ERANGE on some libcs while still finite; allow finite underflow.
        if (errno == ERANGE && ep == buf + len && std::isfinite(v) && std::fabs(v) < 1.0) {
            out = v;
            return true;
        }
        return false;
    }
    out = v;
    return true;
}

void AppendUtf8(std::string& Out, uint32_t cp) {
    if (cp < 0x80u) {
        Out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        Out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        Out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        Out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        Out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        Out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        Out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        Out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        Out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        Out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : S(src), Pos(0) {}

    TSharedPtr<FJsonValue> ParseValue() {
        SkipWs();
        if (Pos >= S.size()) return nullptr;
        char c = S[Pos];
        if (c == '{') return ParseObject();
        if (c == '[') return ParseArray();
        if (c == '"') {
            std::string str;
            if (!ParseString(str)) return nullptr;
            return FJsonValue::MakeString(FString(std::move(str)));
        }
        if (c == 't' && S.compare(Pos, 4, "true") == 0) { Pos += 4; return FJsonValue::MakeBool(true); }
        if (c == 'f' && S.compare(Pos, 5, "false") == 0) { Pos += 5; return FJsonValue::MakeBool(false); }
        if (c == 'n' && S.compare(Pos, 4, "null") == 0) { Pos += 4; return FJsonValue::MakeNull(); }
        if (c == '-' || (c >= '0' && c <= '9')) return ParseNumber();
        return nullptr;
    }

    bool AtEnd() { SkipWs(); return Pos >= S.size(); }

private:
    static constexpr int kMaxDepth = 128;
    const std::string& S;
    size_t Pos;
    int Depth = 0;

    void SkipWs() {
        while (Pos < S.size() && (S[Pos] == ' ' || S[Pos] == '\t' || S[Pos] == '\r' || S[Pos] == '\n')) ++Pos;
    }

    bool ParseHex4(uint32_t& out) {
        if (Pos + 4 > S.size()) return false;
        uint32_t cp = 0;
        for (int i = 0; i < 4; ++i) {
            char h = S[Pos++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
            else return false;
        }
        out = cp;
        return true;
    }

    bool ParseString(std::string& Out) {
        if (Pos >= S.size() || S[Pos] != '"') return false;
        ++Pos;
        Out.clear();
        while (Pos < S.size()) {
            unsigned char uc = static_cast<unsigned char>(S[Pos++]);
            if (uc == '"') return true;
            if (uc < 0x20u) return false; // Unescaped control characters forbidden per RFC 8259
            if (uc == '\\') {
                if (Pos >= S.size()) return false;
                char e = S[Pos++];
                switch (e) {
                    case '"':  Out.push_back('"'); break;
                    case '\\': Out.push_back('\\'); break;
                    case '/':  Out.push_back('/'); break;
                    case 'b':  Out.push_back('\b'); break;
                    case 'f':  Out.push_back('\f'); break;
                    case 'n':  Out.push_back('\n'); break;
                    case 'r':  Out.push_back('\r'); break;
                    case 't':  Out.push_back('\t'); break;
                    case 'u': {
                        uint32_t u1 = 0;
                        if (!ParseHex4(u1)) return false;
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                            // High surrogate MUST be followed by \uXXXX low surrogate
                            if (Pos + 2 > S.size() || S[Pos] != '\\' || S[Pos + 1] != 'u') return false;
                            Pos += 2;
                            uint32_t u2 = 0;
                            if (!ParseHex4(u2) || u2 < 0xDC00u || u2 > 0xDFFFu) return false;
                            const uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                            AppendUtf8(Out, cp);
                        } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                            return false; // Unpaired low surrogate
                        } else {
                            AppendUtf8(Out, u1);
                        }
                        break;
                    }
                    default: return false;
                }
            } else if ((uc & 0x80u) == 0u) {
                Out.push_back(static_cast<char>(uc));
            } else if ((uc & 0xE0u) == 0xC0u) {
                if (Pos >= S.size()) return false;
                unsigned char b1 = static_cast<unsigned char>(S[Pos++]);
                if ((b1 & 0xC0u) != 0x80u) return false;
                const uint32_t cp = ((static_cast<uint32_t>(uc & 0x1Fu)) << 6) | (b1 & 0x3Fu);
                if (cp < 0x80u) return false; // Overlong encoding
                Out.push_back(static_cast<char>(uc));
                Out.push_back(static_cast<char>(b1));
            } else if ((uc & 0xF0u) == 0xE0u) {
                if (Pos + 1 >= S.size()) return false;
                unsigned char b1 = static_cast<unsigned char>(S[Pos++]);
                unsigned char b2 = static_cast<unsigned char>(S[Pos++]);
                if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
                const uint32_t cp = ((static_cast<uint32_t>(uc & 0x0Fu)) << 12) |
                                    ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6) |
                                    (b2 & 0x3Fu);
                if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false; // Overlong or UTF-8 surrogate
                Out.push_back(static_cast<char>(uc));
                Out.push_back(static_cast<char>(b1));
                Out.push_back(static_cast<char>(b2));
            } else if ((uc & 0xF8u) == 0xF0u) {
                if (Pos + 2 >= S.size()) return false;
                unsigned char b1 = static_cast<unsigned char>(S[Pos++]);
                unsigned char b2 = static_cast<unsigned char>(S[Pos++]);
                unsigned char b3 = static_cast<unsigned char>(S[Pos++]);
                if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
                const uint32_t cp = ((static_cast<uint32_t>(uc & 0x07u)) << 18) |
                                    ((static_cast<uint32_t>(b1 & 0x3Fu)) << 12) |
                                    ((static_cast<uint32_t>(b2 & 0x3Fu)) << 6) |
                                    (b3 & 0x3Fu);
                if (cp < 0x10000u || cp > 0x10FFFFu) return false; // Overlong or out of Unicode range
                Out.push_back(static_cast<char>(uc));
                Out.push_back(static_cast<char>(b1));
                Out.push_back(static_cast<char>(b2));
                Out.push_back(static_cast<char>(b3));
            } else {
                return false; // Invalid UTF-8 leading byte or stray continuation byte
            }
        }
        return false;
    }

    TSharedPtr<FJsonValue> ParseNumber() {
        const size_t num_start = Pos;
        size_t p = Pos;
        if (p < S.size() && S[p] == '-') ++p;
        if (p >= S.size()) return nullptr;
        if (S[p] == '0') {
            ++p;
            if (p < S.size() && S[p] >= '0' && S[p] <= '9') return nullptr; // Leading zeros forbidden
        } else if (S[p] >= '1' && S[p] <= '9') {
            while (p < S.size() && S[p] >= '0' && S[p] <= '9') ++p;
        } else {
            return nullptr;
        }
        if (p < S.size() && S[p] == '.') {
            ++p;
            if (p >= S.size() || S[p] < '0' || S[p] > '9') return nullptr; // Must have >= 1 fractional digit
            while (p < S.size() && S[p] >= '0' && S[p] <= '9') ++p;
        }
        if (p < S.size() && (S[p] == 'e' || S[p] == 'E')) {
            ++p;
            if (p < S.size() && (S[p] == '+' || S[p] == '-')) ++p;
            if (p >= S.size() || S[p] < '0' || S[p] > '9') return nullptr; // Must have >= 1 exponent digit
            while (p < S.size() && S[p] >= '0' && S[p] <= '9') ++p;
        }

        double v = 0.0;
        if (!ParseFiniteDoubleClassic(S.data() + num_start, p - num_start, v)) {
            return nullptr;
        }
        Pos = p;
        return FJsonValue::MakeNumber(v);
    }

    TSharedPtr<FJsonValue> ParseArray() {
        if (Depth >= kMaxDepth) return nullptr;
        ++Depth;
        struct DepthPop { int& d; ~DepthPop() { --d; } } pop{Depth};
        ++Pos; // '['
        TArray<TSharedPtr<FJsonValue>> arr;
        SkipWs();
        if (Pos < S.size() && S[Pos] == ']') { ++Pos; return FJsonValue::MakeArray(std::move(arr)); }
        while (Pos < S.size()) {
            auto elem = ParseValue();
            if (!elem) return nullptr;
            arr.Add(std::move(elem));
            SkipWs();
            if (Pos < S.size() && S[Pos] == ',') { ++Pos; continue; }
            if (Pos < S.size() && S[Pos] == ']') { ++Pos; return FJsonValue::MakeArray(std::move(arr)); }
            return nullptr;
        }
        return nullptr;
    }

    TSharedPtr<FJsonValue> ParseObject() {
        if (Depth >= kMaxDepth) return nullptr;
        ++Depth;
        struct DepthPop { int& d; ~DepthPop() { --d; } } pop{Depth};
        ++Pos; // '{'
        auto obj = MakeShared<FJsonObject>();
        SkipWs();
        if (Pos < S.size() && S[Pos] == '}') { ++Pos; return FJsonValue::MakeObject(std::move(obj)); }
        while (Pos < S.size()) {
            SkipWs();
            std::string key;
            if (!ParseString(key)) return nullptr;
            SkipWs();
            if (Pos >= S.size() || S[Pos] != ':') return nullptr;
            ++Pos;
            auto val = ParseValue();
            if (!val) return nullptr;
            obj->Values.Add(FString(std::move(key)), std::move(val));
            SkipWs();
            if (Pos < S.size() && S[Pos] == ',') { ++Pos; continue; }
            if (Pos < S.size() && S[Pos] == '}') { ++Pos; return FJsonValue::MakeObject(std::move(obj)); }
            return nullptr;
        }
        return nullptr;
    }
};

} // namespace

bool FJsonSerializer::Deserialize(const TSharedPtr<TJsonReader<TCHAR>>& Reader, TSharedPtr<FJsonValue>& OutValue) {
    if (!Reader) return false;
    JsonParser P(Reader->GetSource().Std());
    auto V = P.ParseValue();
    if (!V || !P.AtEnd()) return false;
    OutValue = std::move(V);
    return true;
}

bool FJsonSerializer::Deserialize(const TSharedPtr<TJsonReader<TCHAR>>& Reader, TSharedPtr<FJsonObject>& OutObject) {
    TSharedPtr<FJsonValue> V;
    if (!Deserialize(Reader, V) || !V || V->Type != EJson::Object) return false;
    OutObject = V->ObjectVal;
    return true;
}

bool FJsonSerializer::Deserialize(const TSharedPtr<TJsonReader<TCHAR>>& Reader, TArray<TSharedPtr<FJsonValue>>& OutArray) {
    TSharedPtr<FJsonValue> V;
    if (!Deserialize(Reader, V) || !V || V->Type != EJson::Array) return false;
    OutArray = V->ArrayVal;
    return true;
}

// ============================================================================
// SQLiteDatabase & SQLitePreparedStatement
// ============================================================================
FSQLiteDatabase::~FSQLiteDatabase() { Close(); }

bool FSQLiteDatabase::Open(const TCHAR* Filename, ESQLiteDatabaseOpenMode OpenMode) {
    Close();
    if (!Filename) return false;
    int flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE;
    if (OpenMode == ESQLiteDatabaseOpenMode::ReadOnly) flags = SQLITE_OPEN_READONLY;
    else if (OpenMode == ESQLiteDatabaseOpenMode::ReadWrite) flags = SQLITE_OPEN_READWRITE;
    int rc = sqlite3_open_v2(Filename, &Handle, flags, nullptr);
    if (rc != SQLITE_OK) {
        if (Handle) { sqlite3_close(Handle); Handle = nullptr; }
        return false;
    }
    return true;
}

bool FSQLiteDatabase::Close() {
    if (!Handle) return true;
    int rc = sqlite3_close(Handle);
    Handle = nullptr;
    return rc == SQLITE_OK;
}

bool FSQLiteDatabase::Execute(const TCHAR* Statement) {
    if (!Handle || !Statement) return false;
    char* err = nullptr;
    int rc = sqlite3_exec(Handle, Statement, nullptr, nullptr, &err);
    if (err) sqlite3_free(err);
    return rc == SQLITE_OK;
}

FSQLitePreparedStatement::FSQLitePreparedStatement(FSQLiteDatabase& InDatabase, const TCHAR* InStatement) {
    Create(InDatabase, InStatement);
}

FSQLitePreparedStatement::~FSQLitePreparedStatement() { Destroy(); }

bool FSQLitePreparedStatement::Create(FSQLiteDatabase& InDatabase, const TCHAR* InStatement) {
    Destroy();
    if (!InDatabase.IsValid() || !InStatement) return false;
    int rc = sqlite3_prepare_v2(InDatabase.GetRawHandle(), InStatement, -1, &Stmt, nullptr);
    if (rc != SQLITE_OK) {
        Stmt = nullptr;
        return false;
    }
    return true;
}

void FSQLitePreparedStatement::Destroy() {
    if (Stmt) {
        sqlite3_finalize(Stmt);
        Stmt = nullptr;
    }
}

bool FSQLitePreparedStatement::IsReadOnly() const {
    return Stmt ? (sqlite3_stmt_readonly(Stmt) != 0) : false;
}

bool FSQLitePreparedStatement::SetBindingValueByIndex(int32 BindingIndex, int32 Value) {
    return Stmt && sqlite3_bind_int(Stmt, BindingIndex, Value) == SQLITE_OK;
}
bool FSQLitePreparedStatement::SetBindingValueByIndex(int32 BindingIndex, int64 Value) {
    return Stmt && sqlite3_bind_int64(Stmt, BindingIndex, Value) == SQLITE_OK;
}
bool FSQLitePreparedStatement::SetBindingValueByIndex(int32 BindingIndex, double Value) {
    return Stmt && sqlite3_bind_double(Stmt, BindingIndex, Value) == SQLITE_OK;
}
bool FSQLitePreparedStatement::SetBindingValueByIndex(int32 BindingIndex, const FString& Value) {
    return Stmt && sqlite3_bind_text(Stmt, BindingIndex, *Value, Value.Len(), SQLITE_TRANSIENT) == SQLITE_OK;
}
bool FSQLitePreparedStatement::SetBindingValueByIndex(int32 BindingIndex, const TCHAR* Value) {
    return Stmt && sqlite3_bind_text(Stmt, BindingIndex, Value ? Value : "", -1, SQLITE_TRANSIENT) == SQLITE_OK;
}

bool FSQLitePreparedStatement::GetColumnValueByIndex(int32 ColumnIndex, int32& OutValue) const {
    if (!Stmt || ColumnIndex < 0 || ColumnIndex >= sqlite3_column_count(Stmt)) return false;
    OutValue = sqlite3_column_int(Stmt, ColumnIndex);
    return true;
}
bool FSQLitePreparedStatement::GetColumnValueByIndex(int32 ColumnIndex, int64& OutValue) const {
    if (!Stmt || ColumnIndex < 0 || ColumnIndex >= sqlite3_column_count(Stmt)) return false;
    OutValue = sqlite3_column_int64(Stmt, ColumnIndex);
    return true;
}
bool FSQLitePreparedStatement::GetColumnValueByIndex(int32 ColumnIndex, double& OutValue) const {
    if (!Stmt || ColumnIndex < 0 || ColumnIndex >= sqlite3_column_count(Stmt)) return false;
    OutValue = sqlite3_column_double(Stmt, ColumnIndex);
    return true;
}
bool FSQLitePreparedStatement::GetColumnValueByIndex(int32 ColumnIndex, FString& OutValue) const {
    if (!Stmt || ColumnIndex < 0 || ColumnIndex >= sqlite3_column_count(Stmt)) return false;
    const unsigned char* txt = sqlite3_column_text(Stmt, ColumnIndex);
    int bytes = sqlite3_column_bytes(Stmt, ColumnIndex);
    OutValue = txt ? FString(bytes, reinterpret_cast<const char*>(txt)) : FString();
    return true;
}

ESQLitePreparedStatementStepResult FSQLitePreparedStatement::Step() {
    if (!Stmt) return ESQLitePreparedStatementStepResult::Error;
    int rc = sqlite3_step(Stmt);
    if (rc == SQLITE_ROW) return ESQLitePreparedStatementStepResult::Row;
    if (rc == SQLITE_DONE) return ESQLitePreparedStatementStepResult::Done;
    return ESQLitePreparedStatementStepResult::Error;
}

bool FSQLitePreparedStatement::Execute() {
    auto r = Step();
    return r == ESQLitePreparedStatementStepResult::Done || r == ESQLitePreparedStatementStepResult::Row;
}

void FSQLitePreparedStatement::Reset() { if (Stmt) sqlite3_reset(Stmt); }
void FSQLitePreparedStatement::ClearBindings() { if (Stmt) sqlite3_clear_bindings(Stmt); }

// ============================================================================
// EKeys Definitions moved inline into InputCoreTypes.h for cross-DLL safety.
// ============================================================================
// Reflected UPROPERTY Asset Resolvers & Bulk Property Apply / Read
// ============================================================================
namespace ooovio {
namespace {
std::mutex& ResolverMutex() {
    static std::mutex M;
    return M;
}
UAssetObjectResolverFn g_asset_obj_resolver = nullptr;
UAssetClassResolverFn g_asset_cls_resolver = nullptr;
} // namespace

void SetAssetResolvers(UAssetObjectResolverFn obj_fn, UAssetClassResolverFn cls_fn) {
    std::lock_guard<std::mutex> lk(ResolverMutex());
    g_asset_obj_resolver = obj_fn;
    g_asset_cls_resolver = cls_fn;
}

UObject* ResolveAssetObject(UClass* expected_class, const std::string& path) {
    UAssetObjectResolverFn fn = nullptr;
    {
        std::lock_guard<std::mutex> lk(ResolverMutex());
        fn = g_asset_obj_resolver;
    }
    return fn ? fn(expected_class, path) : nullptr;
}

UClass* ResolveAssetClass(const std::string& path) {
    UAssetClassResolverFn fn = nullptr;
    {
        std::lock_guard<std::mutex> lk(ResolverMutex());
        fn = g_asset_cls_resolver;
    }
    if (fn) {
        if (UClass* c = fn(path)) return c;
    }
    return ClassRegistry::Get().FindClassByPath(path);
}

bool ApplyReflectedProperties(UObject* obj, const std::unordered_map<std::string, FReflectedPropValue>& props) {
    if (!obj || props.empty()) return false;
    UClass* cls = obj->GetClass();
    if (!cls) return false;
    bool any = false;
    for (const auto& [pname, pval] : props) {
        const FProperty* prop = cls->FindPropertyByName(FName(pname.c_str()));
        if (prop && prop->Setter) {
            if (prop->Setter(obj, pval)) any = true;
        }
    }
    return any;
}

bool ReadReplicatedProperties(const UObject* obj, std::unordered_map<std::string, FReflectedPropValue>& out_props) {
    out_props.clear();
    if (!obj) return false;
    const UClass* cls = obj->GetClass();
    if (!cls) return false;
    for (const UClass* C = cls; C != nullptr; C = C->SuperClass) {
        for (int32 i = 0; i < C->Properties.Num(); ++i) {
            const FProperty& prop = C->Properties[i];
            if (!prop.bReplicated || !prop.Getter) continue;
            FReflectedPropValue val;
            if (prop.Getter(obj, val)) {
                out_props[prop.Name.ToString().Std()] = std::move(val);
            }
        }
    }
    return !out_props.empty();
}

void ApplyGamepadStateToPlayerController(APlayerController* pc,
                                         const GamepadInputState& state,
                                         GamepadPrevState& prev,
                                         float deadzone) {
    if (!pc) return;
    const float dz = std::clamp(deadzone, 0.01f, 0.9f);
    auto applyDz = [dz](float v) -> float {
        if (std::fabs(v) < dz) return 0.0f;
        const float sign = (v < 0.0f) ? -1.0f : 1.0f;
        return sign * std::clamp((std::fabs(v) - dz) / (1.0f - dz), 0.0f, 1.0f);
    };

    const float lx = applyDz(state.left_x);
    const float ly = applyDz(state.left_y);
    const float rx = applyDz(state.right_x);
    const float ry = applyDz(state.right_y);

    auto syncKey = [pc](bool now, bool& was, const FKey& primary, const FKey& secondary = EKeys::Invalid) {
        if (now && !was) {
            pc->OnKeyDown(primary);
            if (secondary.IsValid()) pc->OnKeyDown(secondary);
        } else if (!now && was) {
            pc->OnKeyUp(primary);
            if (secondary.IsValid()) pc->OnKeyUp(secondary);
        }
        was = now;
    };

    syncKey(ly > 0.0f, prev.move_fwd, EKeys::W);
    syncKey(ly < 0.0f, prev.move_back, EKeys::S);
    syncKey(lx < 0.0f, prev.move_left, EKeys::A);
    syncKey(lx > 0.0f, prev.move_right, EKeys::D);

    if (rx != 0.0f) pc->MouseDeltaX += rx * 12.0f;
    if (ry != 0.0f) pc->MouseDeltaY -= ry * 10.0f;

    syncKey(state.face_bottom, prev.face_bottom, EKeys::Gamepad_FaceButton_Bottom, EKeys::SpaceBar);
    syncKey(state.face_right, prev.face_right, EKeys::Gamepad_FaceButton_Right);
    syncKey(state.face_left, prev.face_left, EKeys::Gamepad_FaceButton_Left);
    syncKey(state.face_top, prev.face_top, EKeys::Gamepad_FaceButton_Top);
    syncKey(state.right_trigger > 0.35f, prev.right_trigger, EKeys::Gamepad_RightTrigger, EKeys::LeftMouseButton);
    syncKey(state.left_trigger > 0.35f, prev.left_trigger, EKeys::Gamepad_LeftTrigger, EKeys::RightMouseButton);
}

} // namespace ooovio
