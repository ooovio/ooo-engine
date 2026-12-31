#include "test_framework.h"
#include "ooovio/engine_paths.h"
#include "ooovio/engine_host.h"
#include "ooovio/telemetry.h"
#include "ooovio/uuid7.h"
#include "ue/Engine/World.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#elif !defined(_WIN32)
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

static std::string ResolveProbeEngineLibDir(const fs::path& engine_dir) {
#if defined(__APPLE__)
    const char* lib_name = "libooo.dylib";
#elif defined(_WIN32)
    const char* lib_name = "ooo.lib";
#else
    const char* lib_name = "libooo.so";
#endif
    std::error_code ec;
    auto hasLib = [&](const fs::path& d) { return !d.empty() && fs::is_regular_file(d / lib_name, ec); };
    if (const char* env = std::getenv("OOOVIO_LIB_DIR"); env && env[0] != '\0' && hasLib(env)) {
        return std::string(env);
    }
    fs::path exe_dir;
#if defined(__APPLE__)
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    if (sz > 0) {
        std::string buf(sz, '\0');
        if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
            exe_dir = fs::canonical(fs::path(buf.c_str()), ec).parent_path();
        }
    }
#elif !defined(_WIN32)
    char buf[4096]{};
    ssize_t len = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (len > 0) {
        buf[len] = '\0';
        exe_dir = fs::path(buf).parent_path();
    }
#endif
    if (hasLib(exe_dir)) return exe_dir.string();
    if (!exe_dir.empty() && hasLib(exe_dir.parent_path() / "lib")) return (exe_dir.parent_path() / "lib").string();
    for (const char* bd : {"build_cmake", "build", "lib"}) {
        fs::path cand = engine_dir / bd;
        if (hasLib(cand)) return cand.string();
    }
    return (engine_dir / "build").string();
}

static bool CompileHotReloadProbeLib(const fs::path& src_cpp, const fs::path& out_lib) {
    const std::string engine_dir = ooovio::ResolveEngineRootPath().string();
    const std::string lib_dir = ResolveProbeEngineLibDir(engine_dir);
    std::ostringstream cmd;
#if defined(__APPLE__)
    auto runLine = [](const char* c) -> std::string {
        FILE* p = ::popen(c, "r");
        if (!p) return {};
        char buf[2048]{};
        std::string s;
        if (std::fgets(buf, sizeof(buf), p)) {
            s = buf;
            while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ')) s.pop_back();
        }
        return (::pclose(p) == 0) ? s : std::string{};
    };
    std::string cxx = runLine("xcrun --find clang++ 2>/dev/null");
    if (cxx.empty()) cxx = "clang++";
    std::string sdk = runLine("xcrun --show-sdk-path 2>/dev/null");
    cmd << "\"" << cxx << "\" -O2 -std=c++20 -fPIC -dynamiclib";
    if (!sdk.empty()) cmd << " -isysroot \"" << sdk << "\"";
    cmd << " -I\"" << engine_dir << "/include\" -I\"" << engine_dir << "/include/ue\""
        << " \"" << src_cpp.string() << "\""
        << " -L\"" << lib_dir << "\" -looo"
        << " -Wl,-rpath,\"" << lib_dir << "\""
        << " -o \"" << out_lib.string() << "\" 2>&1";
#elif defined(_WIN32)
    (void)lib_dir;
    return false;
#else
    cmd << "clang++ -O2 -std=c++20 -fPIC -shared"
        << " -I\"" << engine_dir << "/include\" -I\"" << engine_dir << "/include/ue\""
        << " \"" << src_cpp.string() << "\""
        << " -L\"" << lib_dir << "\" -looo"
        << " -Wl,-rpath,\"" << lib_dir << "\""
        << " -o \"" << out_lib.string() << "\" 2>&1";
#endif
    return std::system(cmd.str().c_str()) == 0;
}

static bool WriteProbeSource(const fs::path& cpp_path, int tick_increment) {
    std::ofstream f(cpp_path, std::ios::trunc);
    if (!f.is_open()) return false;
    f << "#include \"ue/Engine/World.h\"\n"
      << "class AHotReloadProbeActor : public AActor {\n"
      << "    OOOVIO_DECLARE_CLASS(AHotReloadProbeActor, AActor, HotReloadProbe)\n"
      << "public:\n"
      << "    int32 Counter = 0;\n"
      << "    AHotReloadProbeActor() {\n"
      << "        PrimaryActorTick.bCanEverTick = true;\n"
      << "        PrimaryActorTick.bStartWithTickEnabled = true;\n"
      << "        SetRootComponent(NewObject<USceneComponent>(this, FName(TEXT(\"Root\"))));\n"
      << "    }\n"
      << "    void Tick(float DeltaSeconds) override {\n"
      << "        (void)DeltaSeconds;\n"
      << "        Counter += " << tick_increment << ";\n"
      << "    }\n"
      << "};\n"
      << "namespace {\n"
      << "struct FProbeReg {\n"
      << "    FProbeReg() {\n"
      << "        UClass* C = AHotReloadProbeActor::StaticClass();\n"
      << "        ::ooovio::RegisterReflectedProperty(C, \"Counter\", &AHotReloadProbeActor::Counter);\n"
      << "    }\n"
      << "};\n"
      << "static FProbeReg GProbeReg;\n"
      << "} // namespace\n";
    return static_cast<bool>(f);
}

} // namespace

OOOVIO_TEST(LiveIter_CppModuleHotReloadRebindsFactoryAndPreservesUuid7) {
    using namespace ooovio;

#if defined(_WIN32)
    // Windows test compiles via MSVC in CI; skip runtime clang++ invocation on Win32
    return;
#else
    const std::string ext =
#if defined(__APPLE__)
        ".dylib";
#else
        ".so";
#endif

    fs::path tmp_dir = fs::temp_directory_path() / ("ooovio_hr_test_" + Uuid7::New().ToString());
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);

    fs::path v1_cpp = tmp_dir / "probe_v1.cpp";
    fs::path v2_cpp = tmp_dir / "probe_v2.cpp";
    fs::path v1_lib = tmp_dir / ("libHotReloadProbe_v1" + ext);
    fs::path v2_lib = tmp_dir / ("libHotReloadProbe_v2" + ext);

    CHECK(WriteProbeSource(v1_cpp, 1));
    CHECK(WriteProbeSource(v2_cpp, 100));
    CHECK(CompileHotReloadProbeLib(v1_cpp, v1_lib));
    CHECK(CompileHotReloadProbeLib(v2_cpp, v2_lib));

    auto world = std::make_unique<UWorld>();

    // 1. Load v1 library (Counter += 1 per tick)
    HotReloadResult r1 = ReloadGameModule(world.get(), v1_lib.string(), false);
    CHECK(r1.ok);
    CHECK(r1.classes_refreshed >= 1);

    UClass* probe_cls = ClassRegistry::Get().FindClassByName("AHotReloadProbeActor");
    CHECK(probe_cls != nullptr);
    if (!probe_cls) return;
    const Uuid7 class_id_before = probe_cls->ClassId;

    AActor* actor_v1 = world->SpawnActorByClass(probe_cls);
    CHECK(actor_v1 != nullptr);
    if (!actor_v1) return;
    actor_v1->SetActorLocation(FVector(123.0, 456.0, 789.0));
    const Uuid7 actor_id = actor_v1->ObjectId;
    CHECK(actor_id.IsValid());

    world->Tick(1.0f / 60.0f);
    const FProperty* counter_prop = probe_cls->FindPropertyByName(FName("Counter"));
    CHECK(counter_prop != nullptr && counter_prop->Getter != nullptr);
    FReflectedPropValue val1;
    CHECK(counter_prop->Getter(actor_v1, val1));
    CHECK_EQ(val1.int_val, static_cast<int64_t>(1));

    // 2. Hot-reload v2 library (Counter += 100 per tick) with live actor migration
    HotReloadResult r2 = ReloadGameModule(world.get(), v2_lib.string(), true);
    CHECK(r2.ok);
    CHECK(r2.classes_refreshed >= 1);
    CHECK_EQ(r2.actors_migrated, 1);

    // UClass* pointer and ClassId UUIDv7 must stay identical!
    CHECK(ClassRegistry::Get().FindClassByName("AHotReloadProbeActor") == probe_cls);
    CHECK(probe_cls->ClassId == class_id_before);

    // Lookup migrated actor by the EXACT same UUIDv7 ObjectId!
    AActor* actor_v2 = Cast<AActor>(ObjectRegistry::Get().FindObjectById(actor_id));
    CHECK(actor_v2 != nullptr);
    CHECK(actor_v2 != actor_v1);
    CHECK(actor_v2->ObjectId == actor_id);
    CHECK_NEAR(actor_v2->GetActorLocation().X, 123.0, 1e-4);
    CHECK_NEAR(actor_v2->GetActorLocation().Y, 456.0, 1e-4);
    CHECK_NEAR(actor_v2->GetActorLocation().Z, 789.0, 1e-4);

    // Preserved Counter == 1 before next tick, then v2 Tick increments by +100 -> 101!
    FReflectedPropValue val_before;
    CHECK(counter_prop->Getter(actor_v2, val_before));
    CHECK_EQ(val_before.int_val, static_cast<int64_t>(1));

    world->Tick(1.0f / 60.0f);
    FReflectedPropValue val_after;
    CHECK(counter_prop->Getter(actor_v2, val_after));
    CHECK_EQ(val_after.int_val, static_cast<int64_t>(101));

    fs::remove_all(tmp_dir, ec);
#endif
}

OOOVIO_TEST(LiveIter_ChromeTracePerfettoExport) {
    using namespace ooovio;

    auto& tel = Telemetry::Get();
    tel.ClearTraceEvents();

    {
        OOOVIO_TRACE_SCOPE("TestOuterSpan", "test");
        auto world = std::make_unique<UWorld>();
        world->Tick(1.0f / 60.0f);
        tel.RecordTraceCounter("RSS_MB", GetProcessRSSMB());
        tel.RecordTraceCounter("GPU_MB", 42.5);
    }

    CHECK(tel.TraceEventCount() >= 4u);

    fs::path trace_path = fs::temp_directory_path() / ("ooovio_trace_" + Uuid7::New().ToString() + ".json");
    size_t exported = 0;
    CHECK(tel.ExportChromeTraceJson(trace_path.string(), &exported));
    CHECK(exported >= 4u);

    std::ifstream ifs(trace_path);
    CHECK(ifs.is_open());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string json = oss.str();

    CHECK(json.find("\"traceEvents\"") != std::string::npos);
    CHECK(json.find("\"TestOuterSpan\"") != std::string::npos);
    CHECK(json.find("\"UWorld::Tick\"") != std::string::npos);
    CHECK(json.find("\"ph\":\"X\"") != std::string::npos);
    CHECK(json.find("\"ph\":\"C\"") != std::string::npos);
    CHECK(json.find("\"RSS_MB\"") != std::string::npos);
    CHECK(json.find("\"GPU_MB\"") != std::string::npos);

    std::error_code ec;
    fs::remove(trace_path, ec);
}
