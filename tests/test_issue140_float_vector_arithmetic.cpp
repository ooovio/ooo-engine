#include "test_framework.h"
#include "ooo/builder.h"
#include "ooo/uuid7.h"
#include "ue/CoreMinimal.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <type_traits>

namespace fs = std::filesystem;

namespace {

FVector3f Issue140Displacement(const FVector3f& posed, const FVector3f& rest) {
    return posed - rest;
}

} // namespace

OOO_TEST(Issue140_FloatVectorArithmeticAndPackedLayout) {
    // Tightly packed layouts preserved for GPU vertex & morph buffer transport
    static_assert(sizeof(FVector2f) == 8, "FVector2f must be 8 bytes");
    static_assert(sizeof(FVector3f) == 12, "FVector3f must be 12 bytes");
    static_assert(sizeof(FVector4f) == 16, "FVector4f must be 16 bytes");

    const FVector3f posed(1.f, -2.f, 7.f);
    const FVector3f rest(-1.f, 2.f, 5.f);
    static_assert(std::is_same_v<decltype(posed - rest), FVector3f>, "FVector3f subtraction must stay FVector3f");
    static_assert(std::is_same_v<decltype(posed + rest), FVector3f>, "FVector3f addition must stay FVector3f");
    static_assert(std::is_same_v<decltype(posed * 2.f), FVector3f>, "FVector3f scalar product must stay FVector3f");
    static_assert(std::is_same_v<decltype(2.f * posed), FVector3f>, "Scalar-left product must stay FVector3f");

    const FVector3f delta = Issue140Displacement(posed, rest);
    CHECK_NEAR(delta.X, 2.f, 1e-6f);
    CHECK_NEAR(delta.Y, -4.f, 1e-6f);
    CHECK_NEAR(delta.Z, 2.f, 1e-6f);

    // Temporaries and zero delta
    const FVector3f zero = FVector3f(3.5f, -1.25f, 9.f) - FVector3f(3.5f, -1.25f, 9.f);
    CHECK_EQ(zero, FVector3f(0.f, 0.f, 0.f));

    // Full FVector3f arithmetic surface
    FVector3f acc = posed + rest;
    CHECK_EQ(acc, FVector3f(0.f, 0.f, 12.f));
    acc -= FVector3f(1.f, 2.f, 3.f);
    CHECK_EQ(acc, FVector3f(-1.f, -2.f, 9.f));
    acc += FVector3f(1.f, 2.f, -9.f);
    CHECK_EQ(acc, FVector3f(0.f, 0.f, 0.f));
    CHECK_EQ(-FVector3f(1.f, -2.f, 3.f), FVector3f(-1.f, 2.f, -3.f));
    CHECK_EQ(2.f * FVector3f(1.f, -2.f, 3.f), FVector3f(2.f, -4.f, 6.f));
    CHECK_EQ(FVector3f(2.f, -4.f, 6.f) / 2.f, FVector3f(1.f, -2.f, 3.f));
    CHECK_NEAR(FVector3f::DotProduct(FVector3f(1.f, 2.f, 3.f), FVector3f(4.f, -5.f, 6.f)), 12.f, 1e-5f);
    CHECK_EQ(FVector3f::CrossProduct(FVector3f(1.f, 0.f, 0.f), FVector3f(0.f, 1.f, 0.f)), FVector3f(0.f, 0.f, 1.f));
    CHECK_NEAR(FVector3f(3.f, 4.f, 0.f).Size(), 5.f, 1e-5f);
    CHECK_NEAR(FVector3f(3.f, 4.f, 0.f).GetSafeNormal().X, 0.6f, 1e-5f);

    // FVector2f & FVector4f arithmetic parity
    const FVector2f uv_d = FVector2f(0.75f, 0.25f) - FVector2f(0.25f, 0.5f);
    static_assert(std::is_same_v<decltype(uv_d), const FVector2f>, "FVector2f subtraction must stay FVector2f");
    CHECK_NEAR(uv_d.X, 0.5f, 1e-6f);
    CHECK_NEAR(uv_d.Y, -0.25f, 1e-6f);
    CHECK_EQ(2.f * FVector2f(1.f, 3.f) + FVector2f(2.f, -1.f), FVector2f(4.f, 5.f));

    const FVector4f v4_d = FVector4f(1.f, 2.f, 3.f, 4.f) - FVector4f(0.5f, 1.f, 1.5f, 2.f);
    static_assert(std::is_same_v<decltype(v4_d), const FVector4f>, "FVector4f subtraction must stay FVector4f");
    CHECK_EQ(v4_d, FVector4f(0.5f, 1.f, 1.5f, 2.f));
    CHECK_EQ(2.f * v4_d, FVector4f(1.f, 2.f, 3.f, 4.f));
}

OOO_TEST(Issue140_StandaloneModuleCompilesFloatVectorDelta) {
    const std::string tag = ooo::Uuid7::New().ToString();
    const fs::path proj_dir = fs::temp_directory_path() / ("ooo_issue140_" + tag);
    const fs::path mod_dir = proj_dir / "Source" / "FloatDeltaMod";
    std::error_code ec;
    fs::create_directories(mod_dir, ec);

    const fs::path uproj = proj_dir / "FloatDeltaProj.uproject";
    {
        std::ofstream f(uproj);
        f << R"({"FileVersion":3,"EngineAssociation":"5.9","Modules":[{"Name":"FloatDeltaMod","Type":"Runtime","LoadingPhase":"Default"}]})";
    }
    {
        std::ofstream f(mod_dir / "FloatDeltaMod.cpp");
        f << "#include \"CoreMinimal.h\"\n"
          << "#include \"Modules/ModuleManager.h\"\n"
          << "#include <type_traits>\n\n"
          << "FVector3f Displacement(const FVector3f& posed, const FVector3f& rest) {\n"
          << "    static_assert(sizeof(FVector3f) == 12, \"packed\");\n"
          << "    static_assert(std::is_same_v<decltype(posed - rest), FVector3f>, \"stays float3\");\n"
          << "    return posed - rest;\n"
          << "}\n\n"
          << "FVector2f DeltaUV(const FVector2f& a, const FVector2f& b) { return (a - b) * 0.5f; }\n"
          << "FVector4f Blend4(const FVector4f& a, const FVector4f& b, float t) { return a + (b - a) * t; }\n\n"
          << "IMPLEMENT_PRIMARY_GAME_MODULE(FDefaultGameModuleImpl, FloatDeltaMod, \"FloatDeltaMod\");\n";
    }

    ooo::BuildOptions opts;
    opts.uproject_path = uproj.string();
    opts.output_dir = (proj_dir / "Out").string();
    const ooo::BuildResult br = ooo::BuildProject(opts);
    if (!br.ok) {
        std::fprintf(stderr, "  [Issue140 Build] error: %s\n", br.error.c_str());
    }
    CHECK(br.ok);
    fs::remove_all(proj_dir, ec);
}
