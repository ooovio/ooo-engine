#include "test_framework.h"

#include "ooo/asset_importer.h"
#include "ooo/engine_host.h"
#include "ooo/engine_paths.h"
#include "ooo/uuid7.h"
#include "ooo/vio_usd.h"
#include "ue/Engine/World.h"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

namespace {

namespace fs = std::filesystem;

fs::path ResolveRepoRootForFixtures() {
    std::error_code ec;
    fs::path cur = fs::current_path(ec);
    for (int depth = 0; depth < 5 && !cur.empty(); ++depth) {
        if (fs::is_directory(cur / "fixtures", ec) &&
            fs::is_regular_file(cur / "docs" / "PLATFORM_MATRIX.md", ec)) {
            return cur;
        }
        if (!cur.has_parent_path() || cur.parent_path() == cur) break;
        cur = cur.parent_path();
    }
    fs::path fallback = ooo::ResolveEngineRootPath();
    if (fs::is_directory(fallback / "fixtures", ec)) {
        return fallback;
    }
    return fs::current_path(ec);
}

std::string ReadTextFileAll(const fs::path& p) {
    std::ifstream ifs(p);
    if (!ifs) return {};
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

} // namespace

// ============================================================================
// Issue #11: Redistributable Clean-Room Fixtures & Evidence-Backed Matrix Tests
// ============================================================================

OOO_TEST(PlatformMatrix_RedistributableFixturesLoadAndCook) {
    const fs::path root = ResolveRepoRootForFixtures();
    const fs::path obj_path = root / "fixtures" / "sample_box.obj";
    const fs::path usda_path = root / "fixtures" / "sample_scene.usda";
    const fs::path uproj_dir = root / "fixtures" / "sample_project";
    const fs::path uproj_path = uproj_dir / "SampleProject.uproject";

    std::error_code ec;
    CHECK(fs::is_regular_file(obj_path, ec));
    CHECK(fs::is_regular_file(usda_path, ec));
    CHECK(fs::is_regular_file(uproj_path, ec));

    // 1. Clean-room Wavefront .obj import
    ooo::FImportedSceneResult obj_res{};
    CHECK(ooo::ImportObjFile(obj_path.string(), obj_res));
    CHECK(obj_res.ok);
    CHECK(obj_res.import_id.IsValid());
    CHECK(!obj_res.static_meshes.empty());
    if (!obj_res.static_meshes.empty() && obj_res.static_meshes[0] &&
        obj_res.static_meshes[0]->RenderData &&
        !obj_res.static_meshes[0]->RenderData->LODResources.IsEmpty()) {
        const auto& lod0 = obj_res.static_meshes[0]->RenderData->LODResources[0];
        CHECK(lod0.GetNumVertices() >= 8);
        CHECK(lod0.GetNumTriangles() >= 12);
    }

    // 2. Clean-room OpenUSD .usda parse & live UWorld import
    ooo::FImportedSceneResult usd_res{};
    ooo::FUsdSceneMetadata usd_meta{};
    CHECK(ooo::ImportUsdAsciiFile(usda_path.string(), usd_res, &usd_meta));
    CHECK(usd_res.ok);
    CHECK_EQ(usd_meta.up_axis, std::string("Z"));
    CHECK(!usd_res.static_meshes.empty());
    CHECK(usd_meta.lights.size() >= 1u);
    CHECK(usd_meta.cameras.size() >= 1u);

    UWorld* world = NewObject<UWorld>(nullptr, TEXT("PlatformFixtureWorld"));
    ooo::FUsdImportResult world_imp{};
    CHECK(ooo::ImportUsdaIntoWorld(world, usda_path.string(), &world_imp));
    CHECK(world_imp.ok);
    CHECK(world_imp.static_meshes_imported >= 1u);
    CHECK(world_imp.lights_imported >= 1u);
    CHECK(world_imp.cameras_imported >= 1u);

    // 3. Clean-room .uproject inspection & bootstrap
    const std::string proj_json = ooo::InspectUProjectJson(uproj_path.string());
    CHECK(!proj_json.empty());
    CHECK(proj_json.find("SampleProject") != std::string::npos);

    ooo::ProjectBootstrapResult boot{};
    CHECK(ooo::BootstrapProjectWorld(uproj_path.string(), "", {}, 320, 180, boot));
    CHECK(boot.ok);
    CHECK(boot.world != nullptr);

    // 4. Clean-room .pak v11 cook round-trip on fixture project directory
    const std::string pak_out =
        ooo_test::TempFilePath("ooo_fixture_" + ooo::Uuid7::New().ToString() + ".pak");
    ooo::FCookPakStats cook_stats{};
    std::string cook_err;
    CHECK(ooo::CookDirectoryToPak(uproj_dir.string(), pak_out, &cook_stats, &cook_err));
    CHECK(cook_stats.files_cooked >= 2u);
    CHECK(cook_stats.output_pak_bytes > 0u);
    fs::remove(pak_out, ec);
}

OOO_TEST(PlatformMatrix_DocEvidenceContract) {
    const fs::path root = ResolveRepoRootForFixtures();
    const std::string matrix = ReadTextFileAll(root / "docs" / "PLATFORM_MATRIX.md");
    CHECK(!matrix.empty());

    // Required evidence tiers and honest compatibility dimensions from Issue #11
    CHECK(matrix.find("Compile-Only") != std::string::npos);
    CHECK(matrix.find("CPU Fallback") != std::string::npos);
    CHECK(matrix.find("Real-Device GPU Runtime") != std::string::npos);
    CHECK(matrix.find("Visual Correctness") != std::string::npos);
    CHECK(matrix.find("Source Compatibility") != std::string::npos);
    CHECK(matrix.find("Asset Compatibility") != std::string::npos);
    CHECK(matrix.find("Binary / ABI Compatibility") != std::string::npos);
    CHECK(matrix.find("Sample & Fixture Provenance") != std::string::npos);
    CHECK(matrix.find("Reproducible Benchmark Conditions") != std::string::npos);
    CHECK(matrix.find("Unsupported") != std::string::npos);

    // Verify README links the evidence matrix and removed unqualified binary-compat claim
    const std::string readme = ReadTextFileAll(root / "README.md");
    CHECK(!readme.empty());
    CHECK(readme.find("docs/PLATFORM_MATRIX.md") != std::string::npos);
    CHECK(readme.find("source and binary compatibility") == std::string::npos);
}
