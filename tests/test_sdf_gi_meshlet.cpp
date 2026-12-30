#include "test_framework.h"
#include "ooovio/vio_sdf_gi.h"
#include "ue/Components/LightPostExt.h"

OOOVIO_TEST(GlobalSDF_SoftShadowsAndDFAO) {
    ooovio::CollisionWorld cw;
    // Build a thick solid blocker box centered at (0, 0, 100) with half extents (80, 80, 40)
    auto addTri = [](std::vector<ooovio::BVHTriangle>& tris, FVector a, FVector b, FVector c) {
        ooovio::BVHTriangle t{};
        t.v0[0] = static_cast<float>(a.X); t.v0[1] = static_cast<float>(a.Y); t.v0[2] = static_cast<float>(a.Z);
        t.v1[0] = static_cast<float>(b.X); t.v1[1] = static_cast<float>(b.Y); t.v1[2] = static_cast<float>(b.Z);
        t.v2[0] = static_cast<float>(c.X); t.v2[1] = static_cast<float>(c.Y); t.v2[2] = static_cast<float>(c.Z);
        tris.push_back(t);
    };
    std::vector<ooovio::BVHTriangle> tris;
    FVector lo(-80, -80, 60), hi(80, 80, 140);
    // 6 faces of the box
    FVector v000(lo.X, lo.Y, lo.Z), v100(hi.X, lo.Y, lo.Z), v110(hi.X, hi.Y, lo.Z), v010(lo.X, hi.Y, lo.Z);
    FVector v001(lo.X, lo.Y, hi.Z), v101(hi.X, lo.Y, hi.Z), v111(hi.X, hi.Y, hi.Z), v011(lo.X, hi.Y, hi.Z);
    addTri(tris, v001, v101, v111); addTri(tris, v001, v111, v011);
    addTri(tris, v000, v110, v100); addTri(tris, v000, v010, v110);
    addTri(tris, v100, v110, v111); addTri(tris, v100, v111, v101);
    addTri(tris, v000, v011, v010); addTri(tris, v000, v001, v011);
    addTri(tris, v010, v011, v111); addTri(tris, v010, v111, v110);
    addTri(tris, v000, v100, v101); addTri(tris, v000, v101, v001);

    auto bvh = std::make_shared<ooovio::BVHMesh>();
    bvh->Build(std::move(tris));
    cw.AddOrUpdateBody(ooovio::Uuid7::Nil(), bvh, FTransform::Identity, true, 0xFFFFFFFFu, nullptr, nullptr);

    ooovio::FVioGlobalSDF sdf;
    sdf.BuildFromCollisionWorld(cw, FVector(-300, -300, -50), FVector(300, 300, 300), 16, 16, 12);
    CHECK(sdf.IsBuilt());
    CHECK(sdf.VolumeId().IsValid());

    // Distance far from box > distance near box
    float d_far = sdf.SampleDistance(FVector(240, 240, 240));
    float d_near = sdf.SampleDistance(FVector(0, 0, 45));
    CHECK(d_far > d_near);

    // Shadow directly under blocker looking straight up (+Z) should be occluded vs open sky away from blocker
    float shadow_under = sdf.TraceSoftShadow(FVector(0, 0, 10), FVector(0, 0, 1), 250.0f);
    float shadow_open = sdf.TraceSoftShadow(FVector(220, 220, 10), FVector(0, 0, 1), 250.0f);
    CHECK(shadow_under < shadow_open);

    // DFAO under roof should be lower than in open space
    float ao_under = sdf.ComputeDFAO(FVector(0, 0, 20), FVector(0, 0, 1), 150.0f);
    float ao_open = sdf.ComputeDFAO(FVector(220, 220, 20), FVector(0, 0, 1), 150.0f);
    CHECK(ao_under < ao_open);
}

OOOVIO_TEST(IrradianceProbeGrid_AndLightPostComponents) {
    ooovio::CollisionWorld cw;
    ooovio::FVioIrradianceProbeGrid grid;
    grid.BakeFromWorld(cw, FVector(-200, -200, 0), FVector(200, 200, 200), 3, 3, 2,
                       FVector(0.3, 0.3, 0.9), FLinearColor(1.0f, 0.95f, 0.85f, 1.0f),
                       FLinearColor(0.35f, 0.55f, 0.90f, 1.0f));
    CHECK(grid.IsBuilt());
    CHECK_EQ(grid.ProbeCount(), 18u);

    FLinearColor up_irrad = grid.SampleIrradiance(FVector(0, 0, 100), FVector(0, 0, 1));
    FLinearColor down_irrad = grid.SampleIrradiance(FVector(0, 0, 100), FVector(0, 0, -1));
    CHECK(up_irrad.B > down_irrad.B);

    // PostProcessVolume bounded/unbound blend weight
    APostProcessVolume* ppv = NewObject<APostProcessVolume>();
    ppv->SetActorLocation(FVector(0, 0, 0));
    ppv->bUnbound = false;
    ppv->BoundsExtent = FVector(100, 100, 100);
    ppv->BlendRadius = 100.0f;
    CHECK_NEAR(ppv->ComputeBlendWeight(FVector(0, 0, 0)), 1.0f, 1e-4);
    CHECK_NEAR(ppv->ComputeBlendWeight(FVector(150, 0, 0)), 0.5f, 1e-4);
    CHECK_NEAR(ppv->ComputeBlendWeight(FVector(300, 0, 0)), 0.0f, 1e-4);
}
