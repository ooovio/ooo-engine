#include "test_framework.h"
#include "ooovio/uuid7.h"
#include "ooovio/telemetry.h"
#include "ooovio/uht.h"
#include "ue/CoreMinimal.h"
#include "ue/Hash/Blake3.h"
#include "ue/Misc/Crc.h"
#include "ue/Misc/CommandLine.h"
#include "ue/Misc/Paths.h"
#include "ue/Misc/FileHelper.h"
#include "ue/Misc/ScopeExit.h"
#include "ue/Serialization/JsonSerializer.h"
#include "ue/Serialization/MemoryReader.h"
#include "ue/SQLiteDatabase.h"
#include "ue/SQLitePreparedStatement.h"
#include "ue/InputCoreTypes.h"

#include <cstdio>
#include <unordered_set>
#include <vector>

#if defined(_WIN32) && defined(OOOVIO_D3D12_AGILITY_SDK_VERSION)
extern "C" {
__declspec(dllexport) extern const unsigned int D3D12SDKVersion = OOOVIO_D3D12_AGILITY_SDK_VERSION;
__declspec(dllexport) extern const char* D3D12SDKPath = ".\\D3D12\\";
}
#endif

OOOVIO_TEST(uuid7_rfc9562_and_monotonic) {
    auto nil_id = ooovio::Uuid7::Nil();
    CHECK(nil_id.IsNil());
    CHECK(!nil_id.IsValid());

    std::unordered_set<ooovio::Uuid7> seen;
    ooovio::Uuid7 prev = ooovio::Uuid7::New();
    CHECK(prev.IsValid());
    // RFC 9562 version = 7 (high nibble of byte 6), variant = 0b10 (top 2 bits of byte 8)
    CHECK_EQ((prev.raw.bytes[6] >> 4), 7);
    CHECK_EQ((prev.raw.bytes[8] >> 6), 2);
    CHECK(prev.TimestampMs() > 1700000000000ULL);
    seen.insert(prev);

    for (int i = 0; i < 5000; ++i) {
        ooovio::Uuid7 cur = ooovio::Uuid7::New();
        CHECK(cur.IsValid());
        CHECK_EQ((cur.raw.bytes[6] >> 4), 7);
        CHECK_EQ((cur.raw.bytes[8] >> 6), 2);
        CHECK(prev < cur);
        CHECK(seen.insert(cur).second);
        prev = cur;
    }

    // String round-trip
    std::string s = prev.ToString();
    CHECK_EQ(s.size(), 36u);
    CHECK_EQ(s[8], '-');
    CHECK_EQ(s[13], '-');
    CHECK_EQ(s[14], '7');
    ooovio::Uuid7 parsed;
    CHECK(ooovio::Uuid7::FromString(s, parsed));
    CHECK(parsed == prev);
}

OOOVIO_TEST(blake3_official_vectors) {
    // Official BLAKE3 test vector for empty input ""
    FBlake3Hash empty_h = FBlake3::HashBuffer("", 0);
    CHECK_EQ(empty_h.ToHexStd(), std::string("af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"));

    // Official BLAKE3 test vector for 3 bytes: 0x00, 0x01, 0x02
    uint8_t seq3[3] = {0, 1, 2};
    FBlake3Hash h3 = FBlake3::HashBuffer(seq3, 3);
    CHECK_EQ(h3.ToHexStd(), std::string("e1be4d7a8ab5560aa4199eea339849ba8e293d55ca0a81006726d184519e647f"));

    // Multi-chunk vector: 2048 bytes of i % 251 (official BLAKE3 vector input_len=2048)
    std::vector<uint8_t> buf(2048);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>(i % 251);
    FBlake3Hash h2048 = FBlake3::HashBuffer(buf.data(), buf.size());
    CHECK_EQ(h2048.ToHexStd(), std::string("e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"));

    // Streaming equivalence
    FBlake3 stream;
    stream.Update(buf.data(), 777);
    stream.Update(buf.data() + 777, buf.size() - 777);
    CHECK(stream.Finalize() == h2048);
}

OOOVIO_TEST(crc32_standard) {
    const char* s = "123456789";
    CHECK_EQ(FCrc::MemCrc32(s, 9), 0xCBF43926u);
    CHECK(FCrc::StrCrc32("OooEngine") != 0u);
}

OOOVIO_TEST(ue_math_rotator_quat_transform) {
    // UE LH Z-up: Yaw=+90 rotates Forward(1,0,0) -> Right(0,1,0)
    FRotator yaw90(0.0, 90.0, 0.0);
    FVector v = yaw90.RotateVector(FVector::ForwardVector);
    CHECK_NEAR(v.X, 0.0, 1e-9);
    CHECK_NEAR(v.Y, 1.0, 1e-9);
    CHECK_NEAR(v.Z, 0.0, 1e-9);

    // Pitch=+90 rotates Forward(1,0,0) -> Up(0,0,1)
    FRotator pitch90(90.0, 0.0, 0.0);
    FVector vu = pitch90.RotateVector(FVector::ForwardVector);
    CHECK_NEAR(vu.X, 0.0, 1e-9);
    CHECK_NEAR(vu.Y, 0.0, 1e-9);
    CHECK_NEAR(vu.Z, 1.0, 1e-9);

    // Roundtrip FRotator -> FQuat -> FRotator
    FRotator orig(-23.5, 117.25, 14.0);
    FRotator rt = orig.Quaternion().Rotator();
    CHECK_NEAR(rt.Pitch, orig.Pitch, 1e-6);
    CHECK_NEAR(rt.Yaw, orig.Yaw, 1e-6);
    CHECK_NEAR(rt.Roll, orig.Roll, 1e-6);

    // FVector::Rotation() matches FRotator::Vector()
    FVector dir(2.0, -3.0, 1.5);
    FVector back = dir.Rotation().Vector();
    FVector norm = dir.GetSafeNormal();
    CHECK_NEAR(back.X, norm.X, 1e-9);
    CHECK_NEAR(back.Y, norm.Y, 1e-9);
    CHECK_NEAR(back.Z, norm.Z, 1e-9);

    // FTransform composition & inverse
    FTransform parent(FRotator(0.0, 90.0, 0.0), FVector(100.0, 200.0, 50.0), FVector(2.0, 2.0, 2.0));
    FTransform child(FVector(10.0, 0.0, 5.0));
    FTransform world = child * parent;
    FVector pt = world.TransformPosition(FVector::ZeroVector);
    CHECK_NEAR(pt.X, 100.0, 1e-6);
    CHECK_NEAR(pt.Y, 220.0, 1e-6);
    CHECK_NEAR(pt.Z, 60.0, 1e-6);
    FVector backPt = world.InverseTransformPosition(pt);
    CHECK_NEAR(backPt.Size(), 0.0, 1e-6);

    // FQuat::FindBetweenNormals (orthogonal + antiparallel) & ContainsNaN & FBoxSphereBounds
    FQuat qUpToFwd = FQuat::FindBetweenNormals(FVector::UpVector, FVector::ForwardVector);
    FVector rotUp = qUpToFwd.RotateVector(FVector::UpVector);
    CHECK_NEAR((rotUp - FVector::ForwardVector).Size(), 0.0, 1e-6);
    FQuat qFlip = FQuat::FindBetweenNormals(FVector::UpVector, FVector::DownVector);
    FVector rotFlip = qFlip.RotateVector(FVector::UpVector);
    CHECK_NEAR((rotFlip - FVector::DownVector).Size(), 0.0, 1e-6);

    CHECK(!FVector(1.0, 2.0, 3.0).ContainsNaN());
    CHECK(FVector(std::nan(""), 0.0, 0.0).ContainsNaN());

    FLinearColor lc(0.2f, 0.4f, 0.6f, 0.8f);
    lc.Component(1) = 0.9f;
    CHECK_NEAR(lc.G, 0.9f, 1e-6);

    FBox box(FVector(-10.0, -20.0, -30.0), FVector(10.0, 20.0, 30.0));
    FBoxSphereBounds bsb(box);
    CHECK_NEAR(bsb.Origin.Size(), 0.0, 1e-6);
    CHECK_NEAR(bsb.BoxExtent.Z, 30.0, 1e-6);
    CHECK_NEAR(bsb.SphereRadius, std::sqrt(100.0 + 400.0 + 900.0), 1e-6);
}

OOOVIO_TEST(ue_containers_fstring_fname_cmdline) {
    FString p = FString("/tmp/root") / TEXT("Park") / TEXT("path.vz");
    CHECK_EQ(p.Std(), std::string("/tmp/root/Park/path.vz"));
    FString f = FString::Printf(TEXT("OooEngine_%d_%s"), 42, *FString("Acorn"));
    CHECK_EQ(f.Std(), std::string("OooEngine_42_Acorn"));

    // Case-insensitive FName backed by UUIDv7
    FName n1(TEXT("Pelvis"));
    FName n2(TEXT("pelvis"));
    CHECK(n1 == n2);
    CHECK(n1.GetEntryId().IsValid());
    CHECK(n1.GetEntryId() == n2.GetEntryId());

    // TArray::SetNumZeroed preserves existing elements and zero-initializes newly appended slots
    TArray<int32> zarr = {10, 20};
    zarr.SetNumZeroed(4);
    CHECK_EQ(zarr.Num(), 4);
    CHECK_EQ(zarr[0], 10);
    CHECK_EQ(zarr[1], 20);
    CHECK_EQ(zarr[2], 0);
    CHECK_EQ(zarr[3], 0);

    // FCommandLine + FParse
    FCommandLine::Set(TEXT("-VZProof -VZFidelity -VZHeritageProof=3 -VZTravelSlot=0123456789abcdef0123456789abcdef"));
    CHECK(FParse::Param(FCommandLine::Get(), TEXT("VZProof")));
    CHECK(FParse::Param(FCommandLine::Get(), TEXT("VZFidelity")));
    CHECK(!FParse::Param(FCommandLine::Get(), TEXT("VZMissing")));
    int32 hp = 0;
    CHECK(FParse::Value(FCommandLine::Get(), TEXT("VZHeritageProof="), hp));
    CHECK_EQ(hp, 3);
    FString slot;
    CHECK(FParse::Value(FCommandLine::Get(), TEXT("VZTravelSlot="), slot));
    CHECK_EQ(slot.Len(), 32);

    // TArray predicates
    TArray<int32> arr = {10, 20, 30};
    CHECK_EQ(arr.IndexOfByPredicate([](int32 x) { return x == 20; }), 1);
    CHECK(arr.ContainsByPredicate([](int32 x) { return x == 30; }));
    CHECK(arr.FindByPredicate([](int32 x) { return x == 10; }) != nullptr);

    // FString::ReplaceInline + TMap::FindKey + BytesToHex
    FString path = TEXT("/Game/Fidelity_v27/Mesh");
    CHECK_EQ(path.ReplaceInline(TEXT("Fidelity_v27"), TEXT("Fidelity_v28")), 1);
    CHECK_EQ(path.Std(), std::string("/Game/Fidelity_v28/Mesh"));

    TMap<FName, int32> slotMap;
    slotMap.Add(FName(TEXT("Breathing")), 0);
    slotMap.Add(FName(TEXT("Nictitate")), 1);
    const FName* foundKey = slotMap.FindKey(1);
    CHECK(foundKey != nullptr && *foundKey == FName(TEXT("Nictitate")));

    uint8 hexIn[2] = {0xAB, 0x05};
    CHECK_EQ(BytesToHex(hexIn, 2).Std(), std::string("AB05"));
}

OOOVIO_TEST(ue_json_and_sqlite_and_uobject_uuid7) {
    // JSON parsing
    FString json = TEXT("{\"resident\":\"019b-id\",\"tick\":39,\"afloat\":true,\"need\":[1.5,2.5],\"meta\":{\"nested\":\"ok\"}}");
    TSharedPtr<FJsonObject> obj;
    CHECK(FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(json), obj));
    CHECK(obj.IsValid());
    CHECK_EQ(obj->GetIntegerField(TEXT("tick")), 39);
    CHECK(obj->GetBoolField(TEXT("afloat")));
    CHECK_EQ(obj->GetStringField(TEXT("resident")).Std(), std::string("019b-id"));
    CHECK_EQ(obj->GetArrayField(TEXT("need")).Num(), 2);
    CHECK_NEAR(obj->GetArrayField(TEXT("need"))[1]->AsNumber(), 2.5, 1e-9);
    CHECK_EQ(obj->GetObjectField(TEXT("meta"))->GetStringField(TEXT("nested")).Std(), std::string("ok"));

    // SQLite in-memory database matching JourneyReplay.inl API
    FSQLiteDatabase db;
    CHECK(db.Open(TEXT(":memory:"), ESQLiteDatabaseOpenMode::ReadWriteCreate));
    bool closed = false;
    {
        ON_SCOPE_EXIT { closed = db.Close(); };
        CHECK(db.Execute(TEXT("CREATE TABLE journey(id INTEGER PRIMARY KEY, slot TEXT NOT NULL, clock INTEGER NOT NULL)")));
        FSQLitePreparedStatement ins(db, TEXT("INSERT INTO journey VALUES(?,?,?)"));
        CHECK(ins.IsValid());
        CHECK(ins.SetBindingValueByIndex(1, 1));
        CHECK(ins.SetBindingValueByIndex(2, FString(TEXT("abcd"))));
        CHECK(ins.SetBindingValueByIndex(3, 3900));
        CHECK(ins.Execute());

        FSQLitePreparedStatement sel(db, TEXT("SELECT slot, clock FROM journey WHERE id=1"));
        CHECK(sel.IsValid());
        CHECK(sel.IsReadOnly());
        CHECK(sel.Step() == ESQLitePreparedStatementStepResult::Row);
        FString slot;
        int32 clock = 0;
        CHECK(sel.GetColumnValueByIndex(0, slot));
        CHECK(sel.GetColumnValueByIndex(1, clock));
        CHECK_EQ(slot.Std(), std::string("abcd"));
        CHECK_EQ(clock, 3900);
        CHECK(sel.Step() == ESQLitePreparedStatementStepResult::Done);
    }
    CHECK(closed);

    // UObject UUIDv7 registry lookup
    UObject* u = NewObject<UObject>();
    CHECK(u != nullptr);
    CHECK(u->GetObjectId().IsValid());
    CHECK(ooovio::ObjectRegistry::Get().FindObjectById(u->GetObjectId()) == u);
    ooovio::Uuid7 uid = u->GetObjectId();
    delete u;
    CHECK(ooovio::ObjectRegistry::Get().FindObjectById(uid) == nullptr);
}

OOOVIO_TEST(ooovio_uht_generates_uclass_reflection) {
    const std::string hdr = ooovio_test::TempFilePath("ooovio_uht_sample.h");
    const std::string gen = ooovio_test::TempFilePath("ooovio_uht_sample.generated.h");
    FString sample = TEXT(
        "#pragma once\n"
        "#include \"GameFramework/GameModeBase.h\"\n"
        "UCLASS()\n"
        "class SAMPLE_API ASampleMode : public AGameModeBase\n"
        "{\n"
        "    GENERATED_BODY()\n"
        "};\n"
    );
    CHECK(FFileHelper::SaveStringToFile(sample, hdr.c_str()));
    auto r = ooovio::RunUhtOnHeader(hdr, gen, "Sample");
    CHECK(r.ok);
    CHECK(r.generated);
    CHECK_EQ(r.classes.size(), 1u);
    CHECK_EQ(r.classes[0].class_name, std::string("ASampleMode"));
    CHECK_EQ(r.classes[0].base_name, std::string("AGameModeBase"));
    CHECK_EQ(r.classes[0].generated_body_line, 6);
    FString gen_text;
    CHECK(FFileHelper::LoadFileToString(gen_text, gen.c_str()));
    CHECK(gen_text.Contains(TEXT("FID_ooovio_uht_sample_6_GENERATED_BODY")));
    CHECK(gen_text.Contains(TEXT("/Script/Sample.ASampleMode")));
}

int main(int argc, char** argv) {
    std::string filter = (argc > 1) ? argv[1] : "";
    int passed = 0, failed = 0;
    for (const auto& tc : ooovio_test::Registry()) {
        if (!filter.empty() && tc.name.find(filter) == std::string::npos) continue;
        ooovio_test::CurrentTestFails() = 0;
        std::fflush(stdout);
        std::fflush(stderr);
        tc.fn();
        if (ooovio_test::CurrentTestFails() == 0) {
            std::printf("[PASS] %s\n", tc.name.c_str());
            passed++;
        } else {
            std::printf("[FAIL] %s (%d assertions failed)\n", tc.name.c_str(), ooovio_test::CurrentTestFails());
            failed++;
        }
        std::fflush(stdout);
        std::fflush(stderr);
    }
    std::printf("\nooovio-tests: %d passed, %d failed\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
