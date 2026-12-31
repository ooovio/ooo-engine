#include "test_framework.h"
#include "ooovio/builder.h"
#include "ooovio/uuid7.h"
#include "ooovio/job_system.h"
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

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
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

OOOVIO_TEST(job_system_parallel_for_exception_safety) {
    // 1. Exact #5 reproducer: throwing serial ParallelFor must not poison nesting depth
    bool caught_serial = false;
    try {
        ooovio::JobSystem::Get().ParallelFor(1, 1, [](size_t, size_t) {
            throw std::runtime_error("serial boom");
        });
    } catch (const std::runtime_error&) {
        caught_serial = true;
    }
    CHECK(caught_serial);

    std::atomic<int> chunks_after_serial{0};
    ooovio::JobSystem::Get().ParallelFor(20, 1, [&](size_t b, size_t e) {
        chunks_after_serial.fetch_add(static_cast<int>(e - b), std::memory_order_relaxed);
    });
    CHECK_EQ(chunks_after_serial.load(), 20);

    // 2. Worker-thread throw: all in-flight worker invocations must drain before unwind
    std::atomic<int> in_flight{0};
    std::atomic<int> saw_workers{0};
    bool caught_worker = false;
    try {
        ooovio::JobSystem::Get().ParallelFor(64, 1, [&](size_t b, size_t) {
            in_flight.fetch_add(1, std::memory_order_acq_rel);
            struct FlightGuard {
                std::atomic<int>& c;
                ~FlightGuard() noexcept { c.fetch_sub(1, std::memory_order_acq_rel); }
            } fg{in_flight};
            saw_workers.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (b == 12) {
                throw std::runtime_error("worker boom");
            }
        });
    } catch (const std::runtime_error& ex) {
        caught_worker = (std::strcmp(ex.what(), "worker boom") == 0);
    }
    CHECK(caught_worker);
    CHECK_EQ(in_flight.load(std::memory_order_acquire), 0);
    CHECK(saw_workers.load() >= 1);

    // 3. Worker pool remains alive and executes all chunks after worker exception
    std::atomic<int> post_worker_total{0};
    ooovio::JobSystem::Get().ParallelFor(64, 1, [&](size_t b, size_t e) {
        post_worker_total.fetch_add(static_cast<int>(e - b), std::memory_order_relaxed);
    });
    CHECK_EQ(post_worker_total.load(), 64);

    // 4. Nested ParallelFor throwing & caught inside parallel callback preserves outer & subsequent runs
    std::atomic<int> nested_caught{0};
    std::atomic<int> outer_total{0};
    ooovio::JobSystem::Get().ParallelFor(8, 1, [&](size_t b, size_t e) {
        try {
            ooovio::JobSystem::Get().ParallelFor(4, 1, [](size_t, size_t) {
                throw std::runtime_error("nested boom");
            });
        } catch (const std::runtime_error&) {
            nested_caught.fetch_add(1, std::memory_order_relaxed);
        }
        outer_total.fetch_add(static_cast<int>(e - b), std::memory_order_relaxed);
    });
    CHECK_EQ(nested_caught.load(), 8);
    CHECK_EQ(outer_total.load(), 8);

    std::atomic<int> final_total{0};
    ooovio::JobSystem::Get().ParallelFor(32, 1, [&](size_t b, size_t e) {
        final_total.fetch_add(static_cast<int>(e - b), std::memory_order_relaxed);
    });
    CHECK_EQ(final_total.load(), 32);
}

OOOVIO_TEST(uuid7_from_string_strict_validation) {
    ooovio::Uuid7 gen = ooovio::Uuid7::New();
    CHECK(gen.IsRfc9562V7());
    CHECK(!ooovio::Uuid7::Nil().IsRfc9562V7());

    const char* kCanonLower = "01890abc-def0-7123-8123-456789abcdef";
    const char* kCanonUpper = "01890ABC-DEF0-7123-8123-456789ABCDEF";
    const char* kCompact    = "01890abcdef071238123456789abcdef";
    const char* kNilCanon   = "00000000-0000-0000-0000-000000000000";
    const char* kNilCompact = "00000000000000000000000000000000";
    const char* kV4Canon    = "01890abc-def0-4123-8123-456789abcdef";

    ooovio::Uuid7 u1, u2, u3, un1, un2, uv4;
    CHECK(ooovio_uuid7_from_string(kCanonLower, &u1.raw));
    CHECK(ooovio_uuid7_from_string(kCanonUpper, &u2.raw));
    CHECK(ooovio_uuid7_from_string(kCompact, &u3.raw));
    CHECK(u1 == u2);
    CHECK(u1 == u3);
    CHECK(u1.IsRfc9562V7());

    CHECK(ooovio_uuid7_from_string(kNilCanon, &un1.raw));
    CHECK(ooovio_uuid7_from_string(kNilCompact, &un2.raw));
    CHECK(un1.IsNil() && un2.IsNil());
    CHECK(!un1.IsRfc9562V7());

    CHECK(ooovio_uuid7_from_string(kV4Canon, &uv4.raw));
    CHECK(!uv4.IsRfc9562V7());

    const ooovio::Uuid7 sentinel = u1;
    const char* kInvalid[] = {
        "01890abc-def0-7123-8123-456789abcdef-extra",
        "01890abc-def0-7123-8123-456789abcdef0",
        " 01890abc-def0-7123-8123-456789abcdef",
        "01890abc-def0-7123-8123-456789abcdef ",
        "0189-0abcdef0-7123-8123-456789abcdef",
        "01890abc--def0-7123-8123-456789abcdef",
        "01890abc-def071238123456789abcde",
        "",
        "01890abcdef071238123456789abcde",
        "01890abcdef071238123456789abcdef0",
        "01890abcdef0-7123-8123-456789abcdef",
        "01890abc-def0-7123-8123-456789abcdeg",
        "01890abc-def0-7123-8123-456789abcdeZ",
    };
    for (const char* bad : kInvalid) {
        ooovio::Uuid7 out = sentinel;
        CHECK(!ooovio_uuid7_from_string(bad, &out.raw));
        CHECK(out == sentinel);
    }
    CHECK(!ooovio_uuid7_from_string(nullptr, &u1.raw));
    CHECK(!ooovio_uuid7_from_string(kCanonLower, nullptr));
}

OOOVIO_TEST(json_rfc8259_unicode_numbers_and_depth) {
    auto Parse = [](const std::string& s, TSharedPtr<FJsonValue>& out) -> bool {
        return FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(s)), out);
    };

    // BMP escapes & non-BMP surrogate pair (\uD83D\uDE00 -> F0 9F 98 80)
    {
        const std::string bmp_and_emoji =
            std::string("{\"a\":\"\\u0041\",\"e\":\"\\u00E9\",\"c\":\"\\u4E2D\",\"emoji\":\"\\uD83D\\uDE00\",\"raw\":\"\xF0\x9F\x98\x80\"}");
        TSharedPtr<FJsonValue> v;
        CHECK(Parse(bmp_and_emoji, v));
        CHECK(v.IsValid() && v->Type == EJson::Object);
        auto o = v->AsObject();
        CHECK_EQ(o->GetStringField(TEXT("a")).Std(), std::string("A"));
        CHECK_EQ(o->GetStringField(TEXT("e")).Std(), std::string("\xC3\xA9"));
        CHECK_EQ(o->GetStringField(TEXT("c")).Std(), std::string("\xE4\xB8\xAD"));
        const std::string emoji = o->GetStringField(TEXT("emoji")).Std();
        CHECK_EQ(emoji.size(), 4u);
        CHECK_EQ(static_cast<uint8_t>(emoji[0]), 0xF0u);
        CHECK_EQ(static_cast<uint8_t>(emoji[1]), 0x9Fu);
        CHECK_EQ(static_cast<uint8_t>(emoji[2]), 0x98u);
        CHECK_EQ(static_cast<uint8_t>(emoji[3]), 0x80u);
        CHECK_EQ(o->GetStringField(TEXT("raw")).Std(), emoji);
    }

    // Invalid escapes, surrogates, control characters, and raw UTF-8
    const std::string kBadStrings[] = {
        R"({"s":"\uD83D"})",
        R"({"s":"\uD83D\u0041"})",
        R"({"s":"\uDE00"})",
        std::string("{\"s\":\"a\nb\"}"),
        std::string("{\"s\":\"a\x00" "b\"}", 11u),
        std::string("{\"s\":\"a\x1F" "b\"}"),
        std::string("{\"s\":\"\xFF\"}"),
        std::string("{\"s\":\"\xC0\xAF\"}"),
    };
    for (const auto& bad : kBadStrings) {
        TSharedPtr<FJsonValue> v;
        CHECK(!Parse(bad, v));
    }

    // Valid numbers
    {
        TSharedPtr<FJsonValue> v;
        CHECK(Parse(R"([0,-0,42,-12.34e-5,1E+10,1.7976931348623157e308])", v));
        CHECK(v.IsValid() && v->Type == EJson::Array);
        CHECK_EQ(v->AsArray().Num(), 6);
        CHECK_NEAR(v->AsArray()[0]->AsNumber(), 0.0, 0.0);
        CHECK_NEAR(v->AsArray()[2]->AsNumber(), 42.0, 0.0);
        CHECK_NEAR(v->AsArray()[3]->AsNumber(), -12.34e-5, 1e-12);
        CHECK_NEAR(v->AsArray()[4]->AsNumber(), 1e10, 1.0);
    }

    // Invalid numbers (RFC 8259 + finite-number policy)
    const char* kBadNumbers[] = {
        R"({"n":01})",
        R"({"n":-01})",
        R"({"n":00})",
        R"({"n":1.})",
        R"({"n":.5})",
        R"({"n":+1})",
        R"({"n":1e})",
        R"({"n":1e+})",
        R"({"n":1e400})",
        R"({"n":-1e400})",
        R"({"n":NaN})",
        R"({"n":Infinity})",
        R"({"n":-})",
    };
    for (const char* bad : kBadNumbers) {
        TSharedPtr<FJsonValue> v;
        CHECK(!Parse(bad, v));
    }

    // Nesting depth enforcement
    {
        const std::string ok64 = std::string(64, '[') + "1" + std::string(64, ']');
        TSharedPtr<FJsonValue> v;
        CHECK(Parse(ok64, v));

        const std::string bad130 = std::string(130, '[') + "1" + std::string(130, ']');
        TSharedPtr<FJsonValue> v2;
        CHECK(!Parse(bad130, v2));
    }
}

OOOVIO_TEST(test_harness_skip_and_unmatched_filter_semantics) {
    std::vector<ooovio_test::TestCase> synth = {
        {"alpha_pass", "unit", []() { CHECK(true); }},
        {"beta_skip", "hardware", []() { OOOVIO_SKIP_TEST("no gpu"); }},
        {"gamma_fail_beats_skip", "integration", []() {
            ooovio_test::CurrentTestFails()++;
            OOOVIO_SKIP_TEST("should not hide fail");
        }},
    };

    // Full run across all suites
    {
        ooovio_test::TestRunOptions opts;
        opts.quiet = true;
        ooovio_test::TestRunSummary sum;
        const int rc = ooovio_test::RunRegisteredTests(synth, opts, &sum);
        CHECK_EQ(rc, 1);
        CHECK_EQ(sum.matched, 3);
        CHECK_EQ(sum.passed, 1);
        CHECK_EQ(sum.skipped, 1);
        CHECK_EQ(sum.failed, 1);
        CHECK(!sum.unmatched_filter);
        CHECK_EQ(sum.results[1].skip_reason, std::string("no gpu"));
        CHECK(sum.results[2].outcome == ooovio_test::TestOutcome::Fail);

        // Machine-readable JSON output must parse cleanly with strict FJsonSerializer
        const std::string json = ooovio_test::FormatTestRunJson(sum);
        TSharedPtr<FJsonObject> obj;
        CHECK(FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(FString(json)), obj));
        CHECK_EQ(obj->GetIntegerField(TEXT("passed")), 1);
        CHECK_EQ(obj->GetIntegerField(TEXT("skipped")), 1);
        CHECK_EQ(obj->GetIntegerField(TEXT("failed")), 1);
    }

    // Suite filtering
    {
        ooovio_test::TestRunOptions opts;
        opts.quiet = true;
        opts.suite_filter = "hardware";
        ooovio_test::TestRunSummary sum;
        const int rc = ooovio_test::RunRegisteredTests(synth, opts, &sum);
        CHECK_EQ(rc, 0);
        CHECK_EQ(sum.matched, 1);
        CHECK_EQ(sum.skipped, 1);
        CHECK_EQ(sum.passed, 0);
        CHECK_EQ(sum.failed, 0);
    }

    // Nonempty unmatched filter MUST exit nonzero
    {
        ooovio_test::TestRunOptions opts;
        opts.quiet = true;
        opts.filter = "does_not_exist_anywhere";
        ooovio_test::TestRunSummary sum;
        const int rc = ooovio_test::RunRegisteredTests(synth, opts, &sum);
        CHECK_EQ(rc, 1);
        CHECK(sum.unmatched_filter);
        CHECK_EQ(sum.matched, 0);
    }
}

int main(int argc, char** argv) {
    ooovio_test::TestRunOptions opts;
    bool list_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--suite" && i + 1 < argc) {
            opts.suite_filter = argv[++i];
        } else if (arg == "--json") {
            opts.json_stdout = true;
        } else if (arg == "--json-out" && i + 1 < argc) {
            opts.json_out_path = argv[++i];
        } else if (arg == "--list") {
            list_only = true;
        } else if (arg == "--internal-resolve-modules" && i + 1 < argc) {
            std::string err;
            bool rebuilt = false;
            std::string bins = ooovio::ResolveOrBuildProjectModules(argv[i + 1], "", &err, &rebuilt);
            std::printf("%s|%s|%s\n", rebuilt ? "1" : "0", bins.c_str(), err.c_str());
            std::fflush(stdout);
            return bins.empty() ? 2 : 0;
        } else if (!arg.empty() && arg[0] != '-') {
            opts.filter = arg;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            return 2;
        }
    }
    if (list_only) {
        const bool use_suite = !opts.suite_filter.empty() && opts.suite_filter != "all";
        for (const auto& tc : ooovio_test::Registry()) {
            if (use_suite && tc.suite != opts.suite_filter) continue;
            if (!opts.filter.empty() && tc.name.find(opts.filter) == std::string::npos) continue;
            std::printf("[%s] %s\n", tc.suite.c_str(), tc.name.c_str());
        }
        return 0;
    }
    return ooovio_test::RunRegisteredTests(ooovio_test::Registry(), opts);
}
