#include "test_framework.h"
#include "ooovio/uht.h"
#include "ooovio/uasset_reader.h"
#include "ooovio/engine_host.h"
#include "ue/CoreMinimal.h"
#include "ue/EnhancedInput.h"
#include "ue/GameFramework/Character.h"
#include "ue/GameFramework/GameplayFrameworkExt.h"
#include "ue/Misc/Paths.h"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

namespace {

class UTestReflectedDataAsset : public UObject {
    OOOVIO_DECLARE_CLASS(UTestReflectedDataAsset, UObject, TestMod)
public:
    float WalkSpeed = 100.0f;
    int32 MaxCharges = 1;
    bool bCanFly = false;
    FName AssetTag;
    FString Label;
    FVector Offset = FVector::ZeroVector;
    FGameplayTag AbilityTag;
    TObjectPtr<UInputAction> MoveAction;
    TSubclassOf<AActor> SpawnClass;
    TArray<TSubclassOf<AActor>> ExtraClasses;
    TMap<FName, FName> BoneMap;
};

static void RegisterTestReflectedProps() {
    UClass* C = UTestReflectedDataAsset::StaticClass();
    ooovio::RegisterReflectedProperty(C, "WalkSpeed", &UTestReflectedDataAsset::WalkSpeed, true);
    ooovio::RegisterReflectedProperty(C, "MaxCharges", &UTestReflectedDataAsset::MaxCharges, true);
    ooovio::RegisterReflectedProperty(C, "bCanFly", &UTestReflectedDataAsset::bCanFly, false);
    ooovio::RegisterReflectedProperty(C, "AssetTag", &UTestReflectedDataAsset::AssetTag, false);
    ooovio::RegisterReflectedProperty(C, "Label", &UTestReflectedDataAsset::Label, true);
    ooovio::RegisterReflectedProperty(C, "Offset", &UTestReflectedDataAsset::Offset, true);
    ooovio::RegisterReflectedProperty(C, "AbilityTag", &UTestReflectedDataAsset::AbilityTag, false);
    ooovio::RegisterReflectedProperty(C, "MoveAction", &UTestReflectedDataAsset::MoveAction, false);
    ooovio::RegisterReflectedProperty(C, "SpawnClass", &UTestReflectedDataAsset::SpawnClass, false);
    ooovio::RegisterReflectedProperty(C, "ExtraClasses", &UTestReflectedDataAsset::ExtraClasses, false);
    ooovio::RegisterReflectedProperty(C, "BoneMap", &UTestReflectedDataAsset::BoneMap, false);
}

} // namespace

OOOVIO_TEST(UProp_ReflectionSettersGettersAndUhtEmission) {
    using namespace ooovio;
    RegisterTestReflectedProps();

    auto* da = NewObject<UTestReflectedDataAsset>(nullptr, TEXT("TestDA"));
    auto* ia = NewObject<UInputAction>(nullptr, TEXT("IA_TestMove"));
    ia->ValueType = EInputActionValueType::Axis2D;

    std::unordered_map<std::string, FReflectedPropValue> props;
    props["WalkSpeed"] = FReflectedPropValue::MakeFloat(625.5f);
    props["MaxCharges"] = FReflectedPropValue::MakeInt(4);
    props["bCanFly"] = FReflectedPropValue::MakeBool(true);
    props["AssetTag"] = FReflectedPropValue::MakeName("HeroConfig");
    props["Label"] = FReflectedPropValue::MakeString("Paladin");
    props["Offset"] = FReflectedPropValue::MakeVector(FVector(10.0, 20.0, 30.0));
    props["AbilityTag"] = FReflectedPropValue::MakeGameplayTag("Action.PrimaryAttack");
    props["MoveAction"] = FReflectedPropValue::MakeObjectPtr(ia);
    props["SpawnClass"] = FReflectedPropValue::MakeClassPtr(ACharacter::StaticClass());
    {
        FReflectedPropValue arr;
        arr.kind = EReflectedValueKind::Array;
        arr.array_val.push_back(FReflectedPropValue::MakeClassPtr(ACharacter::StaticClass()));
        props["ExtraClasses"] = std::move(arr);
    }
    {
        FReflectedPropValue mp;
        mp.kind = EReflectedValueKind::Map;
        mp.map_val["pelvis"] = FReflectedPropValue::MakeName("spine_01");
        props["BoneMap"] = std::move(mp);
    }

    CHECK(ApplyReflectedProperties(da, props));
    CHECK_NEAR(da->WalkSpeed, 625.5f, 1e-3f);
    CHECK_EQ(da->MaxCharges, 4);
    CHECK(da->bCanFly);
    CHECK_EQ(da->AssetTag.ToString().Std(), "HeroConfig");
    CHECK_EQ(da->Label.Std(), "Paladin");
    CHECK_NEAR(da->Offset.Z, 30.0, 1e-4);
    CHECK_EQ(da->AbilityTag.ToString().Std(), "Action.PrimaryAttack");
    CHECK(da->AbilityTag.IsValid());
    CHECK(da->MoveAction.Get() == ia);
    CHECK(da->SpawnClass.Get() == ACharacter::StaticClass());
    CHECK_EQ(da->ExtraClasses.Num(), 1);
    CHECK(da->ExtraClasses[0].Get() == ACharacter::StaticClass());
    CHECK(da->BoneMap.Contains(FName(TEXT("pelvis"))));

    // Verify ReadReplicatedProperties collects only bReplicated == true fields
    std::unordered_map<std::string, FReflectedPropValue> rep_out;
    CHECK(ReadReplicatedProperties(da, rep_out));
    CHECK(rep_out.count("WalkSpeed") == 1u);
    CHECK(rep_out.count("MaxCharges") == 1u);
    CHECK(rep_out.count("Label") == 1u);
    CHECK(rep_out.count("Offset") == 1u);
    CHECK(rep_out.count("bCanFly") == 0u);

    // Verify ooovio-uht emits _ooovio_register_properties in .generated.h and .gen.cpp
    fs::path tmp_dir = fs::temp_directory_path() / ("ooovio_uht_prop_" + Uuid7::New().ToString());
    fs::create_directories(tmp_dir);
    fs::path hdr = tmp_dir / "SampleConfig.h";
    {
        std::ofstream ofs(hdr);
        ofs << "#pragma once\n"
            << "#include \"CoreMinimal.h\"\n"
            << "#include \"SampleConfig.generated.h\"\n"
            << "UCLASS()\n"
            << "class USampleConfig : public UObject {\n"
            << "    GENERATED_BODY()\n"
            << "protected:\n"
            << "    UPROPERTY(EditDefaultsOnly, Replicated)\n"
            << "    float Health = 100.f;\n"
            << "    UPROPERTY(EditDefaultsOnly)\n"
            << "    uint32 bBitFlag : 1;\n"
            << "};\n";
    }
    fs::path gen_h = tmp_dir / "SampleConfig.generated.h";
    UhtResult ur = RunUhtOnHeader(hdr.string(), gen_h.string(), "SampleMod");
    CHECK(ur.ok && ur.generated && ur.has_gen_cpp_body);
    std::ifstream gcpp(ur.gen_cpp_path);
    std::ostringstream gss;
    gss << gcpp.rdbuf();
    std::string gtxt = gss.str();
    CHECK(gtxt.find("USampleConfig::_ooovio_register_properties") != std::string::npos);
    CHECK(gtxt.find("RegisterReflectedProperty(C, \"Health\", &USampleConfig::Health, true)") != std::string::npos);
    CHECK(gtxt.find("bBitFlag") == std::string::npos); // bitfields safely skipped
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
}

OOOVIO_TEST(UProp_RealActionRoguelikeInputAndDataAssetDeserialization) {
    using namespace ooovio;
    const std::string ar_root = ooovio_test::ActionRoguelikeRoot();
    std::error_code ec;
    if (!fs::exists(ar_root + "/ActionRoguelike.uproject", ec)) OOOVIO_SKIP_TEST("optional sample project not present");

    FPaths::SetProjectDir(FString(ar_root));

    // 1. Deserialize real IA_Move.uasset (Axis2D) & IA_PrimaryAttack.uasset
    auto* ia_move = LoadObject<UInputAction>(nullptr, TEXT("/Game/ActionRoguelike/Input/IA_Move"));
    CHECK(ia_move != nullptr);
    CHECK(ia_move->ValueType == EInputActionValueType::Axis2D);

    auto* ia_fire = LoadObject<UInputAction>(nullptr, TEXT("/Game/ActionRoguelike/Input/IA_PrimaryAttack"));
    CHECK(ia_fire != nullptr);

    // 2. Deserialize real IMC_PlayerDefault.uasset and verify mappings + modifiers
    auto* imc = LoadObject<UInputMappingContext>(nullptr, TEXT("/Game/ActionRoguelike/Input/IMC_PlayerDefault"));
    CHECK(imc != nullptr);
    CHECK(imc->Mappings.Num() >= 5);

    bool found_w = false, found_lmb = false;
    for (int32 i = 0; i < imc->Mappings.Num(); ++i) {
        const auto& m = imc->Mappings[i];
        if (m.Action == ia_move && m.Key == EKeys::W) found_w = true;
        if (m.Action == ia_fire && m.Key == EKeys::LeftMouseButton) found_lmb = true;
    }
    CHECK(found_w);
    CHECK(found_lmb);

    // 3. Extract CDO properties from real PlayerConfigData.uasset and PlayerCharacter.uasset
    std::unordered_map<std::string, FReflectedPropValue> pcd_props;
    CHECK(ExtractUAssetObjectProperties(ar_root + "/Content/ActionRoguelike/DataAssets/PlayerConfigData.uasset", pcd_props));
    CHECK(pcd_props.count("Input_Move") == 1u);
    CHECK(pcd_props.count("Input_PrimaryAttack") == 1u);
    CHECK(pcd_props.count("Input_Jump") == 1u);

    std::unordered_map<std::string, FReflectedPropValue> pc_props;
    std::unordered_map<std::string, std::unordered_map<std::string, FReflectedPropValue>> pc_subs;
    CHECK(ExtractUAssetObjectProperties(ar_root + "/Content/ActionRoguelike/PlayerCharacter.uasset", pc_props, &pc_subs));
    CHECK(pc_props.count("PlayerConfig") == 1u);
    CHECK(pc_props["PlayerConfig"].str_val.find("PlayerConfigData") != std::string::npos);
    CHECK(pc_subs.count("ActionComp") == 1u);
    CHECK(pc_subs["ActionComp"].count("DefaultActions") == 1u);
    CHECK(pc_subs["ActionComp"]["DefaultActions"].array_val.size() >= 3u);

    // 4. Test FInputActionInstance binding + Mouse2D dispatch on UEnhancedInputLocalPlayerSubsystem
    UWorld* world = NewObject<UWorld>(nullptr, TEXT("UPropEnhancedInputWorld"));
    auto* pc = world->SpawnActor<APlayerController>();
    auto* actor = world->SpawnActor<AActor>();
    auto* eic = NewObject<UEnhancedInputComponent>(actor, TEXT("EIC"));
    eic->RegisterComponent();

    struct MoveReceiver {
        double last_mag = 0.0;
        bool fired = false;
        void OnMove(const FInputActionInstance& Inst) {
            last_mag = Inst.GetValue().Get<FVector2D>().Size();
        }
        void OnFire() { fired = true; }
    };
    MoveReceiver rx;
    // Bind via direct callback + FInputActionInstance member-function style
    eic->BindAction(ia_move, ETriggerEvent::Triggered, [&](const FInputActionValue& v) {
        FInputActionInstance inst(ia_move, v, ETriggerEvent::Triggered);
        rx.OnMove(inst);
    });
    eic->BindAction(ia_fire, ETriggerEvent::Triggered, [&](const FInputActionValue&) { rx.OnFire(); });

    auto* eis = pc->GetLocalPlayer()->GetSubsystem<UEnhancedInputLocalPlayerSubsystem>();
    eis->AddMappingContext(imc, 0);
    pc->OnKeyDown(EKeys::W);
    pc->OnKeyDown(EKeys::LeftMouseButton);
    eis->ProcessPlayerInput(pc, eic, 0.016f);
    CHECK(rx.last_mag > 0.5);
    CHECK(rx.fired);
}
