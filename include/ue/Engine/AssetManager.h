#pragma once

#include "CoreMinimal.h"
#include "Engine/DataAsset.h"
#include "Engine/StreamableManager.h"
#include "Misc/Paths.h"

#include <filesystem>
#include <functional>
#include <unordered_map>

class UAssetManager : public UObject {
    OOOVIO_DECLARE_CLASS(UAssetManager, UObject, Engine)
public:
    FStreamableManager StreamableManager;

    static UAssetManager& Get() {
        static UAssetManager* Instance = nullptr;
        if (!Instance) {
            Instance = NewObject<UAssetManager>(nullptr, FName(TEXT("DefaultAssetManager")));
            Instance->AddToRoot();
        }
        return *Instance;
    }

    static UAssetManager* GetIfInitialized() { return &Get(); }
    static UAssetManager* GetIfValid() { return &Get(); }
    static bool IsInitialized() { return true; }

    FStreamableManager& GetStreamableManager() { return StreamableManager; }
    const FStreamableManager& GetStreamableManager() const { return StreamableManager; }

    ooovio::Uuid7 RegisterPrimaryAsset(const FPrimaryAssetId& PrimaryId, UObject* Asset) {
        return RegisterPrimaryAssetLoader(PrimaryId, [Asset]() -> UObject* { return Asset; });
    }

    ooovio::Uuid7 RegisterPrimaryAssetLoader(const FPrimaryAssetId& PrimaryId, std::function<UObject*()> LoaderFn) {
        const ooovio::Uuid7 EntryId = ooovio::Uuid7::New();
        FAssetEntry Entry;
        Entry.EntryId = EntryId;
        Entry.PrimaryId = PrimaryId;
        Entry.LoaderFn = std::move(LoaderFn);
        EntriesById_[EntryId] = std::move(Entry);
        PrimaryKeyToUuid_[MakeKey(PrimaryId)] = EntryId;
        return EntryId;
    }

    TSharedPtr<FStreamableHandle> LoadPrimaryAsset(const FPrimaryAssetId& AssetToLoad,
                                                   const TArray<FName>& LoadBundles = TArray<FName>(),
                                                   FStreamableDelegate DelegateToCall = FStreamableDelegate(),
                                                   int32 Priority = 0) {
        TArray<FPrimaryAssetId> List;
        List.Add(AssetToLoad);
        return LoadPrimaryAssets(List, LoadBundles, std::move(DelegateToCall), Priority);
    }

    TSharedPtr<FStreamableHandle> LoadPrimaryAssets(const TArray<FPrimaryAssetId>& AssetsToLoad,
                                                    const TArray<FName>& LoadBundles = TArray<FName>(),
                                                    FStreamableDelegate DelegateToCall = FStreamableDelegate(),
                                                    int32 Priority = 0) {
        (void)LoadBundles;
        (void)Priority;
        auto Handle = MakeShared<FStreamableHandle>();
        Handle->CompleteDelegate = std::move(DelegateToCall);

        for (const FPrimaryAssetId& Id : AssetsToLoad) {
            if (UObject* Obj = LoadPrimaryAssetInternal(Id)) {
                Handle->LoadedAssets.Add(Obj);
            }
        }

        Handle->bCompleted.store(true);
        Handle->CompleteDelegate.ExecuteIfBound();
        return Handle;
    }

    UObject* GetPrimaryAssetObject(const FPrimaryAssetId& AssetToFind) const {
        auto KeyIt = PrimaryKeyToUuid_.find(MakeKey(AssetToFind));
        if (KeyIt == PrimaryKeyToUuid_.end()) return nullptr;
        auto EntryIt = EntriesById_.find(KeyIt->second);
        if (EntryIt == EntriesById_.end()) return nullptr;
        return EntryIt->second.LoadedObject;
    }

    template <typename T>
    T* GetPrimaryAssetObject(const FPrimaryAssetId& AssetToFind) const {
        return Cast<T>(GetPrimaryAssetObject(AssetToFind));
    }

    void UnloadPrimaryAsset(const FPrimaryAssetId& AssetToUnload) {
        auto KeyIt = PrimaryKeyToUuid_.find(MakeKey(AssetToUnload));
        if (KeyIt == PrimaryKeyToUuid_.end()) return;
        auto EntryIt = EntriesById_.find(KeyIt->second);
        if (EntryIt != EntriesById_.end()) {
            EntryIt->second.LoadedObject = nullptr;
        }
    }

    void UnloadPrimaryAssets(const TArray<FPrimaryAssetId>& AssetsToUnload) {
        for (const FPrimaryAssetId& Id : AssetsToUnload) {
            UnloadPrimaryAsset(Id);
        }
    }

    bool GetPrimaryAssetPath(const FPrimaryAssetId& AssetId, FSoftObjectPath& OutPath) const {
        if (!AssetId.IsValid()) return false;
        OutPath = FSoftObjectPath(FString::Printf(TEXT("/Game/%s/%s"),
                                                  *AssetId.PrimaryAssetType.ToString(),
                                                  *AssetId.PrimaryAssetName.ToString()));
        return true;
    }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) override {
        UObject::AddReferencedObjects(Collector);
        for (auto& Kv : EntriesById_) {
            if (Kv.second.LoadedObject) {
                Collector.AddReferencedObject(Kv.second.LoadedObject);
            }
        }
    }

private:
    struct FAssetEntry {
        ooovio::Uuid7 EntryId;
        FPrimaryAssetId PrimaryId;
        std::function<UObject*()> LoaderFn;
        UObject* LoadedObject = nullptr;
    };

    static uint64 MakeKey(const FPrimaryAssetId& Id) {
        const uint64 Hi = static_cast<uint64>(static_cast<uint32>(Id.PrimaryAssetType.GetName().GetComparisonIndex()));
        const uint64 Lo = static_cast<uint64>(static_cast<uint32>(Id.PrimaryAssetName.GetComparisonIndex()));
        return (Hi << 32) | Lo;
    }

    UObject* LoadPrimaryAssetInternal(const FPrimaryAssetId& Id) {
        auto KeyIt = PrimaryKeyToUuid_.find(MakeKey(Id));
        if (KeyIt != PrimaryKeyToUuid_.end()) {
            auto EntryIt = EntriesById_.find(KeyIt->second);
            if (EntryIt != EntriesById_.end()) {
                if (!EntryIt->second.LoadedObject && EntryIt->second.LoaderFn) {
                    EntryIt->second.LoadedObject = EntryIt->second.LoaderFn();
                }
                return EntryIt->second.LoadedObject;
            }
        }
        FSoftObjectPath Path;
        if (GetPrimaryAssetPath(Id, Path)) {
            if (UObject* Loaded = StreamableManager.LoadSynchronous(Path, false)) {
                RegisterPrimaryAsset(Id, Loaded);
                EntriesById_[PrimaryKeyToUuid_[MakeKey(Id)]].LoadedObject = Loaded;
                return Loaded;
            }
        }
        // Recursive Content/ scan fallback by PrimaryAssetName stem (e.g., Monster_MinionRanged -> /Game/.../Monster_MinionRanged)
        const std::string target_stem = Id.PrimaryAssetName.ToString().Std();
        if (!target_stem.empty()) {
            const std::string content_root = FPaths::ProjectContentDir().Std();
            std::error_code ec;
            if (!content_root.empty() && std::filesystem::is_directory(content_root, ec)) {
                if (ContentStemCacheRoot_ != content_root) {
                    ContentStemCacheRoot_ = content_root;
                    ContentStemToGamePath_.clear();
                    for (const auto& ent : std::filesystem::recursive_directory_iterator(
                             content_root, std::filesystem::directory_options::skip_permission_denied, ec)) {
                        if (!ent.is_regular_file(ec)) continue;
                        if (ent.path().extension() != ".uasset") continue;
                        std::string stem = ent.path().stem().string();
                        auto rel = std::filesystem::relative(ent.path(), content_root, ec);
                        if (ec) continue;
                        std::string rel_no_ext = rel.replace_extension().generic_string();
                        std::string game_path = "/Game/" + rel_no_ext;
                        ContentStemToGamePath_[stem] = game_path;
                        std::string lower_stem = stem;
                        for (char& ch : lower_stem) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                        ContentStemToGamePath_[lower_stem] = game_path;
                    }
                }
                auto cit = ContentStemToGamePath_.find(target_stem);
                if (cit == ContentStemToGamePath_.end()) {
                    std::string lower_target = target_stem;
                    for (char& ch : lower_target) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    cit = ContentStemToGamePath_.find(lower_target);
                }
                if (cit != ContentStemToGamePath_.end()) {
                    FSoftObjectPath found_path(FString(cit->second.c_str()));
                    if (UObject* Loaded = StreamableManager.LoadSynchronous(found_path, false)) {
                        RegisterPrimaryAsset(Id, Loaded);
                        EntriesById_[PrimaryKeyToUuid_[MakeKey(Id)]].LoadedObject = Loaded;
                        return Loaded;
                    }
                }
            }
        }
        return nullptr;
    }

    std::unordered_map<ooovio::Uuid7, FAssetEntry> EntriesById_;
    std::unordered_map<uint64, ooovio::Uuid7> PrimaryKeyToUuid_;
    std::string ContentStemCacheRoot_;
    std::unordered_map<std::string, std::string> ContentStemToGamePath_;
};
