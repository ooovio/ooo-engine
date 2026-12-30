#include "ooovio/vio_framework_ext.h"
#include "ooovio/job_system.h"
#include "ooovio/vio_lz.h"
#include "ue/Hash/Blake3.h"

#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <unordered_set>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

// ============================================================================
// 1. Streaming Data Layers & HLOD Runtime
// ============================================================================

ooovio::Uuid7 FVioDataLayerManager::CreateDataLayer(const FString& Label) {
    FVioDataLayer layer;
    layer.LayerId = ooovio::Uuid7::New();
    layer.Label = Label;
    layer.State = EVioDataLayerState::Unloaded;
    const ooovio::Uuid7 id = layer.LayerId;
    Layers_.emplace(id, std::move(layer));
    return id;
}

void FVioDataLayerManager::SetActorActiveState(AActor* Actor, bool bActive) {
    if (!Actor) return;
    Actor->SetActorHiddenInGame(!bActive);
    if (Actor->RootComponent) {
        Actor->RootComponent->SetVisibility(bActive, true);
    }

    std::unordered_set<ooovio::Uuid7> visitedPrims;
    auto togglePrim = [&](UPrimitiveComponent* prim) {
        if (!prim) return;
        if (!visitedPrims.insert(prim->ObjectId).second) return;
        if (bActive) {
            auto it = SavedCollisionStates_.find(prim->ObjectId);
            const ECollisionEnabled::Type restored =
                (it != SavedCollisionStates_.end()) ? it->second : ECollisionEnabled::QueryAndPhysics;
            prim->SetCollisionEnabled(restored);
        } else {
            if (SavedCollisionStates_.find(prim->ObjectId) == SavedCollisionStates_.end()) {
                SavedCollisionStates_.emplace(prim->ObjectId, prim->CollisionEnabled);
            }
            prim->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        }
    };

    if (auto* rootPrim = Cast<UPrimitiveComponent>(Actor->RootComponent)) {
        togglePrim(rootPrim);
    }
    for (UActorComponent* comp : Actor->OwnedComponents) {
        if (auto* prim = Cast<UPrimitiveComponent>(comp)) {
            togglePrim(prim);
        }
    }
}

bool FVioDataLayerManager::AddActorToLayer(const ooovio::Uuid7& LayerId, AActor* Actor) {
    if (!Actor) return false;
    auto it = Layers_.find(LayerId);
    if (it == Layers_.end()) return false;
    FVioDataLayer& layer = it->second;
    if (layer.ActorIds.insert(Actor->ObjectId).second) {
        layer.Actors.push_back(Actor);
        SetActorActiveState(Actor, layer.State == EVioDataLayerState::Activated);
    }
    return true;
}

bool FVioDataLayerManager::RemoveActorFromLayer(const ooovio::Uuid7& LayerId, AActor* Actor) {
    if (!Actor) return false;
    auto it = Layers_.find(LayerId);
    if (it == Layers_.end()) return false;
    FVioDataLayer& layer = it->second;
    if (layer.ActorIds.erase(Actor->ObjectId) == 0) return false;
    layer.Actors.erase(std::remove_if(layer.Actors.begin(), layer.Actors.end(), [&](AActor* a) {
        return a && a->ObjectId == Actor->ObjectId;
    }), layer.Actors.end());
    return true;
}

bool FVioDataLayerManager::SetDataLayerState(const ooovio::Uuid7& LayerId, EVioDataLayerState NewState) {
    auto it = Layers_.find(LayerId);
    if (it == Layers_.end()) return false;
    FVioDataLayer& layer = it->second;
    layer.State = NewState;
    const bool bActive = (NewState == EVioDataLayerState::Activated);
    for (AActor* actor : layer.Actors) {
        SetActorActiveState(actor, bActive);
    }
    return true;
}

EVioDataLayerState FVioDataLayerManager::GetDataLayerState(const ooovio::Uuid7& LayerId) const {
    auto it = Layers_.find(LayerId);
    return it != Layers_.end() ? it->second.State : EVioDataLayerState::Unloaded;
}

bool FVioDataLayerManager::HasDataLayer(const ooovio::Uuid7& LayerId) const {
    return Layers_.find(LayerId) != Layers_.end();
}

size_t FVioDataLayerManager::GetLayerActorCount(const ooovio::Uuid7& LayerId) const {
    auto it = Layers_.find(LayerId);
    return it != Layers_.end() ? it->second.Actors.size() : 0u;
}

ooovio::Uuid7 FVioDataLayerManager::RegisterHLODProxy(const FVioHLODProxy& Proxy) {
    FVioHLODProxy copy = Proxy;
    if (copy.ProxyId.IsNil()) {
        copy.ProxyId = ooovio::Uuid7::New();
    }
    const ooovio::Uuid7 id = copy.ProxyId;
    HLODProxies_[id] = std::move(copy);
    return id;
}

bool FVioDataLayerManager::UnregisterHLODProxy(const ooovio::Uuid7& ProxyId) {
    return HLODProxies_.erase(ProxyId) > 0;
}

const FVioHLODProxy* FVioDataLayerManager::FindHLODProxy(const ooovio::Uuid7& ProxyId) const {
    auto it = HLODProxies_.find(ProxyId);
    return it != HLODProxies_.end() ? &it->second : nullptr;
}

void FVioDataLayerManager::UpdateHLOD(const FVector& ViewerPos) {
    for (auto& kv : HLODProxies_) {
        FVioHLODProxy& proxy = kv.second;
        const double dist = FVector::Distance(ViewerPos, proxy.CellCenter);
        const bool bShowProxy = (dist > proxy.SwapDistanceCm);
        proxy.bShowingProxy = bShowProxy;

        if (proxy.ProxyActor) {
            SetActorActiveState(proxy.ProxyActor, bShowProxy);
        }
        for (AActor* detail : proxy.DetailActors) {
            if (detail) {
                SetActorActiveState(detail, !bShowProxy);
            }
        }
    }
}

// ============================================================================
// 2. Asset Manager & Async Streaming
// ============================================================================

UVioAssetManager::UVioAssetManager() = default;

UVioAssetManager::~UVioAssetManager() {
    {
        std::lock_guard<std::mutex> lk(QueueMutex_);
        bStopping_ = true;
    }
    QueueCv_.notify_all();
    if (WorkerThread_.joinable()) {
        WorkerThread_.join();
    }
}

void UVioAssetManager::EnsureWorkerStartedLocked() {
    if (!bWorkerStarted_) {
        bWorkerStarted_ = true;
        WorkerThread_ = std::thread([this]() { WorkerLoop(); });
    }
}

void UVioAssetManager::WorkerLoop() {
    while (true) {
        FAsyncRequest req;
        {
            std::unique_lock<std::mutex> lk(QueueMutex_);
            QueueCv_.wait(lk, [this]() { return bStopping_ || !Queue_.empty(); });
            if (bStopping_ && Queue_.empty()) {
                return;
            }
            req = std::move(Queue_.front());
            Queue_.pop();
            ++InFlightCount_;
        }

        if (req.Handle) {
            const auto& ids = req.Handle->AssetIds;
            struct PendingLoad {
                ooovio::Uuid7 AssetId;
                std::function<UObject*()> LoaderFn;
                UObject* Result = nullptr;
            };

            std::vector<PendingLoad> toLoad;
            {
                std::lock_guard<std::mutex> lk(Mutex_);
                toLoad.reserve(ids.size());
                for (const auto& id : ids) {
                    auto it = Assets_.find(id);
                    if (it == Assets_.end()) continue;
                    ++it->second.RefCount;
                    if (!it->second.LoadedObject && it->second.LoaderFn) {
                        toLoad.push_back({id, it->second.LoaderFn, nullptr});
                    }
                }
            }

            if (!toLoad.empty()) {
                ooovio::JobSystem::Get().ParallelFor(toLoad.size(), 1u, [&](size_t begin, size_t end) {
                    for (size_t i = begin; i < end; ++i) {
                        toLoad[i].Result = toLoad[i].LoaderFn();
                    }
                });

                std::lock_guard<std::mutex> lk(Mutex_);
                for (const auto& item : toLoad) {
                    auto it = Assets_.find(item.AssetId);
                    if (it != Assets_.end() && !it->second.LoadedObject) {
                        it->second.LoadedObject = item.Result;
                    }
                }
            }

            req.Handle->bLoaded.store(true, std::memory_order_release);
            if (req.OnComplete) {
                req.OnComplete(req.Handle);
            }
        }

        {
            std::lock_guard<std::mutex> lk(QueueMutex_);
            if (InFlightCount_ > 0) --InFlightCount_;
            if (Queue_.empty() && InFlightCount_ == 0) {
                IdleCv_.notify_all();
            }
        }
    }
}

ooovio::Uuid7 UVioAssetManager::RegisterAsset(const FVioPrimaryAssetId& PrimaryId,
                                              std::function<UObject*()> LoaderFn) {
    FVioPrimaryAssetId copy = PrimaryId;
    if (copy.AssetId.IsNil()) {
        copy.AssetId = ooovio::Uuid7::New();
    }
    const ooovio::Uuid7 id = copy.AssetId;
    std::lock_guard<std::mutex> lk(Mutex_);
    FAssetRecord& rec = Assets_[id];
    rec.PrimaryId = copy;
    rec.LoaderFn = std::move(LoaderFn);
    return id;
}

UObject* UVioAssetManager::LoadAssetSync(const ooovio::Uuid7& AssetId) {
    std::function<UObject*()> loader;
    {
        std::lock_guard<std::mutex> lk(Mutex_);
        auto it = Assets_.find(AssetId);
        if (it == Assets_.end()) return nullptr;
        ++it->second.RefCount;
        if (it->second.LoadedObject) {
            return it->second.LoadedObject;
        }
        loader = it->second.LoaderFn;
    }

    UObject* loaded = loader ? loader() : nullptr;
    {
        std::lock_guard<std::mutex> lk(Mutex_);
        auto it = Assets_.find(AssetId);
        if (it != Assets_.end()) {
            if (!it->second.LoadedObject) {
                it->second.LoadedObject = loaded;
            }
            return it->second.LoadedObject;
        }
    }
    return loaded;
}

UObject* UVioAssetManager::GetLoadedAsset(const ooovio::Uuid7& AssetId) const {
    std::lock_guard<std::mutex> lk(Mutex_);
    auto it = Assets_.find(AssetId);
    return it != Assets_.end() ? it->second.LoadedObject : nullptr;
}

int32 UVioAssetManager::GetAssetRefCount(const ooovio::Uuid7& AssetId) const {
    std::lock_guard<std::mutex> lk(Mutex_);
    auto it = Assets_.find(AssetId);
    return it != Assets_.end() ? it->second.RefCount : 0;
}

bool UVioAssetManager::IsAssetLoaded(const ooovio::Uuid7& AssetId) const {
    std::lock_guard<std::mutex> lk(Mutex_);
    auto it = Assets_.find(AssetId);
    return it != Assets_.end() && it->second.LoadedObject != nullptr;
}

std::shared_ptr<FVioStreamableHandle> UVioAssetManager::LoadBundleAsync(
    const std::vector<ooovio::Uuid7>& AssetIds,
    std::function<void(std::shared_ptr<FVioStreamableHandle>)> OnComplete) {
    auto handle = std::make_shared<FVioStreamableHandle>();
    handle->HandleId = ooovio::Uuid7::New();
    handle->bLoaded.store(false, std::memory_order_relaxed);
    handle->RefCount = 1;
    handle->AssetIds = AssetIds;
    handle->bReleased = false;

    {
        std::lock_guard<std::mutex> lk(Mutex_);
        ActiveHandles_[handle->HandleId] = handle;
    }

    {
        std::lock_guard<std::mutex> lk(QueueMutex_);
        EnsureWorkerStartedLocked();
        Queue_.push({handle, std::move(OnComplete)});
    }
    QueueCv_.notify_one();
    return handle;
}

void UVioAssetManager::ReleaseHandle(std::shared_ptr<FVioStreamableHandle> Handle) {
    if (!Handle) return;
    // Wait if this handle is still mid-flight so refcount release stays exact
    if (!Handle->bLoaded.load(std::memory_order_acquire)) {
        WaitForAllAsyncLoads();
    }

    std::lock_guard<std::mutex> lk(Mutex_);
    if (Handle->bReleased) return;
    if (Handle->RefCount > 0) {
        --Handle->RefCount;
    }
    if (Handle->RefCount <= 0) {
        Handle->bReleased = true;
        for (const auto& assetId : Handle->AssetIds) {
            auto it = Assets_.find(assetId);
            if (it == Assets_.end()) continue;
            if (it->second.RefCount > 0) {
                --it->second.RefCount;
            }
            if (it->second.RefCount <= 0) {
                it->second.RefCount = 0;
                it->second.LoadedObject = nullptr;
            }
        }
        ActiveHandles_.erase(Handle->HandleId);
    }
}

void UVioAssetManager::WaitForAllAsyncLoads() {
    std::unique_lock<std::mutex> lk(QueueMutex_);
    IdleCv_.wait(lk, [this]() { return Queue_.empty() && InFlightCount_ == 0; });
}

// ============================================================================
// 3. Modular Game Feature Plugins
// ============================================================================

ooovio::Uuid7 UVioGameFeatureSubsystem::RegisterFeature(const FVioGameFeatureSpec& Spec) {
    FVioGameFeatureSpec copy = Spec;
    if (copy.FeatureId.IsNil()) {
        copy.FeatureId = ooovio::Uuid7::New();
    }
    const ooovio::Uuid7 id = copy.FeatureId;
    Features_[id] = {std::move(copy), EVioGameFeatureState::Registered};
    return id;
}

bool UVioGameFeatureSubsystem::LoadFeature(const ooovio::Uuid7& FeatureId) {
    auto it = Features_.find(FeatureId);
    if (it == Features_.end()) return false;
    if (it->second.State == EVioGameFeatureState::Registered) {
        it->second.State = EVioGameFeatureState::Loaded;
    }
    return true;
}

bool UVioGameFeatureSubsystem::ActivateFeature(const ooovio::Uuid7& FeatureId, UWorld* World) {
    auto it = Features_.find(FeatureId);
    if (it == Features_.end()) return false;
    FFeatureEntry& entry = it->second;
    if (entry.State == EVioGameFeatureState::Active) {
        return true;
    }
    if (entry.State == EVioGameFeatureState::Registered) {
        entry.State = EVioGameFeatureState::Loaded;
    }
    UWorld* targetWorld = World ? World : GetWorld();
    entry.State = EVioGameFeatureState::Active;
    if (entry.Spec.OnActivate) {
        entry.Spec.OnActivate(targetWorld);
    }
    return true;
}

bool UVioGameFeatureSubsystem::DeactivateFeature(const ooovio::Uuid7& FeatureId, UWorld* World) {
    auto it = Features_.find(FeatureId);
    if (it == Features_.end()) return false;
    FFeatureEntry& entry = it->second;
    if (entry.State != EVioGameFeatureState::Active) {
        return true;
    }
    UWorld* targetWorld = World ? World : GetWorld();
    if (entry.Spec.OnDeactivate) {
        entry.Spec.OnDeactivate(targetWorld);
    }
    entry.State = EVioGameFeatureState::Loaded;
    return true;
}

EVioGameFeatureState UVioGameFeatureSubsystem::GetFeatureState(const ooovio::Uuid7& FeatureId) const {
    auto it = Features_.find(FeatureId);
    return it != Features_.end() ? it->second.State : EVioGameFeatureState::Registered;
}

bool UVioGameFeatureSubsystem::HasFeature(const ooovio::Uuid7& FeatureId) const {
    return Features_.find(FeatureId) != Features_.end();
}

size_t UVioGameFeatureSubsystem::GetActiveFeatureCount() const {
    size_t count = 0;
    for (const auto& kv : Features_) {
        if (kv.second.State == EVioGameFeatureState::Active) {
            ++count;
        }
    }
    return count;
}

// ============================================================================
// 4. Localization
// ============================================================================

std::string UVioLocalizationManager::NormalizeCulture(const FString& CultureCode) {
    std::string s = CultureCode.Std();
    for (char& c : s) {
        if (c == '_') c = '-';
        else c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

ooovio::Uuid7 UVioLocalizationManager::RegisterStringTable(const FString& CultureCode) {
    FStringTable table;
    table.TableId = ooovio::Uuid7::New();
    const std::string norm = NormalizeCulture(CultureCode);
    if (!norm.empty()) {
        table.EntriesByCulture[norm];
    }
    const ooovio::Uuid7 id = table.TableId;
    Tables_.emplace(id, std::move(table));
    return id;
}

bool UVioLocalizationManager::AddEntry(const ooovio::Uuid7& TableId,
                                       const FString& CultureCode,
                                       const ooovio::Uuid7& KeyId,
                                       const FString& LocalizedText) {
    if (KeyId.IsNil()) return false;
    auto it = Tables_.find(TableId);
    if (it == Tables_.end()) return false;
    const std::string norm = NormalizeCulture(CultureCode);
    if (norm.empty()) return false;
    it->second.EntriesByCulture[norm][KeyId] = LocalizedText;
    return true;
}

void UVioLocalizationManager::SetActiveCulture(const FString& CultureCode) {
    ActiveCulture_ = CultureCode;
}

FString UVioLocalizationManager::Resolve(const FVioText& Text) const {
    auto tblIt = Tables_.find(Text.TableId);
    if (tblIt == Tables_.end() || Text.KeyId.IsNil()) {
        return Text.SourceFallback;
    }
    const auto& byCulture = tblIt->second.EntriesByCulture;

    auto tryLookup = [&](const std::string& culture, FString& outVal) -> bool {
        auto cIt = byCulture.find(culture);
        if (cIt == byCulture.end()) return false;
        auto kIt = cIt->second.find(Text.KeyId);
        if (kIt == cIt->second.end()) return false;
        outVal = kIt->second;
        return true;
    };

    FString resolved;
    const std::string active = NormalizeCulture(ActiveCulture_);
    if (!active.empty() && tryLookup(active, resolved)) {
        return resolved;
    }
    const size_t dashPos = active.find('-');
    if (dashPos != std::string::npos) {
        const std::string baseLang = active.substr(0, dashPos);
        if (tryLookup(baseLang, resolved)) {
            return resolved;
        }
    }
    if (active != "en" && tryLookup("en", resolved)) {
        return resolved;
    }
    return Text.SourceFallback;
}

FString UVioLocalizationManager::Format(const FString& Pattern, const std::vector<FString>& Args) {
    const std::string& src = Pattern.Std();
    std::string out;
    out.reserve(src.size() + 32);

    for (size_t i = 0; i < src.size(); ) {
        if (src[i] == '{') {
            if (i + 1 < src.size() && src[i + 1] == '{') {
                out.push_back('{');
                i += 2;
                continue;
            }
            size_t j = i + 1;
            while (j < src.size() && std::isdigit(static_cast<unsigned char>(src[j]))) {
                ++j;
            }
            if (j > i + 1 && j < src.size() && src[j] == '}') {
                const size_t idx = static_cast<size_t>(std::strtoull(src.substr(i + 1, j - (i + 1)).c_str(), nullptr, 10));
                if (idx < Args.size()) {
                    out += Args[idx].Std();
                } else {
                    out.append(src, i, j - i + 1);
                }
                i = j + 1;
                continue;
            }
        } else if (src[i] == '}' && i + 1 < src.size() && src[i + 1] == '}') {
            out.push_back('}');
            i += 2;
            continue;
        }
        out.push_back(src[i]);
        ++i;
    }
    return FString(std::move(out));
}

// ============================================================================
// 5. Compressed Integrity-Verified SaveGame
// ============================================================================

namespace {

constexpr uint8_t kSaveMagic[8] = {'V', 'I', 'O', 'S', 'A', 'V', 'E', '\0'};
constexpr uint32_t kSaveFormatVersion = 1u;
constexpr uint8_t kSaveCodecRaw = 0u;
constexpr uint8_t kSaveCodecZlib = 1u;
constexpr uint8_t kSaveCodecVioLz = 2u;
constexpr size_t kSaveHeaderSize = 64u;

class SaveBinaryWriter {
public:
    std::vector<uint8_t> Buf;

    void WriteU8(uint8_t v) { Buf.push_back(v); }
    void WriteU32(uint32_t v) {
        Buf.push_back(static_cast<uint8_t>(v & 0xFFu));
        Buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
        Buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
        Buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    }
    void WriteI32(int32_t v) { WriteU32(static_cast<uint32_t>(v)); }
    void WriteU64(uint64_t v) {
        WriteU32(static_cast<uint32_t>(v & 0xFFFFFFFFull));
        WriteU32(static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFull));
    }
    void WriteI64(int64_t v) { WriteU64(static_cast<uint64_t>(v)); }
    void WriteFloat(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        WriteU32(bits);
    }
    void WriteDouble(double v) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        WriteU64(bits);
    }
    void WriteBytes(const void* data, size_t len) {
        if (len == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        Buf.insert(Buf.end(), p, p + len);
    }
    void WriteString(const std::string& s) {
        WriteU32(static_cast<uint32_t>(s.size()));
        WriteBytes(s.data(), s.size());
    }
    void WriteVector(const FVector& v) {
        WriteDouble(v.X); WriteDouble(v.Y); WriteDouble(v.Z);
    }
    void WriteRotator(const FRotator& r) {
        WriteDouble(r.Pitch); WriteDouble(r.Yaw); WriteDouble(r.Roll);
    }
    void WriteQuat(const FQuat& q) {
        WriteDouble(q.X); WriteDouble(q.Y); WriteDouble(q.Z); WriteDouble(q.W);
    }
    void WriteTransform(const FTransform& xf) {
        WriteQuat(xf.Rotation);
        WriteVector(xf.Translation);
        WriteVector(xf.Scale3D);
    }
};

class SaveBinaryReader {
public:
    const uint8_t* Data = nullptr;
    size_t Size = 0;
    size_t Pos = 0;

    SaveBinaryReader(const uint8_t* data, size_t size) : Data(data), Size(size) {}

    bool Has(size_t n) const { return Pos <= Size && n <= (Size - Pos); }

    bool ReadU8(uint8_t& v) {
        if (!Has(1)) return false;
        v = Data[Pos++];
        return true;
    }
    bool ReadU32(uint32_t& v) {
        if (!Has(4)) return false;
        v = static_cast<uint32_t>(Data[Pos]) |
            (static_cast<uint32_t>(Data[Pos + 1]) << 8) |
            (static_cast<uint32_t>(Data[Pos + 2]) << 16) |
            (static_cast<uint32_t>(Data[Pos + 3]) << 24);
        Pos += 4;
        return true;
    }
    bool ReadI32(int32_t& v) {
        uint32_t u = 0;
        if (!ReadU32(u)) return false;
        v = static_cast<int32_t>(u);
        return true;
    }
    bool ReadU64(uint64_t& v) {
        uint32_t lo = 0, hi = 0;
        if (!ReadU32(lo) || !ReadU32(hi)) return false;
        v = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
        return true;
    }
    bool ReadI64(int64_t& v) {
        uint64_t u = 0;
        if (!ReadU64(u)) return false;
        v = static_cast<int64_t>(u);
        return true;
    }
    bool ReadFloat(float& v) {
        uint32_t bits = 0;
        if (!ReadU32(bits)) return false;
        std::memcpy(&v, &bits, sizeof(v));
        return true;
    }
    bool ReadDouble(double& v) {
        uint64_t bits = 0;
        if (!ReadU64(bits)) return false;
        std::memcpy(&v, &bits, sizeof(v));
        return true;
    }
    bool ReadString(std::string& out) {
        uint32_t len = 0;
        if (!ReadU32(len) || !Has(len)) return false;
        out.assign(reinterpret_cast<const char*>(Data + Pos), len);
        Pos += len;
        return true;
    }
    bool ReadBytes(std::vector<uint8_t>& out, size_t len) {
        if (!Has(len)) return false;
        out.assign(Data + Pos, Data + Pos + len);
        Pos += len;
        return true;
    }
    bool ReadVector(FVector& v) { return ReadDouble(v.X) && ReadDouble(v.Y) && ReadDouble(v.Z); }
    bool ReadRotator(FRotator& r) { return ReadDouble(r.Pitch) && ReadDouble(r.Yaw) && ReadDouble(r.Roll); }
    bool ReadQuat(FQuat& q) { return ReadDouble(q.X) && ReadDouble(q.Y) && ReadDouble(q.Z) && ReadDouble(q.W); }
    bool ReadTransform(FTransform& xf) {
        return ReadQuat(xf.Rotation) && ReadVector(xf.Translation) && ReadVector(xf.Scale3D);
    }
};

std::string SanitizeSlotName(const std::string& slot) {
    std::string out;
    out.reserve(slot.size());
    for (char c : slot) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc) || c == '_' || c == '-') {
            out.push_back(c);
        }
    }
    return out;
}

bool IsSerializablePropertyType(EPropertyType t) {
    switch (t) {
        case EPropertyType::Bool:
        case EPropertyType::Int32:
        case EPropertyType::Int64:
        case EPropertyType::Float:
        case EPropertyType::Double:
        case EPropertyType::FString:
        case EPropertyType::FName:
        case EPropertyType::FVector:
        case EPropertyType::FRotator:
        case EPropertyType::FQuat:
        case EPropertyType::FTransform:
            return true;
        default:
            return false;
    }
}

void WriteReflectedProperties(SaveBinaryWriter& w, const UVioSaveGame* obj) {
    std::vector<const FProperty*> props;
    for (const UClass* cls = obj->GetClass(); cls != nullptr; cls = cls->SuperClass) {
        for (const FProperty& p : cls->Properties) {
            if (IsSerializablePropertyType(p.Type)) {
                props.push_back(&p);
            }
        }
    }
    w.WriteU32(static_cast<uint32_t>(props.size()));
    for (const FProperty* prop : props) {
        w.WriteString(prop->Name.ToString().Std());
        w.WriteU8(static_cast<uint8_t>(prop->Type));
        const void* ptr = prop->ContainerPtrToValuePtr(obj);
        switch (prop->Type) {
            case EPropertyType::Bool:
                w.WriteU8(*static_cast<const bool*>(ptr) ? 1u : 0u);
                break;
            case EPropertyType::Int32:
                w.WriteI32(*static_cast<const int32*>(ptr));
                break;
            case EPropertyType::Int64:
                w.WriteI64(*static_cast<const int64*>(ptr));
                break;
            case EPropertyType::Float:
                w.WriteFloat(*static_cast<const float*>(ptr));
                break;
            case EPropertyType::Double:
                w.WriteDouble(*static_cast<const double*>(ptr));
                break;
            case EPropertyType::FString:
                w.WriteString(static_cast<const FString*>(ptr)->Std());
                break;
            case EPropertyType::FName:
                w.WriteString(static_cast<const FName*>(ptr)->ToString().Std());
                break;
            case EPropertyType::FVector:
                w.WriteVector(*static_cast<const FVector*>(ptr));
                break;
            case EPropertyType::FRotator:
                w.WriteRotator(*static_cast<const FRotator*>(ptr));
                break;
            case EPropertyType::FQuat:
                w.WriteQuat(*static_cast<const FQuat*>(ptr));
                break;
            case EPropertyType::FTransform:
                w.WriteTransform(*static_cast<const FTransform*>(ptr));
                break;
            default:
                break;
        }
    }
}

bool ReadReflectedProperties(SaveBinaryReader& r, UVioSaveGame* obj) {
    uint32_t propCount = 0;
    if (!r.ReadU32(propCount) || propCount > UVioSaveGameSystem::kMaxSaveEntryCount) return false;
    const UClass* cls = obj->GetClass();

    for (uint32_t i = 0; i < propCount; ++i) {
        std::string nameStr;
        uint8_t typeRaw = 0;
        if (!r.ReadString(nameStr) || !r.ReadU8(typeRaw)) return false;
        const EPropertyType propType = static_cast<EPropertyType>(typeRaw);
        const FProperty* prop = cls ? cls->FindPropertyByName(FName(nameStr.c_str())) : nullptr;
        const bool match = (prop != nullptr && prop->Type == propType);
        void* dst = match ? prop->ContainerPtrToValuePtr(obj) : nullptr;

        switch (propType) {
            case EPropertyType::Bool: {
                uint8_t b = 0;
                if (!r.ReadU8(b)) return false;
                if (dst) *static_cast<bool*>(dst) = (b != 0);
                break;
            }
            case EPropertyType::Int32: {
                int32 v = 0;
                if (!r.ReadI32(v)) return false;
                if (dst) *static_cast<int32*>(dst) = v;
                break;
            }
            case EPropertyType::Int64: {
                int64 v = 0;
                if (!r.ReadI64(v)) return false;
                if (dst) *static_cast<int64*>(dst) = v;
                break;
            }
            case EPropertyType::Float: {
                float v = 0.f;
                if (!r.ReadFloat(v)) return false;
                if (dst) *static_cast<float*>(dst) = v;
                break;
            }
            case EPropertyType::Double: {
                double v = 0.0;
                if (!r.ReadDouble(v)) return false;
                if (dst) *static_cast<double*>(dst) = v;
                break;
            }
            case EPropertyType::FString: {
                std::string s;
                if (!r.ReadString(s)) return false;
                if (dst) *static_cast<FString*>(dst) = FString(std::move(s));
                break;
            }
            case EPropertyType::FName: {
                std::string s;
                if (!r.ReadString(s)) return false;
                if (dst) *static_cast<FName*>(dst) = FName(s.c_str());
                break;
            }
            case EPropertyType::FVector: {
                FVector v;
                if (!r.ReadVector(v)) return false;
                if (dst) *static_cast<FVector*>(dst) = v;
                break;
            }
            case EPropertyType::FRotator: {
                FRotator rot;
                if (!r.ReadRotator(rot)) return false;
                if (dst) *static_cast<FRotator*>(dst) = rot;
                break;
            }
            case EPropertyType::FQuat: {
                FQuat q;
                if (!r.ReadQuat(q)) return false;
                if (dst) *static_cast<FQuat*>(dst) = q;
                break;
            }
            case EPropertyType::FTransform: {
                FTransform xf;
                if (!r.ReadTransform(xf)) return false;
                if (dst) *static_cast<FTransform*>(dst) = xf;
                break;
            }
            default:
                return false;
        }
    }
    return true;
}

std::atomic<uint8_t> g_save_failure_stage{static_cast<uint8_t>(EVioSaveFailureStage::None)};

bool VerifySavedFileOnDisk(const std::string& path,
                           const std::vector<uint8_t>& expectedHeader,
                           const FBlake3Hash& expectedDigest,
                           uint64_t expectedPayloadSize) {
    const uint64_t expectedTotal = static_cast<uint64_t>(kSaveHeaderSize) + expectedPayloadSize;
    std::error_code ec;
    const auto sz = std::filesystem::file_size(std::filesystem::path(path), ec);
    if (ec || sz != expectedTotal || sz > UVioSaveGameSystem::kMaxSaveFileBytes) return false;

    std::ifstream in(std::filesystem::path(path), std::ios::binary);
    if (!in) return false;
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(sz))) return false;
    if (expectedHeader.size() != 32u) return false;
    if (std::memcmp(bytes.data(), expectedHeader.data(), 32u) != 0) return false;
    if (std::memcmp(bytes.data() + 32u, expectedDigest.GetBytes(), 32u) != 0) return false;

    FBlake3 hasher;
    hasher.Update(bytes.data(), 32u);
    if (expectedPayloadSize > 0) {
        hasher.Update(bytes.data() + kSaveHeaderSize, static_cast<size_t>(expectedPayloadSize));
    }
    return hasher.Finalize() == expectedDigest;
}

bool FsyncParentDirectoryBestEffort(const std::string& filePath) {
#ifdef _WIN32
    (void)filePath;
    return true;
#else
    const std::filesystem::path parent = std::filesystem::path(filePath).parent_path();
    const std::string dirStr = parent.empty() ? std::string(".") : parent.string();
    const int dfd = ::open(dirStr.c_str(), O_RDONLY);
    if (dfd < 0) return false;
    const int rc = ::fsync(dfd);
    ::close(dfd);
    return rc == 0;
#endif
}

} // namespace

void UVioSaveGameSystem::SetFailureInjectionStageForTesting(EVioSaveFailureStage Stage) {
    g_save_failure_stage.store(static_cast<uint8_t>(Stage), std::memory_order_release);
}

std::string UVioSaveGameSystem::GetSlotFilePath(const std::string& Directory, const std::string& SlotName) {
    const std::string safeSlot = SanitizeSlotName(SlotName);
    if (safeSlot.empty()) return {};
    std::filesystem::path dir(Directory.empty() ? "." : Directory);
    return (dir / (safeSlot + ".sav")).string();
}

bool UVioSaveGameSystem::SaveGameToSlot(const UVioSaveGame* SaveObj,
                                        const std::string& Directory,
                                        const std::string& SlotName) {
    return SaveGameToSlot(SaveObj, Directory, SlotName, FVioSaveOptions{});
}

bool UVioSaveGameSystem::SaveGameToSlot(const UVioSaveGame* SaveObj,
                                        const std::string& Directory,
                                        const std::string& SlotName,
                                        const FVioSaveOptions& Options) {
    if (!SaveObj) return false;
    const std::string filePath = GetSlotFilePath(Directory, SlotName);
    if (filePath.empty()) return false;

    std::error_code ec;
    if (!Directory.empty()) {
        std::filesystem::create_directories(Directory, ec);
        if (ec) return false;
    }

    // 1. Serialize SaveObj into deterministic binary payload
    SaveBinaryWriter raw;
    raw.WriteString(SaveObj->GetClass() ? SaveObj->GetClass()->ScriptPath.Std() : std::string());
    raw.WriteString(SaveObj->SaveSlotName.IsEmpty() ? SlotName : SaveObj->SaveSlotName.Std());
    raw.WriteI32(SaveObj->UserIndex);

    // Deterministic sorted StringData
    std::map<std::string, std::string> sortedStrings;
    for (const auto& kv : SaveObj->StringData) {
        sortedStrings[kv.first.ToString().Std()] = kv.second.Std();
    }
    raw.WriteU32(static_cast<uint32_t>(sortedStrings.size()));
    for (const auto& kv : sortedStrings) {
        raw.WriteString(kv.first);
        raw.WriteString(kv.second);
    }

    // Deterministic sorted NumberData
    std::map<std::string, double> sortedNumbers;
    for (const auto& kv : SaveObj->NumberData) {
        sortedNumbers[kv.first.ToString().Std()] = kv.second;
    }
    raw.WriteU32(static_cast<uint32_t>(sortedNumbers.size()));
    for (const auto& kv : sortedNumbers) {
        raw.WriteString(kv.first);
        raw.WriteDouble(kv.second);
    }

    // CustomBlob
    raw.WriteU32(static_cast<uint32_t>(SaveObj->CustomBlob.size()));
    if (!SaveObj->CustomBlob.empty()) {
        raw.WriteBytes(SaveObj->CustomBlob.data(), SaveObj->CustomBlob.size());
    }

    // Reflected UClass properties
    WriteReflectedProperties(raw, SaveObj);

    if (raw.Buf.size() > kMaxSaveRawBytes) return false;

    // 2. Compress serialized payload
    uint8_t codec = kSaveCodecRaw;
    std::vector<uint8_t> payload = raw.Buf;
    if (!raw.Buf.empty()) {
        uLongf compBound = compressBound(static_cast<uLong>(raw.Buf.size()));
        std::vector<uint8_t> compressed(compBound);
        if (compress2(compressed.data(), &compBound,
                      raw.Buf.data(), static_cast<uLong>(raw.Buf.size()),
                      Z_DEFAULT_COMPRESSION) == Z_OK &&
            compBound < raw.Buf.size()) {
            compressed.resize(compBound);
            payload = std::move(compressed);
            codec = kSaveCodecZlib;
        }
    }

    if (static_cast<uint64_t>(kSaveHeaderSize) + static_cast<uint64_t>(payload.size()) > kMaxSaveFileBytes) {
        return false;
    }

    // 3. Build 64-byte header + BLAKE3 integrity digest over header[0..32) + payload
    SaveBinaryWriter headerPrefix;
    headerPrefix.WriteBytes(kSaveMagic, sizeof(kSaveMagic));
    headerPrefix.WriteU32(kSaveFormatVersion);
    headerPrefix.WriteU8(codec);
    headerPrefix.WriteU8(0u);
    headerPrefix.WriteU8(0u);
    headerPrefix.WriteU8(0u);
    headerPrefix.WriteU64(static_cast<uint64_t>(raw.Buf.size()));
    headerPrefix.WriteU64(static_cast<uint64_t>(payload.size()));

    FBlake3 hasher;
    hasher.Update(headerPrefix.Buf.data(), headerPrefix.Buf.size());
    if (!payload.empty()) {
        hasher.Update(payload.data(), payload.size());
    }
    const FBlake3Hash digest = hasher.Finalize();

    // 4. Write to sibling temporary file, flush/sync, close, validate, and atomically commit
    const EVioSaveFailureStage inject =
        static_cast<EVioSaveFailureStage>(g_save_failure_stage.load(std::memory_order_acquire));
    const std::string tmpPath = filePath + ".tmp." + ooovio::Uuid7::New().ToString();
    auto cleanupTmp = [&]() {
        std::error_code rm_ec;
        std::filesystem::remove(std::filesystem::path(tmpPath), rm_ec);
    };

#ifdef _WIN32
    const std::wstring wTmp = std::filesystem::path(tmpPath).wstring();
    const std::wstring wDst = std::filesystem::path(filePath).wstring();
    FILE* fp = _wfopen(wTmp.c_str(), L"wb");
#else
    FILE* fp = std::fopen(tmpPath.c_str(), "wb");
#endif
    if (!fp) return false;

    bool writeOk = (std::fwrite(headerPrefix.Buf.data(), 1, headerPrefix.Buf.size(), fp) == headerPrefix.Buf.size());
    if (writeOk && inject == EVioSaveFailureStage::Write) {
        writeOk = false;
    }
    if (writeOk) {
        writeOk = (std::fwrite(digest.GetBytes(), 1, 32u, fp) == 32u);
    }
    if (writeOk && !payload.empty()) {
        writeOk = (std::fwrite(payload.data(), 1, payload.size(), fp) == payload.size());
    }
    if (!writeOk) {
        std::fclose(fp);
        cleanupTmp();
        return false;
    }

    bool syncOk = (std::fflush(fp) == 0);
    if (syncOk && Options.bSyncToDisk) {
#ifdef _WIN32
        syncOk = (_commit(_fileno(fp)) == 0);
#else
        syncOk = (::fsync(fileno(fp)) == 0);
#endif
    }
    if (inject == EVioSaveFailureStage::FlushSync) {
        syncOk = false;
    }
    if (!syncOk) {
        std::fclose(fp);
        cleanupTmp();
        return false;
    }

    const int closeRc = std::fclose(fp);
    fp = nullptr;
    if (closeRc != 0 || inject == EVioSaveFailureStage::Close) {
        cleanupTmp();
        return false;
    }

    if (inject == EVioSaveFailureStage::Validate ||
        !VerifySavedFileOnDisk(tmpPath, headerPrefix.Buf, digest, static_cast<uint64_t>(payload.size()))) {
        cleanupTmp();
        return false;
    }

    if (Options.bKeepBackup && std::filesystem::is_regular_file(std::filesystem::path(filePath), ec)) {
        std::error_code bak_ec;
        std::filesystem::copy_file(std::filesystem::path(filePath),
                                   std::filesystem::path(filePath + ".bak"),
                                   std::filesystem::copy_options::overwrite_existing,
                                   bak_ec);
        if (bak_ec) {
            cleanupTmp();
            return false;
        }
    }

    if (inject == EVioSaveFailureStage::Replace) {
        cleanupTmp();
        return false;
    }

#ifdef _WIN32
    if (!MoveFileExW(wTmp.c_str(), wDst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        cleanupTmp();
        return false;
    }
#else
    if (::rename(tmpPath.c_str(), filePath.c_str()) != 0) {
        cleanupTmp();
        return false;
    }
    if (Options.bSyncToDisk) {
        (void)FsyncParentDirectoryBestEffort(filePath);
    }
#endif
    return true;
}

UVioSaveGame* UVioSaveGameSystem::LoadGameFromSlot(const std::string& Directory,
                                                   const std::string& SlotName,
                                                   UClass* ExpectedClass) {
    const std::string filePath = GetSlotFilePath(Directory, SlotName);
    if (filePath.empty()) return nullptr;

    std::ifstream inFile(filePath, std::ios::binary | std::ios::ate);
    if (!inFile) return nullptr;
    const std::streamsize fileSize = inFile.tellg();
    if (fileSize < static_cast<std::streamsize>(kSaveHeaderSize)) return nullptr;
    const uint64_t fileSizeU64 = static_cast<uint64_t>(fileSize);
    if (fileSizeU64 > kMaxSaveFileBytes) return nullptr;

    std::vector<uint8_t> bytes(static_cast<size_t>(fileSizeU64));
    inFile.seekg(0, std::ios::beg);
    if (!inFile.read(reinterpret_cast<char*>(bytes.data()), fileSize)) {
        return nullptr;
    }

    // 1. Parse and verify magic + header with overflow-safe bounds checks
    if (std::memcmp(bytes.data(), kSaveMagic, sizeof(kSaveMagic)) != 0) {
        return nullptr;
    }
    SaveBinaryReader hdrReader(bytes.data() + sizeof(kSaveMagic), kSaveHeaderSize - sizeof(kSaveMagic));
    uint32_t version = 0;
    uint8_t codec = 0, r0 = 0, r1 = 0, r2 = 0;
    uint64_t rawSize = 0;
    uint64_t compSize = 0;
    if (!hdrReader.ReadU32(version) || version != kSaveFormatVersion) return nullptr;
    if (!hdrReader.ReadU8(codec) || !hdrReader.ReadU8(r0) || !hdrReader.ReadU8(r1) || !hdrReader.ReadU8(r2)) {
        return nullptr;
    }
    if (!hdrReader.ReadU64(rawSize) || !hdrReader.ReadU64(compSize)) return nullptr;
    if (compSize > fileSizeU64 - static_cast<uint64_t>(kSaveHeaderSize)) return nullptr;
    if (static_cast<uint64_t>(kSaveHeaderSize) + compSize != fileSizeU64) return nullptr;
    if (rawSize > kMaxSaveRawBytes) return nullptr;
    if (codec == kSaveCodecRaw && compSize != rawSize) return nullptr;

    // 2. Verify 32-byte BLAKE3 integrity digest BEFORE decompression
    FBlake3Hash storedDigest(bytes.data() + 32);
    FBlake3 hasher;
    hasher.Update(bytes.data(), 32);
    if (compSize > 0) {
        hasher.Update(bytes.data() + kSaveHeaderSize, static_cast<size_t>(compSize));
    }
    const FBlake3Hash computedDigest = hasher.Finalize();
    if (computedDigest != storedDigest) {
        return nullptr;
    }

    // 3. Decompress payload
    std::vector<uint8_t> raw(static_cast<size_t>(rawSize));
    const uint8_t* compData = bytes.data() + kSaveHeaderSize;
    if (codec == kSaveCodecRaw) {
        if (compSize != rawSize) return nullptr;
        if (rawSize > 0) std::memcpy(raw.data(), compData, static_cast<size_t>(rawSize));
    } else if (codec == kSaveCodecZlib) {
        uLongf destLen = static_cast<uLongf>(rawSize);
        if (uncompress(raw.data(), &destLen, compData, static_cast<uLong>(compSize)) != Z_OK ||
            destLen != static_cast<uLongf>(rawSize)) {
            return nullptr;
        }
    } else if (codec == kSaveCodecVioLz) {
        const int64_t decoded = ooovio::VioLzDecompress(compData, static_cast<size_t>(compSize),
                                                        raw.data(), static_cast<size_t>(rawSize));
        if (decoded != static_cast<int64_t>(rawSize)) return nullptr;
    } else {
        return nullptr;
    }

    // 4. Deserialize into target UVioSaveGame (or reflected subclass)
    SaveBinaryReader r(raw.data(), raw.size());
    std::string classPath;
    std::string saveSlotName;
    int32 userIndex = 0;
    if (!r.ReadString(classPath) || !r.ReadString(saveSlotName) || !r.ReadI32(userIndex)) {
        return nullptr;
    }

    UClass* targetClass = ExpectedClass;
    if (!targetClass && !classPath.empty()) {
        UClass* found = ooovio::ClassRegistry::Get().FindClassByPath(classPath);
        if (found && found->IsChildOf(UVioSaveGame::StaticClass())) {
            targetClass = found;
        }
    }
    if (!targetClass) {
        targetClass = UVioSaveGame::StaticClass();
    }

    UVioSaveGame* saveObj = NewObject<UVioSaveGame>(nullptr, targetClass);
    if (!saveObj) return nullptr;

    saveObj->SaveSlotName = FString(saveSlotName);
    saveObj->UserIndex = userIndex;

    uint32_t strCount = 0;
    if (!r.ReadU32(strCount) || strCount > kMaxSaveEntryCount) { delete saveObj; return nullptr; }
    for (uint32_t i = 0; i < strCount; ++i) {
        std::string k, v;
        if (!r.ReadString(k) || !r.ReadString(v)) { delete saveObj; return nullptr; }
        saveObj->StringData.Add(FName(k.c_str()), FString(std::move(v)));
    }

    uint32_t numCount = 0;
    if (!r.ReadU32(numCount) || numCount > kMaxSaveEntryCount) { delete saveObj; return nullptr; }
    for (uint32_t i = 0; i < numCount; ++i) {
        std::string k;
        double v = 0.0;
        if (!r.ReadString(k) || !r.ReadDouble(v)) { delete saveObj; return nullptr; }
        saveObj->NumberData.Add(FName(k.c_str()), v);
    }

    uint32_t blobLen = 0;
    if (!r.ReadU32(blobLen) || !r.ReadBytes(saveObj->CustomBlob, blobLen)) {
        delete saveObj;
        return nullptr;
    }

    if (!ReadReflectedProperties(r, saveObj)) {
        delete saveObj;
        return nullptr;
    }

    return saveObj;
}

bool UVioSaveGameSystem::DoesSaveGameExist(const std::string& Directory, const std::string& SlotName) {
    const std::string filePath = GetSlotFilePath(Directory, SlotName);
    if (filePath.empty()) return false;
    std::error_code ec;
    return std::filesystem::is_regular_file(filePath, ec);
}

bool UVioSaveGameSystem::DeleteGameInSlot(const std::string& Directory, const std::string& SlotName) {
    const std::string filePath = GetSlotFilePath(Directory, SlotName);
    if (filePath.empty()) return false;
    std::error_code ec;
    return std::filesystem::remove(filePath, ec);
}

std::vector<std::string> UVioSaveGameSystem::ListSaveSlots(const std::string& Directory) {
    std::vector<std::string> slots;
    std::error_code ec;
    const std::filesystem::path dir(Directory.empty() ? "." : Directory);
    if (!std::filesystem::is_directory(dir, ec)) return slots;

    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        const auto& p = entry.path();
        if (p.extension() == ".sav") {
            slots.push_back(p.stem().string());
        }
    }
    std::sort(slots.begin(), slots.end());
    return slots;
}

// ============================================================================
// 6. Camera Shakes & Modifiers
// ============================================================================

float UVioCameraModifierStack::SampleOscillator(const FVioOscillator& Osc, float Time) {
    if (Osc.Amplitude == 0.f || Osc.FrequencyHz == 0.f) return 0.f;
    const double angle = 2.0 * PI * static_cast<double>(Osc.FrequencyHz) * static_cast<double>(Time) +
                         static_cast<double>(Osc.PhaseOffset);
    return Osc.Amplitude * static_cast<float>(std::sin(angle));
}

float UVioCameraModifierStack::SamplePerlin1D(float X, uint32_t Seed) {
    auto hashGrad = [Seed](int32_t ix) -> float {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(ix)) ^
                     (static_cast<uint64_t>(Seed) * 0x9E3779B97F4A7C15ull);
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
        h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
        h ^= (h >> 31);
        return (h & 1ull) ? 1.f : -1.f;
    };

    const int32_t x0 = static_cast<int32_t>(std::floor(X));
    const int32_t x1 = x0 + 1;
    const float fx = X - static_cast<float>(x0);
    const float u = fx * fx * fx * (fx * (fx * 6.f - 15.f) + 10.f);
    const float d0 = hashGrad(x0) * fx;
    const float d1 = hashGrad(x1) * (fx - 1.f);
    return FMath::Lerp(d0, d1, u) * 2.f;
}

float UVioCameraModifierStack::ComputeShakeEnvelope(const FActiveShake& Active) {
    if (!Active.Shake) return 0.f;
    const UCameraShakeBase* s = Active.Shake;
    float env = 1.f;

    if (s->BlendInTime > 0.f && Active.Elapsed < s->BlendInTime) {
        env *= FMath::Clamp(Active.Elapsed / s->BlendInTime, 0.f, 1.f);
    }
    if (s->Duration > 0.f && s->BlendOutTime > 0.f) {
        const float remaining = s->Duration - Active.Elapsed;
        if (remaining < s->BlendOutTime) {
            env *= FMath::Clamp(remaining / s->BlendOutTime, 0.f, 1.f);
        }
    }
    if (Active.bStopping && Active.StopBlendOut > 0.f) {
        const float stopAlpha = 1.f - FMath::Clamp(Active.StopElapsed / Active.StopBlendOut, 0.f, 1.f);
        env *= stopAlpha;
    }
    return FMath::Clamp(env, 0.f, 1.f);
}

ooovio::Uuid7 UVioCameraModifierStack::StartCameraShake(UCameraShakeBase* Shake, float Scale) {
    if (!Shake || Scale <= 0.f) return ooovio::Uuid7::Nil();
    FActiveShake inst;
    inst.InstanceId = ooovio::Uuid7::New();
    inst.Shake = Shake;
    inst.InstanceScale = Scale;
    inst.Elapsed = 0.f;
    inst.Seed = static_cast<uint32_t>(inst.InstanceId.Hash() & 0xFFFFFFFFull);
    const ooovio::Uuid7 id = inst.InstanceId;
    ActiveShakes_.push_back(inst);
    return id;
}

bool UVioCameraModifierStack::StopCameraShake(const ooovio::Uuid7& ShakeInstanceId, bool bImmediate) {
    for (auto it = ActiveShakes_.begin(); it != ActiveShakes_.end(); ++it) {
        if (it->InstanceId == ShakeInstanceId) {
            if (bImmediate || !it->Shake || it->Shake->BlendOutTime <= 0.f) {
                ActiveShakes_.erase(it);
            } else {
                it->bStopping = true;
                it->StopElapsed = 0.f;
                it->StopBlendOut = it->Shake->BlendOutTime;
            }
            return true;
        }
    }
    return false;
}

void UVioCameraModifierStack::StopAllCameraShakes(bool bImmediate) {
    if (bImmediate) {
        ActiveShakes_.clear();
        return;
    }
    for (auto& s : ActiveShakes_) {
        if (!s.bStopping) {
            s.bStopping = true;
            s.StopElapsed = 0.f;
            s.StopBlendOut = (s.Shake && s.Shake->BlendOutTime > 0.f) ? s.Shake->BlendOutTime : 0.f;
        }
    }
    ActiveShakes_.erase(std::remove_if(ActiveShakes_.begin(), ActiveShakes_.end(), [](const FActiveShake& s) {
        return s.StopBlendOut <= 0.f;
    }), ActiveShakes_.end());
}

void UVioCameraModifierStack::AddTrauma(float Amount) {
    if (Amount <= 0.f) return;
    Trauma_ = FMath::Clamp(Trauma_ + Amount, 0.f, 1.f);
}

void UVioCameraModifierStack::StartCameraFade(float FromAlpha,
                                              float ToAlpha,
                                              float Duration,
                                              FLinearColor Color,
                                              bool bHoldWhenFinished) {
    Fade_.bActive = true;
    Fade_.FromAlpha = FMath::Clamp(FromAlpha, 0.f, 1.f);
    Fade_.ToAlpha = FMath::Clamp(ToAlpha, 0.f, 1.f);
    Fade_.Duration = std::max(0.f, Duration);
    Fade_.Elapsed = 0.f;
    Fade_.Color = Color;
    Fade_.bHoldWhenFinished = bHoldWhenFinished;
    Fade_.CurrentAlpha = (Fade_.Duration <= 0.f) ? Fade_.ToAlpha : Fade_.FromAlpha;
    if (Fade_.Duration <= 0.f && !Fade_.bHoldWhenFinished) {
        Fade_.bActive = false;
        Fade_.CurrentAlpha = 0.f;
    }
}

void UVioCameraModifierStack::StopCameraFade() {
    Fade_.bActive = false;
    Fade_.CurrentAlpha = 0.f;
}

void UVioCameraModifierStack::Tick(float Dt) {
    if (Dt < 0.f) return;

    // 1. Advance active shakes and prune finished ones
    for (auto& s : ActiveShakes_) {
        s.Elapsed += Dt;
        if (s.bStopping) {
            s.StopElapsed += Dt;
        }
    }
    ActiveShakes_.erase(std::remove_if(ActiveShakes_.begin(), ActiveShakes_.end(), [](const FActiveShake& s) {
        if (!s.Shake) return true;
        if (s.Shake->Duration > 0.f && s.Elapsed >= s.Shake->Duration) return true;
        if (s.bStopping && s.StopElapsed >= s.StopBlendOut) return true;
        return false;
    }), ActiveShakes_.end());

    // 2. Decay trauma
    if (Trauma_ > 0.f) {
        TraumaTime_ += Dt;
        Trauma_ = std::max(0.f, Trauma_ - TraumaDecayPerSec * Dt);
    }

    // 3. Advance fade
    if (Fade_.bActive) {
        if (Fade_.Duration <= 0.f) {
            Fade_.CurrentAlpha = Fade_.ToAlpha;
            if (!Fade_.bHoldWhenFinished) {
                Fade_.bActive = false;
                Fade_.CurrentAlpha = 0.f;
            }
        } else {
            Fade_.Elapsed += Dt;
            const float t = FMath::Clamp(Fade_.Elapsed / Fade_.Duration, 0.f, 1.f);
            Fade_.CurrentAlpha = FMath::Lerp(Fade_.FromAlpha, Fade_.ToAlpha, t);
            if (Fade_.Elapsed >= Fade_.Duration) {
                if (Fade_.bHoldWhenFinished) {
                    Fade_.CurrentAlpha = Fade_.ToAlpha;
                } else {
                    Fade_.bActive = false;
                    Fade_.CurrentAlpha = 0.f;
                }
            }
        }
    }
}

FVioCameraModifierResult UVioCameraModifierStack::Evaluate() const {
    FVioCameraModifierResult out;

    for (const auto& active : ActiveShakes_) {
        const UCameraShakeBase* s = active.Shake;
        if (!s) continue;
        const float weight = ComputeShakeEnvelope(active) * s->Scale * active.InstanceScale;
        if (weight <= 0.f) continue;

        const float t = active.Elapsed;
        double lx = static_cast<double>(SampleOscillator(s->LocOsc[0], t));
        double ly = static_cast<double>(SampleOscillator(s->LocOsc[1], t));
        double lz = static_cast<double>(SampleOscillator(s->LocOsc[2], t));

        double rp = static_cast<double>(SampleOscillator(s->RotOsc[0], t));
        double ry = static_cast<double>(SampleOscillator(s->RotOsc[1], t));
        double rr = static_cast<double>(SampleOscillator(s->RotOsc[2], t));

        float fov = SampleOscillator(s->FovOsc, t);

        if (s->PerlinStrength > 0.f) {
            const float p = s->PerlinStrength;
            const float pt = t * 12.f;
            lx += static_cast<double>(SamplePerlin1D(pt, active.Seed + 11u) * p);
            ly += static_cast<double>(SamplePerlin1D(pt, active.Seed + 23u) * p);
            lz += static_cast<double>(SamplePerlin1D(pt, active.Seed + 37u) * p);
            rp += static_cast<double>(SamplePerlin1D(pt, active.Seed + 53u) * p);
            ry += static_cast<double>(SamplePerlin1D(pt, active.Seed + 71u) * p);
            rr += static_cast<double>(SamplePerlin1D(pt, active.Seed + 97u) * p);
        }

        out.LocationOffset += FVector(lx, ly, lz) * static_cast<double>(weight);
        out.RotationOffset = out.RotationOffset + FRotator(rp, ry, rr) * static_cast<double>(weight);
        out.FovOffset += fov * weight;
    }

    if (Trauma_ > 0.f) {
        const double shake = static_cast<double>(Trauma_ * Trauma_);
        const float pt = TraumaTime_ * 18.f + 0.37f;
        out.LocationOffset.X += TraumaMaxLocationOffset.X * shake * static_cast<double>(SamplePerlin1D(pt, 0x1111u));
        out.LocationOffset.Y += TraumaMaxLocationOffset.Y * shake * static_cast<double>(SamplePerlin1D(pt, 0x2222u));
        out.LocationOffset.Z += TraumaMaxLocationOffset.Z * shake * static_cast<double>(SamplePerlin1D(pt, 0x3333u));
        out.RotationOffset.Pitch += TraumaMaxRotationOffset.Pitch * shake * static_cast<double>(SamplePerlin1D(pt, 0x4444u));
        out.RotationOffset.Yaw   += TraumaMaxRotationOffset.Yaw   * shake * static_cast<double>(SamplePerlin1D(pt, 0x5555u));
        out.RotationOffset.Roll  += TraumaMaxRotationOffset.Roll  * shake * static_cast<double>(SamplePerlin1D(pt, 0x6666u));
    }

    out.FadeAlpha = Fade_.CurrentAlpha;
    out.FadeColor = Fade_.Color;
    return out;
}
