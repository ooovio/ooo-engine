#pragma once

#include "CoreMinimal.h"
#include "GameFramework/PlayerController.h"
#include "ooovio/vio_ui.h"
#include "ooovio/rhi.h"

#include <string>
#include <unordered_map>
#include <vector>

struct FGeometry;
class UPanelSlot;
class UPanelWidget;
namespace ooovio { struct FVioBlueprintAsset; }

struct FVioWidgetBinding {
    enum class EKind : uint8 {
        ProgressBarPercent = 0,
        TextBlockText = 1,
        Visibility = 2
    };
    ooovio::Uuid7 BindingId;
    EKind Kind = EKind::ProgressBarPercent;
    std::string TargetWidgetName;
    std::function<float()> EvalFloat;
    std::function<FString()> EvalText;
    std::function<EWidgetVisibility()> EvalVisibility;
};

struct FVioBlueprintWidgetDelegateBinding {
    ooovio::Uuid7 BindingId;
    ooovio::Uuid7 TargetWidgetId;
    std::string PropertyName; // "Percent", "Text", "Visibility", "ColorAndOpacity"
    std::string FunctionName; // Blueprint VM function (e.g., "GetPercent_0", "GetText_0")
};

class UUserWidget : public UObject {
    OOOVIO_DECLARE_CLASS(UUserWidget, UObject, VioUI)
public:
    ooovio::Uuid7 ViewportEntryId;
    std::shared_ptr<FVioWidget> RootWidget;
    std::unordered_map<ooovio::Uuid7, std::shared_ptr<FVioWidget>> WidgetsById;
    std::unordered_map<std::string, ooovio::Uuid7> WidgetNameToId;
    std::shared_ptr<ooovio::FVioBlueprintAsset> BlueprintAsset;
    std::unordered_map<std::string, std::string> WidgetEventBindings;
    std::vector<FVioWidgetBinding> ReactiveBindings;
    std::vector<FVioBlueprintWidgetDelegateBinding> BlueprintDelegateBindings;
    std::vector<FVioUMGSequencePlayer> ActiveAnimations;
    bool bAutoAttributeBindingsInitialized = false;
    bool bBlueprintDelegatesRegistered = false;
    APlayerController* OwningPlayer = nullptr;
    UPanelSlot* Slot = nullptr;
    UPanelWidget* ParentWidget = nullptr;
    int32 ZOrder = 0;
    bool bIsInViewport = false;
    bool bConstructed = false;

    UUserWidget() = default;
    virtual ~UUserWidget() override;

    void SetRootWidget(std::shared_ptr<FVioWidget> InRoot) { RootWidget = std::move(InRoot); }
    std::shared_ptr<FVioWidget> GetRootWidget() const { return RootWidget; }
    ooovio::Uuid7 RegisterNamedWidget(const std::string& Name, std::shared_ptr<FVioWidget> Widget) {
        if (!Widget) return ooovio::Uuid7::Nil();
        if (Widget->WidgetId.IsNil()) Widget->WidgetId = ooovio::Uuid7::New();
        if (!Name.empty()) Widget->WidgetName = Name;
        const ooovio::Uuid7 id = Widget->WidgetId;
        WidgetsById[id] = std::move(Widget);
        if (!Name.empty()) WidgetNameToId[Name] = id;
        return id;
    }
    std::shared_ptr<FVioWidget> FindWidgetById(const ooovio::Uuid7& Id) const {
        auto it = WidgetsById.find(Id);
        return it != WidgetsById.end() ? it->second : nullptr;
    }
    std::shared_ptr<FVioWidget> FindWidgetByName(const std::string& Name) const {
        auto nit = WidgetNameToId.find(Name);
        if (nit == WidgetNameToId.end()) return nullptr;
        return FindWidgetById(nit->second);
    }

    // Reactive data bindings (evaluated automatically on NativeTick / AddToViewport)
    ooovio::Uuid7 BindProgressBar(const std::string& WidgetName, std::function<float()> EvalPercent);
    ooovio::Uuid7 BindTextBlock(const std::string& WidgetName, std::function<FString()> EvalText);
    ooovio::Uuid7 BindVisibility(const std::string& WidgetName, std::function<EWidgetVisibility()> EvalVis);
    bool UnbindWidgetBinding(const ooovio::Uuid7& BindingId);
    void EvaluateBindings();
    void AutoBindGameplayAttributes();
    void RegisterBlueprintDelegateBindings();
    ooovio::Uuid7 BindBlueprintDelegate(const ooovio::Uuid7& TargetWidgetId,
                                        const std::string& PropertyName,
                                        const std::string& FunctionName);

    ooovio::Uuid7 PlayAnimation(std::shared_ptr<FVioWidgetAnimation> Animation,
                                float StartAtTime = 0.0f,
                                int32 NumLoopsToPlay = 1,
                                float PlaybackSpeed = 1.0f);
    void StopAnimation(const ooovio::Uuid7& PlayerId);
    void TickAnimations(float DeltaSeconds);

    APlayerController* GetOwningPlayer() const { return OwningPlayer; }
    APlayerController* GetOwningPlayerController() const { return OwningPlayer; }
    APawn* GetOwningPlayerPawn() const { return OwningPlayer ? OwningPlayer->GetPawn() : nullptr; }
    UPanelWidget* GetParent() const { return ParentWidget; }
    bool IsInViewport() const { return bIsInViewport; }
    int32 GetZOrder() const { return ZOrder; }

    void AddToViewport(int32 InZOrder = 0);
    virtual void RemoveFromParent();
    virtual void ReleaseSlateResources(bool bReleaseChildren) { (void)bReleaseChildren; }

    virtual void NativeConstruct() {}
    virtual void NativeDestruct() {}
    virtual void NativeTick(float DeltaTime) { (void)DeltaTime; EvaluateBindings(); }
    virtual void NativeTick(const FGeometry& MyGeometry, float InDeltaTime) {
        (void)MyGeometry;
        NativeTick(InDeltaTime);
    }

    template <typename T> friend T* CreateWidget(APlayerController* OwningPlayer);
    template <typename T> friend T* CreateWidget(UWorld* World);
    void ConstructWidgetInternal() { bConstructed = true; NativeConstruct(); }
};

template <typename T>
T* CreateWidget(APlayerController* OwningPlayer) {
    T* Widget = NewObject<T>(OwningPlayer);
    Widget->OwningPlayer = OwningPlayer;
    Widget->bConstructed = true;
    Widget->NativeConstruct();
    return Widget;
}

template <typename T>
T* CreateWidget(UWorld* World) {
    APlayerController* PC = World ? World->GetFirstPlayerController() : nullptr;
    T* Widget = NewObject<T>(World);
    Widget->OwningPlayer = PC;
    Widget->bConstructed = true;
    Widget->NativeConstruct();
    return Widget;
}

namespace ooovio {

// Pre-upload any UTexture2D assets referenced by active viewport FVioImage widgets
void PrepareUIViewportTextures(const std::function<Uuid7(class UTexture2D*)>& upload_fn);

// Layout, hit-test against player controller mouse state, and emit GPU HUD quads
void EmitUIViewportQuads(int width, int height, APlayerController* pc, std::vector<GpuHudQuad>& out_quads);

// Tick all active viewport UUserWidgets (and nested child UUserWidgets)
void TickUIWidgets(float delta_seconds);

// Register/unregister child UUserWidgets attached to UPanelWidgets (e.g., MainCanvasPanel)
void RegisterChildUserWidget(UUserWidget* widget);
void UnregisterChildUserWidget(UUserWidget* widget);

// Update active viewport projection matrix for accurate UGameplayStatics::ProjectWorldToScreen
void SetActiveViewportProjection(const GpuMat4& view_proj, int width, int height);
bool ProjectWorldPointToViewport(const APlayerController* pc,
                                 const FVector& world_pos,
                                 FVector2D& out_screen);

// Remove all widgets from the global VioUI viewport registry (useful in tests / world teardown)
void ClearUIViewport();

// Programmatically click a live viewport widget by registered name or screen coordinates (x, y).
bool ClickUIViewportWidget(const std::string& widget_name,
                           float x,
                           float y,
                           int viewport_w,
                           int viewport_h,
                           std::string* out_clicked_name = nullptr);

struct FViewportWidgetSummary {
    Uuid7 widget_id;
    std::string class_name;
    int32 z_order = 0;
    size_t named_widget_count = 0;
    std::vector<std::pair<std::string, float>> progress_bars;
    std::vector<std::pair<std::string, std::string>> text_blocks;
};

// Enumerate all active viewport widgets, progress bar percents, and text blocks
std::vector<FViewportWidgetSummary> GetUIViewportWidgetsSummary();

} // namespace ooovio
