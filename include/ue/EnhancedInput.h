#pragma once

#include "CoreMinimal.h"
#include "InputCoreTypes.h"
#include "Delegates/Delegate.h"
#include "Subsystems/Subsystem.h"
#include "GameFramework/PlayerController.h"

#include <functional>
#include <unordered_map>

enum class EInputActionValueType : uint8 {
    Boolean = 0,
    Axis1D  = 1,
    Axis2D  = 2,
    Axis3D  = 3
};

enum class ETriggerEvent : uint8 {
    None      = 0,
    Triggered = 1,
    Started   = 2,
    Ongoing   = 3,
    Canceled  = 4,
    Completed = 5
};

enum class EInputTriggerType : uint8 {
    Down = 0,
    Pressed,
    Released,
    Hold,
    ChordedAction
};

enum class EInputModifierType : uint8 {
    None = 0,
    Negate,
    SwizzleYXZ,
    Scalar,
    DeadZone,
    RadialDeadZone
};

struct FInputActionValue {
    FVector Value = FVector::ZeroVector;
    EInputActionValueType ValueType = EInputActionValueType::Boolean;

    FInputActionValue() = default;
    explicit FInputActionValue(bool bIn) : Value(bIn ? 1.0 : 0.0, 0.0, 0.0), ValueType(EInputActionValueType::Boolean) {}
    explicit FInputActionValue(double Axis1D) : Value(Axis1D, 0.0, 0.0), ValueType(EInputActionValueType::Axis1D) {}
    explicit FInputActionValue(const FVector2D& V) : Value(V.X, V.Y, 0.0), ValueType(EInputActionValueType::Axis2D) {}
    explicit FInputActionValue(const FVector& V) : Value(V), ValueType(EInputActionValueType::Axis3D) {}

    template <typename T> T Get() const;
    bool IsNonZero(double Tol = 1e-4) const { return Value.SizeSquared() > Tol * Tol; }
};

template <> inline bool FInputActionValue::Get<bool>() const { return std::fabs(Value.X) > 0.5; }
template <> inline float FInputActionValue::Get<float>() const { return static_cast<float>(Value.X); }
template <> inline double FInputActionValue::Get<double>() const { return Value.X; }
template <> inline FVector2D FInputActionValue::Get<FVector2D>() const { return FVector2D(Value.X, Value.Y); }
template <> inline FVector FInputActionValue::Get<FVector>() const { return Value; }

struct FInputModifierSpec {
    EInputModifierType Type = EInputModifierType::None;
    FVector Scale = FVector::OneVector;
    double DeadZoneLower = 0.2;
    double DeadZoneUpper = 1.0;
};

struct FInputTriggerSpec {
    EInputTriggerType Type = EInputTriggerType::Down;
    float HoldTimeThreshold = 0.5f;
    FKey ChordKey;
};

class UInputAction : public UObject {
    OOOVIO_DECLARE_CLASS(UInputAction, UObject, EnhancedInput)
public:
    EInputActionValueType ValueType = EInputActionValueType::Boolean;
};

struct FEnhancedActionKeyMapping {
    UInputAction* Action = nullptr;
    FKey Key;
    TArray<FInputModifierSpec> Modifiers;
    TArray<FInputTriggerSpec> Triggers;
};

class UInputMappingContext : public UObject {
    OOOVIO_DECLARE_CLASS(UInputMappingContext, UObject, EnhancedInput)
public:
    TArray<FEnhancedActionKeyMapping> Mappings;

    FEnhancedActionKeyMapping& MapKey(UInputAction* Action, FKey ToKey) {
        FEnhancedActionKeyMapping m;
        m.Action = Action;
        m.Key = ToKey;
        int32 idx = Mappings.Add(std::move(m));
        return Mappings[idx];
    }
};

struct FInputActionInstance {
    const UInputAction* SourceAction = nullptr;
    ETriggerEvent TriggerEvent = ETriggerEvent::None;
    FInputActionValue Value;
    float ElapsedProcessedTime = 0.0f;
    float ElapsedTriggeredTime = 0.0f;

    FInputActionInstance() = default;
    explicit FInputActionInstance(const UInputAction* InSourceAction,
                                  const FInputActionValue& InValue = FInputActionValue(),
                                  ETriggerEvent InTriggerEvent = ETriggerEvent::Triggered)
        : SourceAction(InSourceAction), TriggerEvent(InTriggerEvent), Value(InValue) {}

    const UInputAction* GetSourceAction() const { return SourceAction; }
    ETriggerEvent GetTriggerEvent() const { return TriggerEvent; }
    const FInputActionValue& GetValue() const { return Value; }
    float GetElapsedTime() const { return ElapsedProcessedTime; }
    float GetTriggeredTime() const { return ElapsedTriggeredTime; }
};

class UEnhancedInputComponent : public UInputComponent {
    OOOVIO_DECLARE_CLASS(UEnhancedInputComponent, UInputComponent, EnhancedInput)
public:
    struct ActionBinding {
        ooovio::Uuid7 ActionId;
        ETriggerEvent TriggerEvent = ETriggerEvent::Triggered;
        std::function<void(const FInputActionValue&)> Callback;
    };

    TArray<ActionBinding> Bindings;

    void BindAction(const UInputAction* Action, ETriggerEvent TriggerEvent,
                    std::function<void(const FInputActionValue&)> Callback) {
        if (!Action || !Callback) return;
        Bindings.Add({Action->GetObjectId(), TriggerEvent, std::move(Callback)});
    }

    template <typename UserClass, typename FuncClass, typename... ParamTypes, typename... VarTypes,
              typename = std::enable_if_t<std::is_base_of_v<FuncClass, UserClass>>>
    void BindAction(const UInputAction* Action, ETriggerEvent TriggerEvent, UserClass* Object,
                    void (FuncClass::*Func)(ParamTypes...), VarTypes&&... Vars) {
        if (!Action || !Object || !Func) return;
        auto tup = std::make_tuple(std::forward<VarTypes>(Vars)...);
        Bindings.Add({Action->GetObjectId(), TriggerEvent,
                      [Action, TriggerEvent, Object, Func, tup = std::move(tup)](const FInputActionValue& Val) {
                          if constexpr (sizeof...(ParamTypes) == sizeof...(VarTypes)) {
                              std::apply([&](const auto&... a) { (Object->*Func)(a...); }, tup);
                          } else if constexpr (sizeof...(ParamTypes) == sizeof...(VarTypes) + 1) {
                              using FirstP = std::decay_t<std::tuple_element_t<0, std::tuple<ParamTypes...>>>;
                              if constexpr (std::is_same_v<FirstP, FInputActionValue>) {
                                  std::apply([&](const auto&... a) { (Object->*Func)(Val, a...); }, tup);
                              } else if constexpr (std::is_same_v<FirstP, FInputActionInstance>) {
                                  FInputActionInstance Inst(Action, Val, TriggerEvent);
                                  std::apply([&](const auto&... a) { (Object->*Func)(Inst, a...); }, tup);
                              }
                          }
                      }});
    }
};

class UEnhancedInputLocalPlayerSubsystem : public UWorldSubsystem {
    OOOVIO_DECLARE_CLASS(UEnhancedInputLocalPlayerSubsystem, UWorldSubsystem, EnhancedInput)
public:
    struct ContextEntry {
        UInputMappingContext* Context = nullptr;
        int32 Priority = 0;
    };
    struct ActionState {
        bool bWasActive = false;
        float HoldElapsed = 0.f;
    };

    TArray<ContextEntry> ActiveContexts;
    std::unordered_map<ooovio::Uuid7, ActionState> States;

    void AddMappingContext(UInputMappingContext* Context, int32 Priority = 0);
    void RemoveMappingContext(UInputMappingContext* Context);
    void ClearAllMappings();

    void ProcessPlayerInput(APlayerController* PC, UEnhancedInputComponent* InputComp, float DeltaSeconds);
};
