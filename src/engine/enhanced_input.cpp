#include "EnhancedInput.h"
#include <algorithm>
#include <cmath>

void UEnhancedInputLocalPlayerSubsystem::AddMappingContext(UInputMappingContext* Context, int32 Priority) {
    if (!Context) return;
    RemoveMappingContext(Context);
    ActiveContexts.Add({Context, Priority});
    ActiveContexts.Sort([](const ContextEntry& A, const ContextEntry& B) { return A.Priority > B.Priority; });
}

void UEnhancedInputLocalPlayerSubsystem::RemoveMappingContext(UInputMappingContext* Context) {
    for (int32 i = ActiveContexts.Num() - 1; i >= 0; --i) {
        if (ActiveContexts[i].Context == Context) ActiveContexts.RemoveAt(i);
    }
}

void UEnhancedInputLocalPlayerSubsystem::ClearAllMappings() {
    ActiveContexts.Empty();
    States.clear();
}

static FVector ApplyModifiers(FVector Val, const TArray<FInputModifierSpec>& Mods) {
    for (const auto& m : Mods) {
        switch (m.Type) {
            case EInputModifierType::Negate:
                Val = -Val;
                break;
            case EInputModifierType::SwizzleYXZ:
                Val = FVector(Val.Y, Val.X, Val.Z);
                break;
            case EInputModifierType::Scalar:
                Val = Val * m.Scale;
                break;
            case EInputModifierType::DeadZone:
                if (Val.Size() < m.DeadZoneLower) Val = FVector::ZeroVector;
                break;
            case EInputModifierType::RadialDeadZone: {
                const double mag = Val.Size();
                const double lo = std::max(0.0, m.DeadZoneLower);
                const double hi = std::max(lo + 1e-4, m.DeadZoneUpper);
                if (mag <= lo) {
                    Val = FVector::ZeroVector;
                } else {
                    const double remapped = FMath::Clamp((mag - lo) / (hi - lo), 0.0, 1.0);
                    Val = (Val / mag) * remapped;
                }
                break;
            }
            case EInputModifierType::None:
            default:
                break;
        }
    }
    return Val;
}

void UEnhancedInputLocalPlayerSubsystem::ProcessPlayerInput(
    APlayerController* PC, UEnhancedInputComponent* InputComp, float DeltaSeconds) {
    if (!PC || !InputComp) return;

    struct EvalAction {
        UInputAction* Action = nullptr;
        FVector RawSum = FVector::ZeroVector;
        bool bAnyDown = false;
        bool bAnyJustPressed = false;
        bool bAnyJustReleased = false;
        EInputTriggerType TriggerType = EInputTriggerType::Down;
        float HoldThresh = 0.5f;
        FKey ChordKey;
    };

    std::unordered_map<ooovio::Uuid7, EvalAction> evaluated;
    for (const auto& ce : ActiveContexts) {
        if (!ce.Context) continue;
        for (const auto& map : ce.Context->Mappings) {
            if (!map.Action) continue;
            auto& ev = evaluated[map.Action->GetObjectId()];
            ev.Action = map.Action;
            if (!map.Triggers.IsEmpty()) {
                ev.TriggerType = map.Triggers[0].Type;
                ev.HoldThresh = map.Triggers[0].HoldTimeThreshold;
                ev.ChordKey = map.Triggers[0].ChordKey;
            }
            const std::string kname = map.Key.GetFName().ToString().Std();
            FVector raw_in = FVector::ZeroVector;
            bool down = false;
            bool pressed = false;
            bool released = false;
            if (kname == "Mouse2D") {
                float mdx = 0.f, mdy = 0.f;
                PC->GetInputMouseDelta(mdx, mdy);
                if (std::fabs(mdx) > 1e-4f || std::fabs(mdy) > 1e-4f) {
                    raw_in = FVector(static_cast<double>(mdx), static_cast<double>(mdy), 0.0);
                    down = true;
                }
            } else if (kname == "MouseX") {
                float mdx = 0.f, mdy = 0.f;
                PC->GetInputMouseDelta(mdx, mdy);
                if (std::fabs(mdx) > 1e-4f) { raw_in = FVector(static_cast<double>(mdx), 0.0, 0.0); down = true; }
            } else if (kname == "MouseY") {
                float mdx = 0.f, mdy = 0.f;
                PC->GetInputMouseDelta(mdx, mdy);
                if (std::fabs(mdy) > 1e-4f) { raw_in = FVector(static_cast<double>(mdy), 0.0, 0.0); down = true; }
            } else {
                float analog = PC->GetInputAnalogKeyState(map.Key);
                down = PC->IsInputKeyDown(map.Key) || std::fabs(analog) > 1e-4f;
                pressed = PC->WasInputKeyJustPressed(map.Key);
                released = PC->WasInputKeyJustReleased(map.Key);
                raw_in = FVector(static_cast<double>(analog), 0.0, 0.0);
            }
            if (down) {
                FVector contrib = ApplyModifiers(raw_in, map.Modifiers);
                if (contrib.SizeSquared() > 1e-8) {
                    ev.bAnyDown = true;
                    ev.RawSum += contrib;
                }
            }
            if (pressed) ev.bAnyJustPressed = true;
            if (released) ev.bAnyJustReleased = true;
        }
    }

    for (auto& [aid, ev] : evaluated) {
        auto& st = States[aid];
        FInputActionValue val;
        val.Value = ev.RawSum;
        val.ValueType = ev.Action ? ev.Action->ValueType : EInputActionValueType::Boolean;

        TArray<ETriggerEvent> events;
        switch (ev.TriggerType) {
            case EInputTriggerType::ChordedAction: {
                bool chord_ok = !ev.ChordKey.IsValid() || PC->IsInputKeyDown(ev.ChordKey);
                if (ev.bAnyDown && chord_ok) {
                    if (!st.bWasActive) events.Add(ETriggerEvent::Started);
                    events.Add(ETriggerEvent::Triggered);
                } else if (st.bWasActive) {
                    events.Add(ETriggerEvent::Completed);
                }
                ev.bAnyDown = ev.bAnyDown && chord_ok;
                break;
            }
            case EInputTriggerType::Pressed:
                if (ev.bAnyJustPressed) {
                    events.Add(ETriggerEvent::Started);
                    events.Add(ETriggerEvent::Triggered);
                }
                break;
            case EInputTriggerType::Released:
                if (ev.bAnyJustReleased) {
                    events.Add(ETriggerEvent::Triggered);
                    events.Add(ETriggerEvent::Completed);
                }
                break;
            case EInputTriggerType::Hold:
                if (ev.bAnyDown) {
                    if (!st.bWasActive) events.Add(ETriggerEvent::Started);
                    st.HoldElapsed += DeltaSeconds;
                    if (st.HoldElapsed >= ev.HoldThresh) events.Add(ETriggerEvent::Triggered);
                    else events.Add(ETriggerEvent::Ongoing);
                } else {
                    if (st.bWasActive && st.HoldElapsed < ev.HoldThresh) events.Add(ETriggerEvent::Canceled);
                    else if (st.bWasActive) events.Add(ETriggerEvent::Completed);
                    st.HoldElapsed = 0.f;
                }
                break;
            case EInputTriggerType::Down:
            default:
                if (ev.bAnyDown) {
                    if (!st.bWasActive) events.Add(ETriggerEvent::Started);
                    events.Add(ETriggerEvent::Triggered);
                } else if (st.bWasActive) {
                    events.Add(ETriggerEvent::Completed);
                }
                break;
        }
        st.bWasActive = ev.bAnyDown;

        for (ETriggerEvent te : events) {
            for (const auto& b : InputComp->Bindings) {
                if (b.ActionId == aid && b.TriggerEvent == te && b.Callback) {
                    b.Callback(val);
                }
            }
        }
    }
}
