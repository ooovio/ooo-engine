#pragma once

#include "CoreMinimal.h"

struct FKey {
    FName KeyName;

    FKey() = default;
    FKey(FName InName) : KeyName(InName) {}
    FKey(const TCHAR* InName) : KeyName(InName) {}

    bool IsValid() const { return !KeyName.IsNone(); }
    FName GetFName() const { return KeyName; }
    bool IsGamepadKey() const { return KeyName.ToString().StartsWith(TEXT("Gamepad_")); }
    bool operator==(const FKey& O) const { return KeyName == O.KeyName; }
    bool operator!=(const FKey& O) const { return KeyName != O.KeyName; }
};

namespace std {
template <>
struct hash<FKey> {
    size_t operator()(const FKey& K) const noexcept {
        return std::hash<FName>{}(K.KeyName);
    }
};
} // namespace std

struct EKeys {
    static const FKey Invalid;
    static const FKey LeftMouseButton;
    static const FKey RightMouseButton;
    static const FKey MiddleMouseButton;
    static const FKey MouseScrollUp;
    static const FKey MouseScrollDown;

    static const FKey BackSpace;
    static const FKey Tab;
    static const FKey Enter;
    static const FKey Escape;
    static const FKey SpaceBar;
    static const FKey PageUp;
    static const FKey PageDown;
    static const FKey End;
    static const FKey Home;
    static const FKey Left;
    static const FKey Up;
    static const FKey Right;
    static const FKey Down;
    static const FKey Delete;

    static const FKey Zero;
    static const FKey One;
    static const FKey Two;
    static const FKey Three;
    static const FKey Four;
    static const FKey Five;
    static const FKey Six;
    static const FKey Seven;
    static const FKey Eight;
    static const FKey Nine;

    static const FKey A, B, C, D, E, F, G, H, I, J, K, L, M;
    static const FKey N, O, P, Q, R, S, T, U, V, W, X, Y, Z;

    static const FKey LeftShift;
    static const FKey RightShift;
    static const FKey LeftControl;
    static const FKey RightControl;
    static const FKey LeftAlt;
    static const FKey RightAlt;
    static const FKey Hyphen;
    static const FKey Equals;

    // Gamepad & Analog Axis Keys
    static const FKey Gamepad_LeftX;
    static const FKey Gamepad_LeftY;
    static const FKey Gamepad_RightX;
    static const FKey Gamepad_RightY;
    static const FKey Gamepad_LeftTriggerAxis;
    static const FKey Gamepad_RightTriggerAxis;
    static const FKey Gamepad_LeftTrigger;
    static const FKey Gamepad_RightTrigger;
    static const FKey Gamepad_FaceButton_Bottom;
    static const FKey Gamepad_FaceButton_Right;
    static const FKey Gamepad_FaceButton_Left;
    static const FKey Gamepad_FaceButton_Top;
    static const FKey Gamepad_LeftShoulder;
    static const FKey Gamepad_RightShoulder;
    static const FKey Gamepad_DPad_Up;
    static const FKey Gamepad_DPad_Down;
    static const FKey Gamepad_DPad_Left;
    static const FKey Gamepad_DPad_Right;
    static const FKey Gamepad_Special_Right;
    static const FKey Gamepad_Special_Left;
};
