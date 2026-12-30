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
    static inline const FKey Invalid{NAME_None};
    static inline const FKey LeftMouseButton{"LeftMouseButton"};
    static inline const FKey RightMouseButton{"RightMouseButton"};
    static inline const FKey MiddleMouseButton{"MiddleMouseButton"};
    static inline const FKey MouseScrollUp{"MouseScrollUp"};
    static inline const FKey MouseScrollDown{"MouseScrollDown"};

    static inline const FKey BackSpace{"BackSpace"};
    static inline const FKey Tab{"Tab"};
    static inline const FKey Enter{"Enter"};
    static inline const FKey Escape{"Escape"};
    static inline const FKey SpaceBar{"SpaceBar"};
    static inline const FKey PageUp{"PageUp"};
    static inline const FKey PageDown{"PageDown"};
    static inline const FKey End{"End"};
    static inline const FKey Home{"Home"};
    static inline const FKey Left{"Left"};
    static inline const FKey Up{"Up"};
    static inline const FKey Right{"Right"};
    static inline const FKey Down{"Down"};
    static inline const FKey Delete{"Delete"};

    static inline const FKey Zero{"Zero"};
    static inline const FKey One{"One"};
    static inline const FKey Two{"Two"};
    static inline const FKey Three{"Three"};
    static inline const FKey Four{"Four"};
    static inline const FKey Five{"Five"};
    static inline const FKey Six{"Six"};
    static inline const FKey Seven{"Seven"};
    static inline const FKey Eight{"Eight"};
    static inline const FKey Nine{"Nine"};

    static inline const FKey A{"A"}, B{"B"}, C{"C"}, D{"D"}, E{"E"}, F{"F"}, G{"G"};
    static inline const FKey H{"H"}, I{"I"}, J{"J"}, K{"K"}, L{"L"}, M{"M"};
    static inline const FKey N{"N"}, O{"O"}, P{"P"}, Q{"Q"}, R{"R"}, S{"S"}, T{"T"};
    static inline const FKey U{"U"}, V{"V"}, W{"W"}, X{"X"}, Y{"Y"}, Z{"Z"};

    static inline const FKey LeftShift{"LeftShift"};
    static inline const FKey RightShift{"RightShift"};
    static inline const FKey LeftControl{"LeftControl"};
    static inline const FKey RightControl{"RightControl"};
    static inline const FKey LeftAlt{"LeftAlt"};
    static inline const FKey RightAlt{"RightAlt"};
    static inline const FKey Hyphen{"Hyphen"};
    static inline const FKey Equals{"Equals"};

    // Gamepad & Analog Axis Keys
    static inline const FKey Gamepad_LeftX{"Gamepad_LeftX"};
    static inline const FKey Gamepad_LeftY{"Gamepad_LeftY"};
    static inline const FKey Gamepad_RightX{"Gamepad_RightX"};
    static inline const FKey Gamepad_RightY{"Gamepad_RightY"};
    static inline const FKey Gamepad_LeftTriggerAxis{"Gamepad_LeftTriggerAxis"};
    static inline const FKey Gamepad_RightTriggerAxis{"Gamepad_RightTriggerAxis"};
    static inline const FKey Gamepad_LeftTrigger{"Gamepad_LeftTrigger"};
    static inline const FKey Gamepad_RightTrigger{"Gamepad_RightTrigger"};
    static inline const FKey Gamepad_FaceButton_Bottom{"Gamepad_FaceButton_Bottom"};
    static inline const FKey Gamepad_FaceButton_Right{"Gamepad_FaceButton_Right"};
    static inline const FKey Gamepad_FaceButton_Left{"Gamepad_FaceButton_Left"};
    static inline const FKey Gamepad_FaceButton_Top{"Gamepad_FaceButton_Top"};
    static inline const FKey Gamepad_LeftShoulder{"Gamepad_LeftShoulder"};
    static inline const FKey Gamepad_RightShoulder{"Gamepad_RightShoulder"};
    static inline const FKey Gamepad_DPad_Up{"Gamepad_DPad_Up"};
    static inline const FKey Gamepad_DPad_Down{"Gamepad_DPad_Down"};
    static inline const FKey Gamepad_DPad_Left{"Gamepad_DPad_Left"};
    static inline const FKey Gamepad_DPad_Right{"Gamepad_DPad_Right"};
    static inline const FKey Gamepad_Special_Right{"Gamepad_Special_Right"};
    static inline const FKey Gamepad_Special_Left{"Gamepad_Special_Left"};
};
