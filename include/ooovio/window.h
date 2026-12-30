#pragma once

#include "ue/GameFramework/PlayerController.h"
#include <string>

namespace ooovio {

struct GamepadInputState {
    float left_x = 0.0f;
    float left_y = 0.0f;
    float right_x = 0.0f;
    float right_y = 0.0f;
    float left_trigger = 0.0f;
    float right_trigger = 0.0f;
    bool face_bottom = false;
    bool face_right = false;
    bool face_left = false;
    bool face_top = false;
};

struct GamepadPrevState {
    bool move_fwd = false;
    bool move_back = false;
    bool move_left = false;
    bool move_right = false;
    bool face_bottom = false;
    bool face_right = false;
    bool face_left = false;
    bool face_top = false;
    bool left_trigger = false;
    bool right_trigger = false;
};

void ApplyGamepadStateToPlayerController(APlayerController* pc,
                                         const GamepadInputState& state,
                                         GamepadPrevState& prev,
                                         float deadzone = 0.15f);

class PlatformWindow {
public:
    PlatformWindow();
    ~PlatformWindow();

    bool Create(const std::string& title, int width, int height, bool headless);
    void Destroy();
    void PumpEvents(APlayerController* controller);
    bool ShouldClose() const;
    void* GetNativeHandle() const;
    int Width() const;
    int Height() const;

#ifdef _WIN32
    struct Impl;
    static intptr_t DispatchWin32Message(void* hwnd, uint32_t msg, uintptr_t wparam, intptr_t lparam);
private:
    Impl* impl_ = nullptr;
#else
private:
    struct Impl;
    Impl* impl_ = nullptr;
#endif
};

// Headless-safe offscreen CAMetalLayer helper (macOS) for testing native swapchain presentation.
void* CreateOffscreenMetalLayer(int width, int height);
void DestroyOffscreenMetalLayer(void* layer);

} // namespace ooovio
