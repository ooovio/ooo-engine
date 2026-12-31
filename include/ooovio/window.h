#pragma once

#include "ue/GameFramework/PlayerController.h"
#include <cstdint>
#include <string>

namespace ooovio {

// Portable Linux desktop display descriptor returned by PlatformWindow::GetNativeHandle()
// on Linux so VulkanRHIDevice can dispatch VK_KHR_wayland_surface or VK_KHR_xlib_surface
// without requiring Wayland/Xlib compile-time headers in portable engine code.
enum class ELinuxDisplayBackend : uint8_t {
    Headless = 0,
    Wayland  = 1,
    Xlib     = 2
};

struct LinuxNativeWindowHandle {
    static constexpr uint32_t kMagic = 0x4C575349u; // 'LWSI'
    uint32_t magic = kMagic;
    ELinuxDisplayBackend backend = ELinuxDisplayBackend::Headless;
    void* display = nullptr;    // wl_display* (Wayland) or Display* (Xlib)
    void* surface = nullptr;    // wl_surface* (Wayland)
    uint64_t x11_window = 0;    // X11 Window ID (Xlib)
};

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

struct PlatformInputDiagnostics {
    bool raw_mouse_registered = false;
    bool raw_keyboard_registered = false;
    bool raw_gamepad_registered = false;
    bool xinput_loaded = false;
    bool wgi_available = false;
    uint32_t connected_gamepads = 0;
    uint32_t hotplug_events = 0;
};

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
    PlatformInputDiagnostics GetInputDiagnostics() const;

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
