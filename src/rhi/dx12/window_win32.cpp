#ifdef _WIN32

#include "ooovio/window.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <windowsx.h>
#include <unknwn.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifndef WM_INPUT_DEVICE_CHANGE
#define WM_INPUT_DEVICE_CHANGE 0x00FE
#endif
#ifndef GIDC_ARRIVAL
#define GIDC_ARRIVAL 1
#endif
#ifndef GIDC_REMOVAL
#define GIDC_REMOVAL 2
#endif
#ifndef RIDEV_DEVNOTIFY
#define RIDEV_DEVNOTIFY 0x00002000
#endif

namespace ooovio {

namespace {

// Minimal XInput ABI declarations so we avoid linking a specific xinput*.lib version.
#pragma pack(push, 1)
struct VioXInputGamepad {
    WORD  wButtons;
    BYTE  bLeftTrigger;
    BYTE  bRightTrigger;
    SHORT sThumbLX;
    SHORT sThumbLY;
    SHORT sThumbRX;
    SHORT sThumbRY;
};
struct VioXInputState {
    DWORD            dwPacketNumber;
    VioXInputGamepad Gamepad;
};
#pragma pack(pop)
using VioXInputGetStateFn = DWORD(WINAPI*)(DWORD, VioXInputState*);

constexpr WORD kXInputBtnA = 0x1000;
constexpr WORD kXInputBtnB = 0x2000;
constexpr WORD kXInputBtnX = 0x4000;
constexpr WORD kXInputBtnY = 0x8000;

float NormalizeThumb(SHORT v) {
    return (v >= 0) ? (static_cast<float>(v) / 32767.0f) : (static_cast<float>(v) / 32768.0f);
}

void EnablePerMonitorDpiAwarenessOnce() {
    static bool s_done = false;
    if (s_done) return;
    s_done = true;
    using SetCtxFn = BOOL(WINAPI*)(DPI_AWARENESS_CONTEXT);
    HMODULE user32 = GetModuleHandleW(L"user32.dll");
    if (user32) {
        auto fn = reinterpret_cast<SetCtxFn>(GetProcAddress(user32, "SetProcessDpiAwarenessContext"));
        if (fn) {
            fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            return;
        }
    }
    SetProcessDPIAware();
}

FKey MapWin32VirtualKey(WPARAM vk) {
    if (vk >= 'A' && vk <= 'Z') {
        static const FKey kLetters[26] = {
            EKeys::A, EKeys::B, EKeys::C, EKeys::D, EKeys::E, EKeys::F, EKeys::G,
            EKeys::H, EKeys::I, EKeys::J, EKeys::K, EKeys::L, EKeys::M, EKeys::N,
            EKeys::O, EKeys::P, EKeys::Q, EKeys::R, EKeys::S, EKeys::T, EKeys::U,
            EKeys::V, EKeys::W, EKeys::X, EKeys::Y, EKeys::Z
        };
        return kLetters[vk - 'A'];
    }
    if (vk >= '0' && vk <= '9') {
        static const FKey kDigits[10] = {
            EKeys::Zero, EKeys::One, EKeys::Two, EKeys::Three, EKeys::Four,
            EKeys::Five, EKeys::Six, EKeys::Seven, EKeys::Eight, EKeys::Nine
        };
        return kDigits[vk - '0'];
    }
    switch (vk) {
        case VK_SPACE:     return EKeys::SpaceBar;
        case VK_RETURN:    return EKeys::Enter;
        case VK_ESCAPE:    return EKeys::Escape;
        case VK_TAB:       return EKeys::Tab;
        case VK_LSHIFT:    case VK_SHIFT: return EKeys::LeftShift;
        case VK_RSHIFT:    return EKeys::RightShift;
        case VK_LCONTROL:  case VK_CONTROL: return EKeys::LeftControl;
        case VK_RCONTROL:  return EKeys::RightControl;
        case VK_LMENU:     case VK_MENU: return EKeys::LeftAlt;
        case VK_RMENU:     return EKeys::RightAlt;
        case VK_BACK:      return EKeys::BackSpace;
        case VK_UP:        return EKeys::Up;
        case VK_DOWN:      return EKeys::Down;
        case VK_LEFT:      return EKeys::Left;
        case VK_RIGHT:     return EKeys::Right;
        case VK_PRIOR:     return EKeys::PageUp;
        case VK_NEXT:      return EKeys::PageDown;
        case VK_OEM_PLUS:  return EKeys::Equals;
        case VK_OEM_MINUS: return EKeys::Hyphen;
        default:           return EKeys::Invalid;
    }
}

} // namespace

float ApplyAxisDeadzone(float v, float dz = 0.12f) {
    const float av = std::fabs(v);
    if (av <= dz) return 0.0f;
    const float s = (av - dz) / (1.0f - dz);
    return (v < 0.0f) ? -s : s;
}

// Dynamic Windows.Gaming.Input activation probe (zero WinRT link dependency).
using VioRoInitializeFn = HRESULT(WINAPI*)(int);
using VioWindowsCreateStringReferenceFn = HRESULT(WINAPI*)(LPCWSTR, UINT32, void*, void**);
using VioRoGetActivationFactoryFn = HRESULT(WINAPI*)(void*, REFIID, void**);

bool ProbeWindowsGamingInputAvailable(HMODULE& io_combase) {
    if (!io_combase) io_combase = LoadLibraryW(L"combase.dll");
    if (!io_combase) return false;
    auto ro_init = reinterpret_cast<VioRoInitializeFn>(GetProcAddress(io_combase, "RoInitialize"));
    auto mk_str = reinterpret_cast<VioWindowsCreateStringReferenceFn>(
        GetProcAddress(io_combase, "WindowsCreateStringReference"));
    auto get_factory = reinterpret_cast<VioRoGetActivationFactoryFn>(
        GetProcAddress(io_combase, "RoGetActivationFactory"));
    if (!ro_init || !mk_str || !get_factory) return false;
    ro_init(1 /* RO_INIT_MULTITHREADED */);
    // HSTRING_HEADER is 24 bytes on x64
    alignas(8) uint8_t hstr_hdr[32]{};
    void* hstr = nullptr;
    const wchar_t* cls_name = L"Windows.Gaming.Input.Gamepad";
    const UINT32 cls_len = static_cast<UINT32>(wcslen(cls_name));
    if (FAILED(mk_str(cls_name, cls_len, hstr_hdr, &hstr)) || !hstr) return false;
    // IID_IInspectable = {AF86E2E0-B12D-4c6a-9C5A-D7AA65101E90}
    static const GUID kIidIInspectable = {0xAF86E2E0u, 0xB12Du, 0x4C6Au, {0x9Cu, 0x5Au, 0xD7u, 0xAAu, 0x65u, 0x10u, 0x1Eu, 0x90u}};
    IUnknown* factory = nullptr;
    if (SUCCEEDED(get_factory(hstr, kIidIInspectable, reinterpret_cast<void**>(&factory))) && factory) {
        factory->Release();
        return true;
    }
    return false;
}

struct PlatformWindow::Impl {
    bool headless = true;
    bool should_close = false;
    bool cursor_captured = false;
    bool escape_released_cursor = false;
    bool raw_mouse_registered = false;
    bool raw_keyboard_registered = false;
    bool raw_gamepad_registered = false;
    bool wgi_available = false;
    bool reprobe_gamepads = true;
    uint32_t connected_gamepads = 0;
    uint32_t hotplug_events = 0;
    int width = 1280;
    int height = 720;
    HWND hwnd = nullptr;
    APlayerController* active_pc = nullptr;
    float last_mouse_x = 0.f;
    float last_mouse_y = 0.f;
    bool has_mouse = false;
    HMODULE combase_mod = nullptr;
    HMODULE xinput_mod = nullptr;
    VioXInputGetStateFn xinput_get_state = nullptr;
    GamepadPrevState gp_prev{};

    void LoadXInputAndWgi() {
        if (!xinput_get_state) {
            xinput_mod = LoadLibraryW(L"xinput1_4.dll");
            if (!xinput_mod) xinput_mod = LoadLibraryW(L"xinput9_1_0.dll");
            if (xinput_mod) {
                xinput_get_state = reinterpret_cast<VioXInputGetStateFn>(
                    GetProcAddress(xinput_mod, "XInputGetState"));
            }
        }
        wgi_available = ProbeWindowsGamingInputAvailable(combase_mod);
    }

    void UnloadXInputAndWgi() {
        xinput_get_state = nullptr;
        if (xinput_mod) {
            FreeLibrary(xinput_mod);
            xinput_mod = nullptr;
        }
        if (combase_mod) {
            FreeLibrary(combase_mod);
            combase_mod = nullptr;
        }
    }

    void SetCursorCaptured(bool capture) {
        if (headless || !hwnd || cursor_captured == capture) return;
        cursor_captured = capture;
        if (capture) {
            RECT rc{};
            GetClientRect(hwnd, &rc);
            POINT tl{rc.left, rc.top}, br{rc.right, rc.bottom};
            ClientToScreen(hwnd, &tl);
            ClientToScreen(hwnd, &br);
            RECT clip{tl.x, tl.y, br.x, br.y};
            ClipCursor(&clip);
            ShowCursor(FALSE);
        } else {
            ClipCursor(nullptr);
            ShowCursor(TRUE);
        }
    }
};

intptr_t PlatformWindow::DispatchWin32Message(void* hwnd_ptr, uint32_t msg, uintptr_t wparam, intptr_t lparam) {
    HWND hwnd = static_cast<HWND>(hwnd_ptr);
    WPARAM wParam = static_cast<WPARAM>(wparam);
    LPARAM lParam = static_cast<LPARAM>(lparam);
    auto* impl = reinterpret_cast<PlatformWindow::Impl*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (msg) {
        case WM_CLOSE:
        case WM_DESTROY:
            if (impl) {
                impl->SetCursorCaptured(false);
                impl->should_close = true;
            }
            return 0;
        case WM_KILLFOCUS:
            if (impl) impl->SetCursorCaptured(false);
            return 0;
        case WM_SIZE:
            if (impl) {
                int w = LOWORD(lParam);
                int h = HIWORD(lParam);
                if (w > 0 && h > 0) { impl->width = w; impl->height = h; }
            }
            return 0;
        case WM_KEYDOWN:
            if (impl && impl->active_pc) {
                FKey k = MapWin32VirtualKey(wParam);
                if (k == EKeys::Escape && !impl->active_pc->bShowMouseCursor) {
                    impl->escape_released_cursor = true;
                    impl->SetCursorCaptured(false);
                }
                if (k.IsValid()) impl->active_pc->OnKeyDown(k);
            }
            return 0;
        case WM_KEYUP:
            if (impl && impl->active_pc) {
                FKey k = MapWin32VirtualKey(wParam);
                if (k.IsValid()) impl->active_pc->OnKeyUp(k);
            }
            return 0;
        case WM_LBUTTONDOWN:
            if (impl && impl->active_pc) {
                if (!impl->active_pc->bShowMouseCursor) {
                    impl->escape_released_cursor = false;
                    impl->SetCursorCaptured(true);
                }
                impl->active_pc->OnKeyDown(EKeys::LeftMouseButton);
            }
            return 0;
        case WM_LBUTTONUP:
            if (impl && impl->active_pc) impl->active_pc->OnKeyUp(EKeys::LeftMouseButton);
            return 0;
        case WM_RBUTTONDOWN:
            if (impl && impl->active_pc) impl->active_pc->OnKeyDown(EKeys::RightMouseButton);
            return 0;
        case WM_RBUTTONUP:
            if (impl && impl->active_pc) impl->active_pc->OnKeyUp(EKeys::RightMouseButton);
            return 0;
        case WM_MBUTTONDOWN:
            if (impl && impl->active_pc) impl->active_pc->OnKeyDown(EKeys::MiddleMouseButton);
            return 0;
        case WM_MBUTTONUP:
            if (impl && impl->active_pc) impl->active_pc->OnKeyUp(EKeys::MiddleMouseButton);
            return 0;
        case WM_INPUT_DEVICE_CHANGE:
            if (impl && (wParam == GIDC_ARRIVAL || wParam == GIDC_REMOVAL)) {
                impl->hotplug_events++;
                impl->reprobe_gamepads = true;
            }
            return 0;
        case WM_INPUT:
            if (impl && impl->active_pc) {
                UINT dwSize = 0;
                GetRawInputData(reinterpret_cast<HRAWINPUT>(lParam), RID_INPUT, nullptr, &dwSize, sizeof(RAWINPUTHEADER));
                if (dwSize > 0 && dwSize <= 512u) {
                    alignas(8) BYTE lpb[512]{};
                    if (GetRawInputData(reinterpret_cast<HRAWINPUT>(lParam), RID_INPUT, lpb, &dwSize, sizeof(RAWINPUTHEADER)) == dwSize) {
                        auto* raw = reinterpret_cast<const RAWINPUT*>(lpb);
                        if (raw->header.dwType == RIM_TYPEMOUSE && impl->cursor_captured &&
                            (raw->data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0) {
                            impl->active_pc->MouseDeltaX += static_cast<float>(raw->data.mouse.lLastX);
                            impl->active_pc->MouseDeltaY += static_cast<float>(raw->data.mouse.lLastY);
                        } else if (raw->header.dwType == RIM_TYPEHID && impl->reprobe_gamepads) {
                            impl->reprobe_gamepads = false;
                        }
                    }
                }
            }
            return DefWindowProcW(hwnd, msg, wParam, lParam);
        case WM_MOUSEMOVE:
            if (impl && impl->active_pc) {
                float mx = static_cast<float>(GET_X_LPARAM(lParam));
                float my = static_cast<float>(GET_Y_LPARAM(lParam));
                if (impl->has_mouse && (!impl->raw_mouse_registered || !impl->cursor_captured)) {
                    impl->active_pc->MouseDeltaX += mx - impl->last_mouse_x;
                    impl->active_pc->MouseDeltaY += my - impl->last_mouse_y;
                }
                impl->last_mouse_x = mx;
                impl->last_mouse_y = my;
                impl->has_mouse = true;
                impl->active_pc->MouseX = mx;
                impl->active_pc->MouseY = my;
            }
            return 0;
        case WM_MOUSEWHEEL:
            if (impl && impl->active_pc) {
                short delta = GET_WHEEL_DELTA_WPARAM(wParam);
                if (delta > 0) impl->active_pc->OnKeyDown(EKeys::MouseScrollUp);
                else if (delta < 0) impl->active_pc->OnKeyDown(EKeys::MouseScrollDown);
            }
            return 0;
        default:
            return DefWindowProcW(hwnd, msg, wParam, lParam);
    }
}

static LRESULT CALLBACK OoovioWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    return static_cast<LRESULT>(PlatformWindow::DispatchWin32Message(
        hwnd, static_cast<uint32_t>(msg), static_cast<uintptr_t>(wParam), static_cast<intptr_t>(lParam)));
}

PlatformWindow::PlatformWindow() : impl_(new Impl()) {}
PlatformWindow::~PlatformWindow() {
    Destroy();
    impl_->UnloadXInputAndWgi();
    delete impl_;
}

bool PlatformWindow::Create(const std::string& title, int width, int height, bool headless) {
    impl_->headless = headless;
    impl_->width = std::max(1, width);
    impl_->height = std::max(1, height);
    impl_->should_close = false;
    impl_->cursor_captured = false;
    impl_->escape_released_cursor = false;
    if (headless) return true;

    EnablePerMonitorDpiAwarenessOnce();
    impl_->LoadXInputAndWgi();

    HINSTANCE hInst = GetModuleHandleW(nullptr);
    static const wchar_t* kClassName = L"OoovioWindowClass";
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = OoovioWndProc;
    wc.hInstance = hInst;
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    wc.lpszClassName = kClassName;
    RegisterClassExW(&wc);

    RECT r{0, 0, impl_->width, impl_->height};
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);

    int wlen = MultiByteToWideChar(CP_UTF8, 0, title.c_str(), -1, nullptr, 0);
    std::wstring wtitle(wlen > 0 ? static_cast<size_t>(wlen - 1) : 0, L'\0');
    if (wlen > 1) MultiByteToWideChar(CP_UTF8, 0, title.c_str(), -1, wtitle.data(), wlen);

    impl_->hwnd = CreateWindowExW(
        0, kClassName, wtitle.c_str(), WS_OVERLAPPEDWINDOW,
        CW_USEDEFAULT, CW_USEDEFAULT, r.right - r.left, r.bottom - r.top,
        nullptr, nullptr, hInst, nullptr);
    if (!impl_->hwnd) return false;

    SetWindowLongPtrW(impl_->hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(impl_));

    // Register Raw Input for mouse (unclamped FPS deltas), keyboard, and HID gamepads with hot-plug notifications
    RAWINPUTDEVICE rids[3]{};
    rids[0] = {0x01, 0x02, RIDEV_DEVNOTIFY, impl_->hwnd}; // Mouse
    rids[1] = {0x01, 0x06, RIDEV_DEVNOTIFY, impl_->hwnd}; // Keyboard
    rids[2] = {0x01, 0x05, RIDEV_DEVNOTIFY, impl_->hwnd}; // HID Gamepad
    impl_->raw_mouse_registered = (RegisterRawInputDevices(&rids[0], 1, sizeof(RAWINPUTDEVICE)) == TRUE);
    impl_->raw_keyboard_registered = (RegisterRawInputDevices(&rids[1], 1, sizeof(RAWINPUTDEVICE)) == TRUE);
    impl_->raw_gamepad_registered = (RegisterRawInputDevices(&rids[2], 1, sizeof(RAWINPUTDEVICE)) == TRUE);

    ShowWindow(impl_->hwnd, SW_SHOW);
    UpdateWindow(impl_->hwnd);
    return true;
}

void PlatformWindow::Destroy() {
    if (impl_) impl_->SetCursorCaptured(false);
    if (impl_->hwnd) {
        DestroyWindow(impl_->hwnd);
        impl_->hwnd = nullptr;
    }
    impl_->raw_mouse_registered = false;
    impl_->raw_keyboard_registered = false;
    impl_->raw_gamepad_registered = false;
}

void PlatformWindow::PumpEvents(APlayerController* pc) {
    if (pc) {
        pc->ViewportWidth = impl_->width;
        pc->ViewportHeight = impl_->height;
    }
    if (impl_->headless || !impl_->hwnd) return;
    if (pc) {
        bool focused = (GetForegroundWindow() == impl_->hwnd);
        if (!focused || pc->bShowMouseCursor) impl_->SetCursorCaptured(false);
        else if (!impl_->escape_released_cursor) impl_->SetCursorCaptured(true);
    }
    impl_->active_pc = pc;
    MSG msg{};
    while (PeekMessageW(&msg, impl_->hwnd, 0, 0, PM_REMOVE)) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    impl_->active_pc = nullptr;

    // Poll XInput / WGI gamepads (Xbox & compatible controllers) with deadzone + hot-plug tracking
    if (impl_->xinput_get_state) {
        GamepadInputState gp{};
        uint32_t found = 0;
        for (DWORD idx = 0; idx < 4; ++idx) {
            VioXInputState st{};
            if (impl_->xinput_get_state(idx, &st) == ERROR_SUCCESS) {
                if (found == 0) {
                    gp.left_x = ApplyAxisDeadzone(NormalizeThumb(st.Gamepad.sThumbLX));
                    gp.left_y = ApplyAxisDeadzone(NormalizeThumb(st.Gamepad.sThumbLY));
                    gp.right_x = ApplyAxisDeadzone(NormalizeThumb(st.Gamepad.sThumbRX));
                    gp.right_y = ApplyAxisDeadzone(NormalizeThumb(st.Gamepad.sThumbRY));
                    gp.left_trigger = static_cast<float>(st.Gamepad.bLeftTrigger) / 255.0f;
                    gp.right_trigger = static_cast<float>(st.Gamepad.bRightTrigger) / 255.0f;
                    gp.face_bottom = (st.Gamepad.wButtons & kXInputBtnA) != 0;
                    gp.face_right  = (st.Gamepad.wButtons & kXInputBtnB) != 0;
                    gp.face_left   = (st.Gamepad.wButtons & kXInputBtnX) != 0;
                    gp.face_top    = (st.Gamepad.wButtons & kXInputBtnY) != 0;
                }
                found++;
            }
        }
        impl_->connected_gamepads = found;
        impl_->reprobe_gamepads = false;
        if (pc) {
            ApplyGamepadStateToPlayerController(pc, gp, impl_->gp_prev);
        }
    }
}

bool PlatformWindow::ShouldClose() const { return impl_->should_close; }
void* PlatformWindow::GetNativeHandle() const { return static_cast<void*>(impl_->hwnd); }
int PlatformWindow::Width() const { return impl_->width; }
int PlatformWindow::Height() const { return impl_->height; }

PlatformInputDiagnostics PlatformWindow::GetInputDiagnostics() const {
    PlatformInputDiagnostics d{};
    if (impl_) {
        d.raw_mouse_registered = impl_->raw_mouse_registered;
        d.raw_keyboard_registered = impl_->raw_keyboard_registered;
        d.raw_gamepad_registered = impl_->raw_gamepad_registered;
        d.xinput_loaded = (impl_->xinput_get_state != nullptr);
        d.wgi_available = impl_->wgi_available;
        d.connected_gamepads = impl_->connected_gamepads;
        d.hotplug_events = impl_->hotplug_events;
    }
    return d;
}

} // namespace ooovio

#endif
