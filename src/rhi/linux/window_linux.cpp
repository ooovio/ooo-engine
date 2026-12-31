#if !defined(_WIN32) && !defined(__APPLE__)

#include "ooovio/window.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ooovio {

namespace {

// ============================================================================
// Runtime dlopen Wayland (libwayland-client.so.0) ABI subset (zero -dev deps)
// ============================================================================
struct WlRegistryListener {
    void (*global)(void* data, void* registry, uint32_t name, const char* interface, uint32_t version);
    void (*global_remove)(void* data, void* registry, uint32_t name);
};

struct WaylandApi {
    void* lib = nullptr;
    void* (*display_connect)(const char* name) = nullptr;
    void (*display_disconnect)(void* display) = nullptr;
    int (*display_roundtrip)(void* display) = nullptr;
    int (*display_dispatch_pending)(void* display) = nullptr;
    int (*display_flush)(void* display) = nullptr;
    void* (*proxy_marshal_constructor)(void* proxy, uint32_t opcode, const void* interface, ...) = nullptr;
    void* (*proxy_marshal_constructor_versioned)(void* proxy, uint32_t opcode, const void* interface, uint32_t version, ...) = nullptr;
    int (*proxy_add_listener)(void* proxy, void (**implementation)(void), void* data) = nullptr;
    void (*proxy_destroy)(void* proxy) = nullptr;
    const void* registry_interface = nullptr;
    const void* compositor_interface = nullptr;
    const void* surface_interface = nullptr;

    bool Load() {
        lib = dlopen("libwayland-client.so.0", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return false;
        auto load = [&](auto& fn, const char* sym) -> bool {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, sym));
            return fn != nullptr;
        };
        if (!load(display_connect, "wl_display_connect") ||
            !load(display_disconnect, "wl_display_disconnect") ||
            !load(display_roundtrip, "wl_display_roundtrip") ||
            !load(display_dispatch_pending, "wl_display_dispatch_pending") ||
            !load(display_flush, "wl_display_flush") ||
            !load(proxy_marshal_constructor, "wl_proxy_marshal_constructor") ||
            !load(proxy_marshal_constructor_versioned, "wl_proxy_marshal_constructor_versioned") ||
            !load(proxy_add_listener, "wl_proxy_add_listener") ||
            !load(proxy_destroy, "wl_proxy_destroy")) {
            Unload();
            return false;
        }
        registry_interface = dlsym(lib, "wl_registry_interface");
        compositor_interface = dlsym(lib, "wl_compositor_interface");
        surface_interface = dlsym(lib, "wl_surface_interface");
        if (!registry_interface || !compositor_interface || !surface_interface) {
            Unload();
            return false;
        }
        return true;
    }

    void Unload() {
        if (lib) {
            dlclose(lib);
            lib = nullptr;
        }
        display_connect = nullptr;
        display_disconnect = nullptr;
        display_roundtrip = nullptr;
        display_dispatch_pending = nullptr;
        display_flush = nullptr;
        proxy_marshal_constructor = nullptr;
        proxy_marshal_constructor_versioned = nullptr;
        proxy_add_listener = nullptr;
        proxy_destroy = nullptr;
        registry_interface = nullptr;
        compositor_interface = nullptr;
        surface_interface = nullptr;
    }
};

// ============================================================================
// Runtime dlopen X11/Xlib (libX11.so.6) ABI subset (zero -dev deps)
// ============================================================================
struct X11Api {
    void* lib = nullptr;
    void* (*open_display)(const char* display_name) = nullptr;
    int (*close_display)(void* display) = nullptr;
    int (*default_screen)(void* display) = nullptr;
    unsigned long (*root_window)(void* display, int screen_number) = nullptr;
    unsigned long (*black_pixel)(void* display, int screen_number) = nullptr;
    unsigned long (*create_simple_window)(void* display, unsigned long parent,
                                          int x, int y, unsigned int width, unsigned int height,
                                          unsigned int border_width, unsigned long border,
                                          unsigned long background) = nullptr;
    int (*store_name)(void* display, unsigned long w, const char* window_name) = nullptr;
    int (*select_input)(void* display, unsigned long w, long event_mask) = nullptr;
    unsigned long (*intern_atom)(void* display, const char* atom_name, int only_if_exists) = nullptr;
    int (*set_wm_protocols)(void* display, unsigned long w, unsigned long* protocols, int count) = nullptr;
    int (*map_window)(void* display, unsigned long w) = nullptr;
    int (*destroy_window)(void* display, unsigned long w) = nullptr;
    int (*pending)(void* display) = nullptr;
    int (*next_event)(void* display, void* event_return) = nullptr;
    unsigned long (*lookup_keysym)(void* key_event, int index) = nullptr;
    int (*flush)(void* display) = nullptr;

    bool Load() {
        lib = dlopen("libX11.so.6", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return false;
        auto load = [&](auto& fn, const char* sym) -> bool {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, sym));
            return fn != nullptr;
        };
        if (!load(open_display, "XOpenDisplay") ||
            !load(close_display, "XCloseDisplay") ||
            !load(default_screen, "XDefaultScreen") ||
            !load(root_window, "XRootWindow") ||
            !load(black_pixel, "XBlackPixel") ||
            !load(create_simple_window, "XCreateSimpleWindow") ||
            !load(store_name, "XStoreName") ||
            !load(select_input, "XSelectInput") ||
            !load(intern_atom, "XInternAtom") ||
            !load(set_wm_protocols, "XSetWMProtocols") ||
            !load(map_window, "XMapWindow") ||
            !load(destroy_window, "XDestroyWindow") ||
            !load(pending, "XPending") ||
            !load(next_event, "XNextEvent") ||
            !load(lookup_keysym, "XLookupKeysym") ||
            !load(flush, "XFlush")) {
            Unload();
            return false;
        }
        return true;
    }

    void Unload() {
        if (lib) {
            dlclose(lib);
            lib = nullptr;
        }
        open_display = nullptr;
        close_display = nullptr;
        default_screen = nullptr;
        root_window = nullptr;
        black_pixel = nullptr;
        create_simple_window = nullptr;
        store_name = nullptr;
        select_input = nullptr;
        intern_atom = nullptr;
        set_wm_protocols = nullptr;
        map_window = nullptr;
        destroy_window = nullptr;
        pending = nullptr;
        next_event = nullptr;
        lookup_keysym = nullptr;
        flush = nullptr;
    }
};

// X11 event constants (stable X11 wire protocol)
constexpr int kXKeyPress = 2;
constexpr int kXKeyRelease = 3;
constexpr int kXButtonPress = 4;
constexpr int kXButtonRelease = 5;
constexpr int kXMotionNotify = 6;
constexpr int kXDestroyNotify = 17;
constexpr int kXConfigureNotify = 22;
constexpr int kXClientMessage = 33;

constexpr long kXKeyPressMask = (1L << 0);
constexpr long kXKeyReleaseMask = (1L << 1);
constexpr long kXButtonPressMask = (1L << 2);
constexpr long kXButtonReleaseMask = (1L << 3);
constexpr long kXPointerMotionMask = (1L << 6);
constexpr long kXStructureNotifyMask = (1L << 17);

// Linux kernel joystick ABI (<linux/joystick.h>)
struct LinuxJsEvent {
    uint32_t time;
    int16_t value;
    uint8_t type;
    uint8_t number;
};
constexpr uint8_t kJsEventButton = 0x01;
constexpr uint8_t kJsEventAxis = 0x02;
constexpr uint8_t kJsEventInit = 0x80;

FKey MapX11KeySym(unsigned long sym) {
    if (sym >= 'a' && sym <= 'z') {
        const char ch = static_cast<char>(sym - 'a' + 'A');
        switch (ch) {
            case 'W': return EKeys::W;
            case 'A': return EKeys::A;
            case 'S': return EKeys::S;
            case 'D': return EKeys::D;
            case 'Q': return EKeys::Q;
            case 'E': return EKeys::E;
            case 'R': return EKeys::R;
            case 'F': return EKeys::F;
            case 'C': return EKeys::C;
            case 'I': return EKeys::I;
            case 'J': return EKeys::J;
            case 'K': return EKeys::K;
            case 'L': return EKeys::L;
            default: break;
        }
    }
    switch (sym) {
        case ' ':    return EKeys::SpaceBar;
        case 0xFF0D: return EKeys::Enter;
        case 0xFF09: return EKeys::Tab;
        case 0xFF1B: return EKeys::Escape;
        case 0xFFE1: return EKeys::LeftShift;
        case 0xFFE2: return EKeys::RightShift;
        case 0xFFE3: return EKeys::LeftControl;
        case 0xFFE4: return EKeys::RightControl;
        case 0xFF51: return EKeys::Left;
        case 0xFF52: return EKeys::Up;
        case 0xFF53: return EKeys::Right;
        case 0xFF54: return EKeys::Down;
        default:     return FKey();
    }
}

bool HasPointerPos(bool& initialized, int& last_x, int& last_y, int x, int y, float& out_dx, float& out_dy) {
    if (!initialized) {
        initialized = true;
        last_x = x;
        last_y = y;
        out_dx = 0.0f;
        out_dy = 0.0f;
        return false;
    }
    out_dx = static_cast<float>(x - last_x);
    out_dy = static_cast<float>(y - last_y);
    last_x = x;
    last_y = y;
    return true;
}

} // namespace

struct PlatformWindow::Impl {
    int width = 0;
    int height = 0;
    bool created = false;
    bool headless = true;
    bool should_close = false;

    LinuxNativeWindowHandle native_handle{};

    // Wayland runtime state
    WaylandApi wl{};
    void* wl_display = nullptr;
    void* wl_registry = nullptr;
    void* wl_compositor = nullptr;
    void* wl_surface = nullptr;
    uint32_t wl_compositor_name = 0;
    WlRegistryListener wl_reg_listener{};

    // X11 runtime state
    X11Api x11{};
    void* x_display = nullptr;
    unsigned long x_window = 0;
    unsigned long x_wm_delete = 0;
    bool pointer_init = false;
    int last_ptr_x = 0;
    int last_ptr_y = 0;

    // Linux joystick (/dev/input/js0..3) state
    std::array<int, 4> js_fds{{-1, -1, -1, -1}};
    bool js_scan_ready = false;
    uint32_t connected_gamepads = 0;
    uint32_t hotplug_events = 0;
    GamepadInputState gp_state{};
    GamepadPrevState gp_prev{};

    static void OnWlGlobal(void* data, void* registry, uint32_t name, const char* interface, uint32_t version) {
        auto* self = static_cast<Impl*>(data);
        if (!self || !interface || self->wl_compositor) return;
        if (std::strcmp(interface, "wl_compositor") == 0) {
            const uint32_t bind_ver = std::min<uint32_t>(version, 4u);
            self->wl_compositor_name = name;
            // wl_registry::bind opcode is 0
            self->wl_compositor = self->wl.proxy_marshal_constructor_versioned(
                registry, 0u, self->wl.compositor_interface, bind_ver, name, interface, bind_ver, nullptr);
        }
    }

    static void OnWlGlobalRemove(void* data, void* /*registry*/, uint32_t name) {
        auto* self = static_cast<Impl*>(data);
        if (self && self->wl_compositor_name == name && name != 0u) {
            self->should_close = true;
        }
    }

    void CloseJoysticks() {
        for (int& fd : js_fds) {
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
        }
        connected_gamepads = 0;
    }

    void ScanJoysticks() {
        struct stat st{};
        js_scan_ready = (stat("/dev/input", &st) == 0);
        uint32_t prev_count = connected_gamepads;
        uint32_t count = 0;
        for (size_t i = 0; i < js_fds.size(); ++i) {
            if (js_fds[i] >= 0) {
                ++count;
                continue;
            }
            char dev_path[32];
            std::snprintf(dev_path, sizeof(dev_path), "/dev/input/js%zu", i);
            int fd = open(dev_path, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (fd >= 0) {
                js_fds[i] = fd;
                ++count;
            }
        }
        if (count != prev_count && created) {
            ++hotplug_events;
        }
        connected_gamepads = count;
    }

    void PollJoysticks(APlayerController* controller) {
        if (!controller) return;
        for (size_t i = 0; i < js_fds.size(); ++i) {
            int& fd = js_fds[i];
            if (fd < 0) continue;
            LinuxJsEvent ev{};
            for (;;) {
                const ssize_t n = read(fd, &ev, sizeof(ev));
                if (n == static_cast<ssize_t>(sizeof(ev))) {
                    const uint8_t etype = static_cast<uint8_t>(ev.type & ~kJsEventInit);
                    if (etype == kJsEventButton) {
                        const bool pressed = (ev.value != 0);
                        switch (ev.number) {
                            case 0: gp_state.face_bottom = pressed; break;
                            case 1: gp_state.face_right = pressed; break;
                            case 2: gp_state.face_left = pressed; break;
                            case 3: gp_state.face_top = pressed; break;
                            default: break;
                        }
                    } else if (etype == kJsEventAxis) {
                        const float norm = std::clamp(static_cast<float>(ev.value) / 32767.0f, -1.0f, 1.0f);
                        switch (ev.number) {
                            case 0: gp_state.left_x = norm; break;
                            case 1: gp_state.left_y = -norm; break;
                            case 2: gp_state.left_trigger = std::clamp((norm + 1.0f) * 0.5f, 0.0f, 1.0f); break;
                            case 3: gp_state.right_x = norm; break;
                            case 4: gp_state.right_y = -norm; break;
                            case 5: gp_state.right_trigger = std::clamp((norm + 1.0f) * 0.5f, 0.0f, 1.0f); break;
                            default: break;
                        }
                    }
                } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                    break;
                } else {
                    close(fd);
                    fd = -1;
                    if (connected_gamepads > 0u) --connected_gamepads;
                    ++hotplug_events;
                    break;
                }
            }
        }
        if (connected_gamepads > 0u) {
            ApplyGamepadStateToPlayerController(controller, gp_state, gp_prev);
        }
    }

    bool TryInitWayland() {
        const char* wl_env = std::getenv("WAYLAND_DISPLAY");
        if (!wl_env || wl_env[0] == '\0') return false;
        if (!wl.Load()) return false;
        wl_display = wl.display_connect(nullptr);
        if (!wl_display) {
            wl.Unload();
            return false;
        }
        // wl_display::get_registry opcode is 1
        wl_registry = wl.proxy_marshal_constructor(wl_display, 1u, wl.registry_interface, nullptr);
        if (!wl_registry) {
            CleanupWayland();
            return false;
        }
        wl_reg_listener.global = &Impl::OnWlGlobal;
        wl_reg_listener.global_remove = &Impl::OnWlGlobalRemove;
        wl.proxy_add_listener(wl_registry, reinterpret_cast<void (**)(void)>(&wl_reg_listener), this);
        wl.display_roundtrip(wl_display);
        if (!wl_compositor) {
            CleanupWayland();
            return false;
        }
        // wl_compositor::create_surface opcode is 0
        wl_surface = wl.proxy_marshal_constructor(wl_compositor, 0u, wl.surface_interface, nullptr);
        if (!wl_surface) {
            CleanupWayland();
            return false;
        }
        wl.display_flush(wl_display);

        native_handle = {};
        native_handle.backend = ELinuxDisplayBackend::Wayland;
        native_handle.display = wl_display;
        native_handle.surface = wl_surface;
        native_handle.x11_window = 0;
        return true;
    }

    void CleanupWayland() {
        if (wl_surface && wl.proxy_destroy) { wl.proxy_destroy(wl_surface); wl_surface = nullptr; }
        if (wl_compositor && wl.proxy_destroy) { wl.proxy_destroy(wl_compositor); wl_compositor = nullptr; }
        if (wl_registry && wl.proxy_destroy) { wl.proxy_destroy(wl_registry); wl_registry = nullptr; }
        if (wl_display && wl.display_disconnect) { wl.display_disconnect(wl_display); wl_display = nullptr; }
        wl_compositor_name = 0;
        wl.Unload();
    }

    bool TryInitX11(const std::string& title) {
        const char* disp_env = std::getenv("DISPLAY");
        if (!disp_env || disp_env[0] == '\0') return false;
        if (!x11.Load()) return false;
        x_display = x11.open_display(nullptr);
        if (!x_display) {
            x11.Unload();
            return false;
        }
        const int screen = x11.default_screen(x_display);
        const unsigned long root = x11.root_window(x_display, screen);
        const unsigned long black = x11.black_pixel(x_display, screen);
        x_window = x11.create_simple_window(
            x_display, root, 0, 0,
            static_cast<unsigned int>(width), static_cast<unsigned int>(height),
            0u, black, black);
        if (!x_window) {
            CleanupX11();
            return false;
        }
        x11.store_name(x_display, x_window, title.c_str());
        x11.select_input(x_display, x_window,
                         kXKeyPressMask | kXKeyReleaseMask |
                         kXButtonPressMask | kXButtonReleaseMask |
                         kXPointerMotionMask | kXStructureNotifyMask);
        x_wm_delete = x11.intern_atom(x_display, "WM_DELETE_WINDOW", 0);
        if (x_wm_delete != 0ul) {
            x11.set_wm_protocols(x_display, x_window, &x_wm_delete, 1);
        }
        x11.map_window(x_display, x_window);
        x11.flush(x_display);

        native_handle = {};
        native_handle.backend = ELinuxDisplayBackend::Xlib;
        native_handle.display = x_display;
        native_handle.surface = nullptr;
        native_handle.x11_window = static_cast<uint64_t>(x_window);
        return true;
    }

    void CleanupX11() {
        if (x_display && x_window && x11.destroy_window) {
            x11.destroy_window(x_display, x_window);
            x_window = 0;
        }
        if (x_display && x11.close_display) {
            x11.close_display(x_display);
            x_display = nullptr;
        }
        x_wm_delete = 0;
        pointer_init = false;
        x11.Unload();
    }
};

PlatformWindow::PlatformWindow() : impl_(new Impl()) {}

PlatformWindow::~PlatformWindow() {
    Destroy();
    delete impl_;
    impl_ = nullptr;
}

bool PlatformWindow::Create(const std::string& title, int width, int height, bool headless) {
    if (!impl_) return false;
    Destroy();
    impl_->width = std::max(1, width);
    impl_->height = std::max(1, height);
    impl_->headless = headless;
    impl_->should_close = false;
    impl_->native_handle = {};
    impl_->native_handle.backend = ELinuxDisplayBackend::Headless;

    impl_->ScanJoysticks();

    if (!headless) {
        if (!impl_->TryInitWayland() && !impl_->TryInitX11(title)) {
            // Clean headless fallback when no Wayland/X11 display server is reachable
            impl_->headless = true;
            impl_->native_handle = {};
            impl_->native_handle.backend = ELinuxDisplayBackend::Headless;
        }
    }

    impl_->created = true;
    return true;
}

void PlatformWindow::Destroy() {
    if (!impl_) return;
    impl_->CloseJoysticks();
    impl_->CleanupWayland();
    impl_->CleanupX11();
    impl_->native_handle = {};
    impl_->native_handle.backend = ELinuxDisplayBackend::Headless;
    impl_->created = false;
    impl_->should_close = true;
}

void PlatformWindow::PumpEvents(APlayerController* controller) {
    if (!impl_ || !impl_->created) return;

    if (controller) {
        controller->ViewportWidth = impl_->width;
        controller->ViewportHeight = impl_->height;
    }

    if (impl_->native_handle.backend == ELinuxDisplayBackend::Wayland && impl_->wl_display) {
        impl_->wl.display_dispatch_pending(impl_->wl_display);
        impl_->wl.display_flush(impl_->wl_display);
    } else if (impl_->native_handle.backend == ELinuxDisplayBackend::Xlib && impl_->x_display) {
        while (impl_->x11.pending(impl_->x_display) > 0) {
            alignas(16) unsigned char ev_buf[192]{};
            impl_->x11.next_event(impl_->x_display, ev_buf);
            int ev_type = 0;
            std::memcpy(&ev_type, ev_buf, sizeof(ev_type));

            if (ev_type == kXClientMessage) {
                long atom = 0;
                // LP64 XClientMessageEvent::data.l[0] sits at byte offset 56
                std::memcpy(&atom, ev_buf + 56, sizeof(atom));
                if (impl_->x_wm_delete != 0ul && static_cast<unsigned long>(atom) == impl_->x_wm_delete) {
                    impl_->should_close = true;
                }
            } else if (ev_type == kXDestroyNotify) {
                impl_->should_close = true;
            } else if (ev_type == kXConfigureNotify) {
                int cfg_w = 0, cfg_h = 0;
                // LP64 XConfigureEvent::width/height sit at offsets 56 and 60
                std::memcpy(&cfg_w, ev_buf + 56, sizeof(cfg_w));
                std::memcpy(&cfg_h, ev_buf + 60, sizeof(cfg_h));
                if (cfg_w > 0 && cfg_h > 0) {
                    impl_->width = cfg_w;
                    impl_->height = cfg_h;
                    if (controller) {
                        controller->ViewportWidth = cfg_w;
                        controller->ViewportHeight = cfg_h;
                    }
                }
            } else if (ev_type == kXKeyPress || ev_type == kXKeyRelease) {
                const unsigned long sym = impl_->x11.lookup_keysym(ev_buf, 0);
                if (ev_type == kXKeyPress && sym == 0xFF1B) {
                    impl_->should_close = true;
                }
                if (controller) {
                    const FKey key = MapX11KeySym(sym);
                    if (key.IsValid()) {
                        if (ev_type == kXKeyPress) controller->OnKeyDown(key);
                        else controller->OnKeyUp(key);
                    }
                }
            } else if (ev_type == kXButtonPress || ev_type == kXButtonRelease) {
                if (controller) {
                    unsigned int button = 0;
                    // LP64 XButtonEvent::button sits at byte offset 84
                    std::memcpy(&button, ev_buf + 84, sizeof(button));
                    FKey btn_key;
                    if (button == 1u) btn_key = EKeys::LeftMouseButton;
                    else if (button == 2u) btn_key = EKeys::MiddleMouseButton;
                    else if (button == 3u) btn_key = EKeys::RightMouseButton;
                    else if (button == 4u && ev_type == kXButtonPress) btn_key = EKeys::MouseScrollUp;
                    else if (button == 5u && ev_type == kXButtonPress) btn_key = EKeys::MouseScrollDown;
                    if (btn_key.IsValid()) {
                        if (ev_type == kXButtonPress) controller->OnKeyDown(btn_key);
                        else controller->OnKeyUp(btn_key);
                    }
                }
            } else if (ev_type == kXMotionNotify) {
                if (controller) {
                    int px = 0, py = 0;
                    // LP64 XMotionEvent::x/y sit at byte offsets 64 and 68
                    std::memcpy(&px, ev_buf + 64, sizeof(px));
                    std::memcpy(&py, ev_buf + 68, sizeof(py));
                    float dx = 0.0f, dy = 0.0f;
                    (void)HasPointerPos(impl_->pointer_init, impl_->last_ptr_x, impl_->last_ptr_y, px, py, dx, dy);
                    controller->MouseX = static_cast<float>(px);
                    controller->MouseY = static_cast<float>(py);
                    controller->MouseDeltaX += dx;
                    controller->MouseDeltaY += dy;
                }
            }
        }
    }

    impl_->PollJoysticks(controller);
}

bool PlatformWindow::ShouldClose() const {
    return impl_ ? impl_->should_close : true;
}

void* PlatformWindow::GetNativeHandle() const {
    if (!impl_ || !impl_->created) return nullptr;
    if (impl_->native_handle.backend == ELinuxDisplayBackend::Headless) return nullptr;
    return &impl_->native_handle;
}

int PlatformWindow::Width() const {
    return impl_ ? impl_->width : 0;
}

int PlatformWindow::Height() const {
    return impl_ ? impl_->height : 0;
}

PlatformInputDiagnostics PlatformWindow::GetInputDiagnostics() const {
    PlatformInputDiagnostics d{};
    if (!impl_) return d;
    const bool live_display = (impl_->native_handle.backend == ELinuxDisplayBackend::Wayland ||
                               impl_->native_handle.backend == ELinuxDisplayBackend::Xlib);
    d.raw_mouse_registered = live_display;
    d.raw_keyboard_registered = live_display;
    d.raw_gamepad_registered = impl_->js_scan_ready;
    d.xinput_loaded = false;
    d.wgi_available = false;
    d.connected_gamepads = impl_->connected_gamepads;
    d.hotplug_events = impl_->hotplug_events;
    return d;
}

void* CreateOffscreenMetalLayer(int /*width*/, int /*height*/) {
    return nullptr;
}

void DestroyOffscreenMetalLayer(void* /*layer*/) {}

} // namespace ooovio

#endif
