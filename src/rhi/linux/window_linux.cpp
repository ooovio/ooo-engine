#if !defined(_WIN32) && !defined(__APPLE__)

#include "ooovio/window.h"

#include <algorithm>

namespace ooovio {

struct PlatformWindow::Impl {
    int width = 0;
    int height = 0;
    bool created = false;
    bool headless = true;
    bool should_close = false;
};

PlatformWindow::PlatformWindow() : impl_(new Impl()) {}

PlatformWindow::~PlatformWindow() {
    Destroy();
    delete impl_;
    impl_ = nullptr;
}

bool PlatformWindow::Create(const std::string& /*title*/, int width, int height, bool headless) {
    if (!impl_) return false;
    impl_->width = std::max(1, width);
    impl_->height = std::max(1, height);
    impl_->headless = headless;
    impl_->should_close = false;
    impl_->created = true;
    return true;
}

void PlatformWindow::Destroy() {
    if (!impl_) return;
    impl_->created = false;
    impl_->should_close = true;
}

void PlatformWindow::PumpEvents(APlayerController* /*controller*/) {
    // Headless Linux stub; native Wayland/X11 event pumping is tracked separately.
}

bool PlatformWindow::ShouldClose() const {
    return impl_ ? impl_->should_close : true;
}

void* PlatformWindow::GetNativeHandle() const {
    return nullptr;
}

int PlatformWindow::Width() const {
    return impl_ ? impl_->width : 0;
}

int PlatformWindow::Height() const {
    return impl_ ? impl_->height : 0;
}

PlatformInputDiagnostics PlatformWindow::GetInputDiagnostics() const {
    return {};
}

void* CreateOffscreenMetalLayer(int /*width*/, int /*height*/) {
    return nullptr;
}

void DestroyOffscreenMetalLayer(void* /*layer*/) {}

} // namespace ooovio

#endif
