#include "ooo/window.h"

#define FVector Carbon_FVector
#import <Cocoa/Cocoa.h>
#import <CoreGraphics/CoreGraphics.h>
#import <GameController/GameController.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#undef FVector

#include <algorithm>
#include <cmath>

namespace ooo {

namespace {

FKey MapMacKeyCode(unsigned short kc) {
    switch (kc) {
        case 0:  return EKeys::A;
        case 1:  return EKeys::S;
        case 2:  return EKeys::D;
        case 3:  return EKeys::F;
        case 4:  return EKeys::H;
        case 5:  return EKeys::G;
        case 6:  return EKeys::Z;
        case 7:  return EKeys::X;
        case 8:  return EKeys::C;
        case 9:  return EKeys::V;
        case 11: return EKeys::B;
        case 12: return EKeys::Q;
        case 13: return EKeys::W;
        case 14: return EKeys::E;
        case 15: return EKeys::R;
        case 16: return EKeys::Y;
        case 17: return EKeys::T;
        case 18: return EKeys::One;
        case 19: return EKeys::Two;
        case 20: return EKeys::Three;
        case 21: return EKeys::Four;
        case 22: return EKeys::Six;
        case 23: return EKeys::Five;
        case 24: return EKeys::Equals;
        case 25: return EKeys::Nine;
        case 26: return EKeys::Seven;
        case 27: return EKeys::Hyphen;
        case 28: return EKeys::Eight;
        case 29: return EKeys::Zero;
        case 31: return EKeys::O;
        case 32: return EKeys::U;
        case 34: return EKeys::I;
        case 35: return EKeys::P;
        case 36: return EKeys::Enter;
        case 37: return EKeys::L;
        case 38: return EKeys::J;
        case 40: return EKeys::K;
        case 45: return EKeys::N;
        case 46: return EKeys::M;
        case 48: return EKeys::Tab;
        case 49: return EKeys::SpaceBar;
        case 53: return EKeys::Escape;
        case 56: return EKeys::LeftShift;
        case 60: return EKeys::RightShift;
        case 116: return EKeys::PageUp;
        case 121: return EKeys::PageDown;
        case 123: return EKeys::Left;
        case 124: return EKeys::Right;
        case 125: return EKeys::Down;
        case 126: return EKeys::Up;
        default: return EKeys::Invalid;
    }
}

} // namespace

struct PlatformWindow::Impl {
    bool headless = true;
    bool should_close = false;
    bool cursor_captured = false;
    bool escape_released_cursor = false;
    bool prev_shift_down = false;
    GamepadPrevState gp_prev{};
    int width = 1280;
    int height = 720;
    CGFloat contents_scale = 1.0;
    uint32_t hotplug_events = 0u;
    NSWindow* window = nil;
    CAMetalLayer* metal_layer = nil;
    id<NSObject> gp_connect_observer = nil;
    id<NSObject> gp_disconnect_observer = nil;

    void SetCursorCaptured(bool capture) {
        if (headless || cursor_captured == capture) return;
        cursor_captured = capture;
        if (capture) {
            CGAssociateMouseAndMouseCursorPosition(false);
            [NSCursor hide];
        } else {
            CGAssociateMouseAndMouseCursorPosition(true);
            [NSCursor unhide];
        }
    }
};

PlatformWindow::PlatformWindow() : impl_(new Impl()) {}
PlatformWindow::~PlatformWindow() {
    Destroy();
    delete impl_;
}

bool PlatformWindow::Create(const std::string& title, int width, int height, bool headless) {
    impl_->headless = headless;
    impl_->width = std::max(1, width);
    impl_->height = std::max(1, height);
    impl_->should_close = false;
    impl_->cursor_captured = false;
    impl_->escape_released_cursor = false;
    impl_->prev_shift_down = false;
    impl_->contents_scale = 1.0;

    @autoreleasepool {
        if (NSClassFromString(@"GCController") != nil && !impl_->gp_connect_observer) {
            Impl* raw_impl = impl_;
            impl_->gp_connect_observer = [[NSNotificationCenter defaultCenter]
                addObserverForName:GCControllerDidConnectNotification
                            object:nil
                             queue:nil
                        usingBlock:^(NSNotification*) {
                            if (raw_impl) raw_impl->hotplug_events++;
                        }];
            impl_->gp_disconnect_observer = [[NSNotificationCenter defaultCenter]
                addObserverForName:GCControllerDidDisconnectNotification
                            object:nil
                             queue:nil
                        usingBlock:^(NSNotification*) {
                            if (raw_impl) raw_impl->hotplug_events++;
                        }];
        }
    }
    if (headless) return true;

    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        NSRect frame = NSMakeRect(100, 100, impl_->width, impl_->height);
        NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                  NSWindowStyleMaskResizable | NSWindowStyleMaskMiniaturizable;
        impl_->window = [[NSWindow alloc] initWithContentRect:frame
                                                    styleMask:style
                                                      backing:NSBackingStoreBuffered
                                                        defer:NO];
        if (!impl_->window) return false;
        [impl_->window setReleasedWhenClosed:NO];
        [impl_->window setAcceptsMouseMovedEvents:YES];
        [impl_->window setTitle:[NSString stringWithUTF8String:title.c_str()]];

        NSView* view = [impl_->window contentView];
        impl_->metal_layer = [CAMetalLayer layer];
        CGFloat scale = [impl_->window backingScaleFactor];
        if (scale < 1.0) scale = 1.0;
        impl_->contents_scale = scale;
        impl_->metal_layer.contentsScale = scale;
        impl_->metal_layer.framebufferOnly = YES;
        NSRect backing = [view convertRectToBacking:[view bounds]];
        impl_->width = std::max(1, static_cast<int>(std::llround(backing.size.width)));
        impl_->height = std::max(1, static_cast<int>(std::llround(backing.size.height)));
        impl_->metal_layer.drawableSize = CGSizeMake(impl_->width, impl_->height);
        // AppKit layer-hosting contract: setLayer: MUST precede setWantsLayer:YES (Issue #65)
        [view setLayer:impl_->metal_layer];
        [view setWantsLayer:YES];

        [impl_->window makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
        return true;
    }
}

void PlatformWindow::Destroy() {
    @autoreleasepool {
        if (impl_) {
            impl_->SetCursorCaptured(false);
            if (impl_->gp_connect_observer) {
                [[NSNotificationCenter defaultCenter] removeObserver:impl_->gp_connect_observer];
                impl_->gp_connect_observer = nil;
            }
            if (impl_->gp_disconnect_observer) {
                [[NSNotificationCenter defaultCenter] removeObserver:impl_->gp_disconnect_observer];
                impl_->gp_disconnect_observer = nil;
            }
        }
        if (impl_->window) {
            [impl_->window close];
            impl_->window = nil;
        }
        impl_->metal_layer = nil;
    }
}

void PlatformWindow::PumpEvents(APlayerController* pc) {
    if (impl_->headless || !impl_->window) {
        if (pc) {
            pc->ViewportWidth = impl_->width;
            pc->ViewportHeight = impl_->height;
        }
        return;
    }

    @autoreleasepool {
        if (![impl_->window isVisible]) {
            impl_->SetCursorCaptured(false);
            impl_->should_close = true;
            return;
        }

        // Track live window resize & Retina backing pixel scale
        NSView* view = [impl_->window contentView];
        CGFloat scale = [impl_->window backingScaleFactor];
        if (scale < 1.0) scale = 1.0;
        NSRect bounds = [view bounds];
        NSRect backing = [view convertRectToBacking:bounds];
        int bw = std::max(1, static_cast<int>(std::llround(backing.size.width)));
        int bh = std::max(1, static_cast<int>(std::llround(backing.size.height)));
        if (bw != impl_->width || bh != impl_->height || std::fabs(scale - impl_->contents_scale) > 0.001) {
            impl_->width = bw;
            impl_->height = bh;
            impl_->contents_scale = scale;
            impl_->metal_layer.contentsScale = scale;
            impl_->metal_layer.drawableSize = CGSizeMake(bw, bh);
        }
        if (pc) {
            pc->ViewportWidth = impl_->width;
            pc->ViewportHeight = impl_->height;
        }

        // Sync FPS mouse capture cleanly with window focus and APlayerController::bShowMouseCursor
        bool key_window = ([impl_->window isKeyWindow] == YES);
        if (!key_window || (pc && pc->bShowMouseCursor)) {
            impl_->SetCursorCaptured(false);
        } else if (pc && !pc->bShowMouseCursor && !impl_->escape_released_cursor) {
            impl_->SetCursorCaptured(true);
        }

        NSEvent* ev = nil;
        while ((ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                        untilDate:[NSDate distantPast]
                                           inMode:NSDefaultRunLoopMode
                                          dequeue:YES]) != nil) {
            if (ev.type == NSEventTypeKeyDown && (ev.modifierFlags & NSEventModifierFlagCommand) != 0 && ev.keyCode == 12) {
                // Cmd+Q clean exit
                impl_->SetCursorCaptured(false);
                impl_->should_close = true;
                break;
            }
            if (pc) {
                switch (ev.type) {
                    case NSEventTypeKeyDown: {
                        FKey k = MapMacKeyCode(ev.keyCode);
                        if (k == EKeys::Escape && !pc->bShowMouseCursor) {
                            impl_->escape_released_cursor = true;
                            impl_->SetCursorCaptured(false);
                        }
                        if (k.IsValid()) pc->OnKeyDown(k);
                        break;
                    }
                    case NSEventTypeKeyUp: {
                        FKey k = MapMacKeyCode(ev.keyCode);
                        if (k.IsValid()) pc->OnKeyUp(k);
                        break;
                    }
                    case NSEventTypeFlagsChanged: {
                        bool shift_now = (ev.modifierFlags & NSEventModifierFlagShift) != 0;
                        if (shift_now != impl_->prev_shift_down) {
                            impl_->prev_shift_down = shift_now;
                            if (shift_now) pc->OnKeyDown(EKeys::LeftShift);
                            else pc->OnKeyUp(EKeys::LeftShift);
                        }
                        break;
                    }
                    case NSEventTypeLeftMouseDown:
                        if (!pc->bShowMouseCursor && key_window) {
                            impl_->escape_released_cursor = false;
                            impl_->SetCursorCaptured(true);
                        }
                        pc->OnKeyDown(EKeys::LeftMouseButton);
                        break;
                    case NSEventTypeLeftMouseUp:
                        pc->OnKeyUp(EKeys::LeftMouseButton);
                        break;
                    case NSEventTypeRightMouseDown:
                        pc->OnKeyDown(EKeys::RightMouseButton);
                        break;
                    case NSEventTypeRightMouseUp:
                        pc->OnKeyUp(EKeys::RightMouseButton);
                        break;
                    case NSEventTypeMouseMoved:
                    case NSEventTypeLeftMouseDragged:
                    case NSEventTypeRightMouseDragged: {
                        NSPoint p = ev.locationInWindow;
                        pc->MouseX = static_cast<float>(p.x * scale);
                        pc->MouseY = static_cast<float>((bounds.size.height - p.y) * scale);
                        pc->MouseDeltaX += static_cast<float>(ev.deltaX);
                        pc->MouseDeltaY += static_cast<float>(ev.deltaY);
                        break;
                    }
                    case NSEventTypeScrollWheel:
                        if (ev.scrollingDeltaY > 0.1) pc->OnKeyDown(EKeys::MouseScrollUp);
                        else if (ev.scrollingDeltaY < -0.1) pc->OnKeyDown(EKeys::MouseScrollDown);
                        break;
                    default: break;
                }
            }
            [NSApp sendEvent:ev];
        }

        // Poll connected macOS GameController gamepads (Xbox / PlayStation / MFi)
        if (pc) {
            GamepadInputState gp{};
            if (NSClassFromString(@"GCController") != nil) {
                for (GCController* ctrl in [GCController controllers]) {
                    GCExtendedGamepad* pad = ctrl.extendedGamepad;
                    if (!pad) continue;
                    gp.left_x = pad.leftThumbstick.xAxis.value;
                    gp.left_y = pad.leftThumbstick.yAxis.value;
                    gp.right_x = pad.rightThumbstick.xAxis.value;
                    gp.right_y = pad.rightThumbstick.yAxis.value;
                    gp.left_trigger = pad.leftTrigger.value;
                    gp.right_trigger = pad.rightTrigger.value;
                    gp.face_bottom = (pad.buttonA.isPressed == YES);
                    gp.face_right = (pad.buttonB.isPressed == YES);
                    gp.face_left = (pad.buttonX.isPressed == YES);
                    gp.face_top = (pad.buttonY.isPressed == YES);
                    break;
                }
            }
            ApplyGamepadStateToPlayerController(pc, gp, impl_->gp_prev);
        }
    }
}

bool PlatformWindow::ShouldClose() const { return impl_->should_close; }
void* PlatformWindow::GetNativeHandle() const { return (__bridge void*)impl_->metal_layer; }
int PlatformWindow::Width() const { return impl_->width; }
int PlatformWindow::Height() const { return impl_->height; }

PlatformInputDiagnostics PlatformWindow::GetInputDiagnostics() const {
    PlatformInputDiagnostics d{};
    if (!impl_) return d;
    @autoreleasepool {
        const bool live_window = (!impl_->headless && impl_->window != nil);
        d.raw_mouse_registered = live_window;
        d.raw_keyboard_registered = live_window;
        const bool has_gc = (NSClassFromString(@"GCController") != nil);
        d.raw_gamepad_registered = has_gc;
        d.xinput_loaded = false;
        d.wgi_available = false;
        d.connected_gamepads = has_gc ? static_cast<uint32_t>([[GCController controllers] count]) : 0u;
        d.hotplug_events = impl_->hotplug_events;
    }
    return d;
}

void* CreateOffscreenMetalLayer(int width, int height) {
    @autoreleasepool {
        CAMetalLayer* layer = [CAMetalLayer layer];
        layer.device = MTLCreateSystemDefaultDevice();
        layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        layer.framebufferOnly = YES;
        layer.contentsScale = 1.0;
        layer.drawableSize = CGSizeMake(std::max(1, width), std::max(1, height));
        layer.bounds = CGRectMake(0, 0, std::max(1, width), std::max(1, height));
        return (__bridge_retained void*)layer;
    }
}

void DestroyOffscreenMetalLayer(void* layer) {
    if (!layer) return;
    @autoreleasepool {
        CAMetalLayer* owned = (__bridge_transfer CAMetalLayer*)layer;
        (void)owned;
    }
}

} // namespace ooo
