#pragma once

#include <utility>

namespace ooovio_detail {
template <typename Fn>
struct ScopeGuard {
    Fn Func;
    bool Active = true;
    explicit ScopeGuard(Fn&& F) : Func(std::move(F)) {}
    ~ScopeGuard() { if (Active) Func(); }
    ScopeGuard(const ScopeGuard&) = delete;
    ScopeGuard& operator=(const ScopeGuard&) = delete;
};

struct ScopeGuardHelper {};
template <typename Fn>
ScopeGuard<Fn> operator+(ScopeGuardHelper, Fn&& F) {
    return ScopeGuard<Fn>(std::forward<Fn>(F));
}
} // namespace ooovio_detail

#define OOOVIO_SCOPE_CAT_IMPL(a, b) a##b
#define OOOVIO_SCOPE_CAT(a, b) OOOVIO_SCOPE_CAT_IMPL(a, b)
#define ON_SCOPE_EXIT const auto OOOVIO_SCOPE_CAT(ooovio_scope_exit_, __LINE__) = ::ooovio_detail::ScopeGuardHelper{} + [&]()
