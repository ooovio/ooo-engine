#pragma once

#include <utility>

namespace ooo_detail {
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
} // namespace ooo_detail

#define OOO_SCOPE_CAT_IMPL(a, b) a##b
#define OOO_SCOPE_CAT(a, b) OOO_SCOPE_CAT_IMPL(a, b)
#define ON_SCOPE_EXIT const auto OOO_SCOPE_CAT(ooo_scope_exit_, __LINE__) = ::ooo_detail::ScopeGuardHelper{} + [&]()
