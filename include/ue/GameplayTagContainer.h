#pragma once

#include "GameFramework/GameplayFrameworkExt.h"

#include <functional>

inline uint32 GetTypeHash(const FGameplayTag& Tag) {
    return static_cast<uint32>(Tag.GetTagId().Hash());
}

namespace std {
template <>
struct hash<FGameplayTag> {
    size_t operator()(const FGameplayTag& Tag) const noexcept {
        return static_cast<size_t>(Tag.GetTagId().Hash());
    }
};
} // namespace std
