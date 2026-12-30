#pragma once

#include "GameplayTagContainer.h"

struct FNativeGameplayTag {
    const char* PluginName = nullptr;
    const char* ModuleName = nullptr;
    const char* TagName = nullptr;
    const char* Comment = nullptr;
    mutable FGameplayTag CachedTag;
    mutable bool bInitialized = false;

    FNativeGameplayTag() = default;

    FNativeGameplayTag(const char* InPluginName, const char* InModuleName, const char* InTagName, const char* InComment = "")
        : PluginName(InPluginName), ModuleName(InModuleName), TagName(InTagName), Comment(InComment) {}

    FGameplayTag GetTag() const {
        if (!bInitialized) {
            CachedTag = (TagName && *TagName) ? FGameplayTag::RequestTag(TagName) : FGameplayTag();
            bInitialized = true;
        }
        return CachedTag;
    }

    operator FGameplayTag() const { return GetTag(); }

    bool operator==(const FGameplayTag& Other) const { return GetTag() == Other; }
    bool operator!=(const FGameplayTag& Other) const { return GetTag() != Other; }
    bool operator==(const FNativeGameplayTag& Other) const { return GetTag() == Other.GetTag(); }
    bool operator!=(const FNativeGameplayTag& Other) const { return GetTag() != Other.GetTag(); }
};

#define UE_DECLARE_GAMEPLAY_TAG_EXTERN(TagName) \
    extern FNativeGameplayTag TagName

#define UE_DEFINE_GAMEPLAY_TAG(TagName, Tag) \
    FNativeGameplayTag TagName("", "", Tag, "")

#define UE_DEFINE_GAMEPLAY_TAG_STATIC(TagName, Tag) \
    static FNativeGameplayTag TagName("", "", Tag, "")

#define UE_DEFINE_GAMEPLAY_TAG_COMMENT(TagName, Tag, Comment) \
    FNativeGameplayTag TagName("", "", Tag, Comment)
