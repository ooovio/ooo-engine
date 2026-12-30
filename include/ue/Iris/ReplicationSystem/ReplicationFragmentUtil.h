#pragma once

#include "CoreMinimal.h"

namespace UE::Net {

#ifndef OOOVIO_EFRAGMENT_REGISTRATION_FLAGS_DEFINED
#define OOOVIO_EFRAGMENT_REGISTRATION_FLAGS_DEFINED
enum class EFragmentRegistrationFlags : uint32 {
    None = 0u,
    InitializeDefaultStateFromClassDefaults = 1u << 0,
    SkipRegisteringPropertyReplicationFragments = 1u << 1,
    AllowFastDestroy = 1u << 2
};
#endif

inline constexpr EFragmentRegistrationFlags operator|(EFragmentRegistrationFlags A,
                                                      EFragmentRegistrationFlags B) {
    return static_cast<EFragmentRegistrationFlags>(static_cast<uint32>(A) | static_cast<uint32>(B));
}

inline constexpr EFragmentRegistrationFlags operator&(EFragmentRegistrationFlags A,
                                                      EFragmentRegistrationFlags B) {
    return static_cast<EFragmentRegistrationFlags>(static_cast<uint32>(A) & static_cast<uint32>(B));
}

inline EFragmentRegistrationFlags& operator|=(EFragmentRegistrationFlags& A,
                                              EFragmentRegistrationFlags B) {
    A = A | B;
    return A;
}

inline constexpr bool EnumHasAnyFlags(EFragmentRegistrationFlags Flags,
                                      EFragmentRegistrationFlags Contains) {
    return (static_cast<uint32>(Flags) & static_cast<uint32>(Contains)) != 0u;
}

class FReplicationFragment {
public:
    ooovio::Uuid7 FragmentId;
    UObject* OwnerObject = nullptr;
    EFragmentRegistrationFlags RegistrationFlags = EFragmentRegistrationFlags::None;

    FReplicationFragment() : FragmentId(ooovio::Uuid7::New()) {}
    virtual ~FReplicationFragment() = default;
};

class FFragmentRegistrationContext {
public:
    TArray<FReplicationFragment*> RegisteredFragments;
    TArray<ooovio::Uuid7> RegisteredObjectIds;
    EFragmentRegistrationFlags Flags = EFragmentRegistrationFlags::None;

    void RegisterReplicationFragment(FReplicationFragment* Fragment, const UObject* Owner = nullptr) {
        if (Fragment) {
            RegisteredFragments.Add(Fragment);
        }
        if (Owner) {
            RegisteredObjectIds.AddUnique(Owner->GetObjectId());
        }
    }

    int32 NumRegisteredFragments() const { return RegisteredFragments.Num(); }
};

class FReplicationFragmentUtil {
public:
    static uint32 CreateAndRegisterFragmentsForObject(
        UObject* Object,
        FFragmentRegistrationContext& Context,
        EFragmentRegistrationFlags RegistrationFlags = EFragmentRegistrationFlags::None,
        TArray<FReplicationFragment*>* OutCreatedFragments = nullptr) {
        (void)OutCreatedFragments;
        if (!Object) return 0u;
        Context.Flags |= RegistrationFlags;
        Context.RegisteredObjectIds.AddUnique(Object->GetObjectId());
        return 1u;
    }
};

} // namespace UE::Net
