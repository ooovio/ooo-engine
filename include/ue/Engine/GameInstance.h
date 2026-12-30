#pragma once

#include "CoreMinimal.h"
#include "Subsystems/Subsystem.h"

class UGameInstance : public UObject {
    OOOVIO_DECLARE_CLASS(UGameInstance, UObject, Engine)
public:
    FSubsystemCollection SubsystemCollection;

    virtual void Init() {}
    virtual void Shutdown() { SubsystemCollection.DeinitializeAll(); }
    virtual void OnWorldChanged(UWorld* OldWorld, UWorld* NewWorld) {
        (void)OldWorld; (void)NewWorld;
    }

    template <typename T>
    T* GetSubsystem() {
        return SubsystemCollection.GetOrCreateSubsystem<T>(this);
    }

    template <typename T>
    static T* GetSubsystem(const UGameInstance* GameInstance) {
        return GameInstance ? const_cast<UGameInstance*>(GameInstance)->GetSubsystem<T>() : nullptr;
    }
};

inline UGameInstance* UGameInstanceSubsystem::GetGameInstance() const {
    return Cast<UGameInstance>(GetOuter());
}
