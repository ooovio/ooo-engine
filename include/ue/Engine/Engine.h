#pragma once

#include "CoreMinimal.h"
#include "Engine/Font.h"

#ifndef OOOVIO_ECVF_DEFINED
#define OOOVIO_ECVF_DEFINED 1
enum EConsoleVariableFlags : uint32 {
    ECVF_Default              = 0x00000000u,
    ECVF_Cheat                = 0x00000004u,
    ECVF_SetByProjectSetting  = 0x02000000u,
    ECVF_SetByCode            = 0x04000000u
};
#endif

class IConsoleVariable {
public:
    virtual ~IConsoleVariable() = default;
    virtual void Set(int32 InValue, uint32 SetBy = ECVF_SetByCode) = 0;
    virtual void Set(float InValue, uint32 SetBy = ECVF_SetByCode) = 0;
    virtual void Set(const TCHAR* InValue, uint32 SetBy = ECVF_SetByCode) = 0;
    virtual int32 GetInt() const = 0;
    virtual float GetFloat() const = 0;
    virtual FString GetString() const = 0;
};

class IConsoleManager {
public:
    static IConsoleManager& Get();
    IConsoleVariable* FindConsoleVariable(const TCHAR* Name);
    IConsoleVariable* RegisterConsoleVariable(const TCHAR* Name, int32 DefaultValue);
    IConsoleVariable* RegisterConsoleVariable(const TCHAR* Name, float DefaultValue);
};

struct FOnScreenDebugMessage {
    uint64 Key = 0;
    float TimeRemaining = 0.f;
    FColor DisplayColor = FColor::White;
    FString Message;
};

class UEngine : public UObject {
    OOOVIO_DECLARE_CLASS(UEngine, UObject, Engine)
public:
    UFont* LargeFont = nullptr;
    TArray<FOnScreenDebugMessage> OnScreenMessages;

    UEngine();

    UFont* GetLargeFont() const { return LargeFont; }
    void AddOnScreenDebugMessage(uint64 Key, float TimeToDisplay, FColor DisplayColor, const FString& DebugMessage);
    void TickDebugMessages(float DeltaSeconds);
    void PauseGarbageCollection() {}
    void ResumeGarbageCollection() {}
};

#if defined(_WIN32) && defined(ooovio_EXPORTS)
extern __declspec(dllexport) UEngine* GEngine;
#elif defined(_WIN32)
extern __declspec(dllimport) UEngine* GEngine;
#else
extern UEngine* GEngine;
#endif
