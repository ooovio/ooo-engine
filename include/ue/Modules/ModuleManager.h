#pragma once

#include "CoreMinimal.h"

class IModuleInterface {
public:
    virtual ~IModuleInterface() = default;
    virtual void StartupModule() {}
    virtual void ShutdownModule() {}
};

class FDefaultGameModuleImpl : public IModuleInterface {};

class FModuleManager {
public:
    static FModuleManager& Get() {
        static FModuleManager Inst;
        return Inst;
    }
    template <typename TModuleInterface>
    static TModuleInterface& LoadModuleChecked(const FName InModuleName) {
        (void)InModuleName;
        static TModuleInterface Instance;
        return Instance;
    }
    template <typename TModuleInterface>
    static TModuleInterface* GetModulePtr(const FName InModuleName) {
        return &LoadModuleChecked<TModuleInterface>(InModuleName);
    }
};

#define IMPLEMENT_PRIMARY_GAME_MODULE(ModuleImplClass, ModuleName, DEPRECATED_GameName) \
    extern "C" DLLEXPORT IModuleInterface* ooovio_create_primary_module() { \
        static ModuleImplClass Instance; \
        return &Instance; \
    } \
    extern "C" DLLEXPORT const char* ooovio_primary_module_name() { \
        return #ModuleName; \
    }
