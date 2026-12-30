#pragma once

#include "CoreMinimal.h"
#include "ooovio/vio_script_vm.h"

#include <vector>

class UVioScriptAsset;

class UVioScriptClass : public UClass {
public:
    UVioScriptAsset* VioScriptOwner = nullptr;

    UVioScriptClass() {
        ClassId = ooovio::Uuid7::New();
    }

    UFunction& AddScriptFunction(FName FuncName, TArray<uint8> Bytecode);
    UObject* Instantiate(UObject* Outer = nullptr);

    bool ExecuteEvent(UObject* Instance,
                      FName EventName,
                      ooovio::FVioScriptValue* OutReturn = nullptr,
                      const std::vector<ooovio::FVioScriptValue>& Args = {}) const;
};

class UVioScriptAsset : public UObject {
    OOOVIO_DECLARE_CLASS(UVioScriptAsset, UObject, Engine)
public:
    UClass* ParentClass = nullptr;
    TUniquePtr<UVioScriptClass> GeneratedClass;

    UVioScriptClass* Compile(const char* GeneratedClassName = nullptr);
    UVioScriptClass* GetGeneratedClass() const { return GeneratedClass.Get(); }
    UFunction* AddFunctionBytecode(FName FuncName, TArray<uint8> Bytecode);
};
