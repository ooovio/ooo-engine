#pragma once

#include "CoreMinimal.h"
#include "ooo/vio_script_vm.h"

#include <vector>

class UVioScriptAsset;

class UVioScriptClass : public UClass {
public:
    UVioScriptAsset* VioScriptOwner = nullptr;

    UVioScriptClass() {
        ClassId = ooo::Uuid7::New();
    }

    UFunction& AddScriptFunction(FName FuncName, TArray<uint8> Bytecode);
    UObject* Instantiate(UObject* Outer = nullptr);

    bool ExecuteEvent(UObject* Instance,
                      FName EventName,
                      ooo::FVioScriptValue* OutReturn = nullptr,
                      const std::vector<ooo::FVioScriptValue>& Args = {}) const;
};

class UVioScriptAsset : public UObject {
    OOO_DECLARE_CLASS(UVioScriptAsset, UObject, Engine)
public:
    UClass* ParentClass = nullptr;
    TUniquePtr<UVioScriptClass> GeneratedClass;

    UVioScriptClass* Compile(const char* GeneratedClassName = nullptr);
    UVioScriptClass* GetGeneratedClass() const { return GeneratedClass.Get(); }
    UFunction* AddFunctionBytecode(FName FuncName, TArray<uint8> Bytecode);
};
