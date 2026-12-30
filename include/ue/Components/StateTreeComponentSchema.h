#pragma once

#include "CoreMinimal.h"

struct UStruct;

class UStateTreeSchema : public UObject {
    OOOVIO_DECLARE_CLASS(UStateTreeSchema, UObject, StateTreeModule)
public:
    virtual bool IsStructAllowed(const UScriptStruct* InScriptStruct) const {
        (void)InScriptStruct;
        return false;
    }

    virtual bool IsClassAllowed(const UClass* InScriptStruct) const {
        (void)InScriptStruct;
        return false;
    }

    virtual bool IsExternalItemAllowed(const UStruct& InStruct) const {
        (void)InStruct;
        return true;
    }
};

class UStateTreeComponentSchema : public UStateTreeSchema {
    OOOVIO_DECLARE_CLASS(UStateTreeComponentSchema, UStateTreeSchema, GameplayStateTreeModule)
public:
    UClass* ContextActorClass = nullptr;

    virtual bool IsStructAllowed(const UScriptStruct* InScriptStruct) const override {
        return Super::IsStructAllowed(InScriptStruct);
    }
};
