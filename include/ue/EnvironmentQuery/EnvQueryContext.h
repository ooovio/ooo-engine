#pragma once

#include "CoreMinimal.h"
#include "EnvironmentQuery/EnvQueryTypes.h"

class UEnvQueryContext : public UObject {
    OOO_DECLARE_CLASS(UEnvQueryContext, UObject, AIModule)
public:
    virtual void ProvideContext(FEnvQueryInstance& QueryInstance, FEnvQueryContextData& ContextData) const {
        (void)QueryInstance;
        (void)ContextData;
    }
};
