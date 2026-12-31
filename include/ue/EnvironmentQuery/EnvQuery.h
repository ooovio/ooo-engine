#pragma once

#include "CoreMinimal.h"
#include "EnvironmentQuery/EnvQueryTypes.h"
#include "ooo/vio_ai_ext.h"

class UEnvQuery : public UObject {
    OOO_DECLARE_CLASS(UEnvQuery, UObject, AIModule)
public:
    ooo::Uuid7 QueryId;
    FName QueryName = NAME_None;
    FEQSQuerySpec QuerySpec;

    UEnvQuery() : QueryId(ooo::Uuid7::New()) {}

    FName GetQueryName() const {
        return QueryName.IsNone() ? GetFName() : QueryName;
    }
};
