#pragma once

#include "CoreMinimal.h"
#include "EnvironmentQuery/EnvQueryTypes.h"
#include "ooovio/vio_ai_ext.h"

class UEnvQuery : public UObject {
    OOOVIO_DECLARE_CLASS(UEnvQuery, UObject, AIModule)
public:
    ooovio::Uuid7 QueryId;
    FName QueryName = NAME_None;
    FEQSQuerySpec QuerySpec;

    UEnvQuery() : QueryId(ooovio::Uuid7::New()) {}

    FName GetQueryName() const {
        return QueryName.IsNone() ? GetFName() : QueryName;
    }
};
