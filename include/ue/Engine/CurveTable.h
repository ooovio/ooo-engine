#pragma once

#include "CoreMinimal.h"
#include "Curves/CurveFloat.h"

#include <unordered_map>

class UCurveTable : public UObject {
    OOOVIO_DECLARE_CLASS(UCurveTable, UObject, Engine)
public:
    std::unordered_map<std::string, FRichCurve> RowMap;

    FRichCurve* FindCurve(FName RowName, const TCHAR* ContextString = nullptr, bool bWarnIfNotFound = true) {
        (void)ContextString; (void)bWarnIfNotFound;
        auto it = RowMap.find(RowName.ToString().Std());
        return it != RowMap.end() ? &it->second : nullptr;
    }

    const FRichCurve* FindCurve(FName RowName, const TCHAR* ContextString = nullptr, bool bWarnIfNotFound = true) const {
        (void)ContextString; (void)bWarnIfNotFound;
        auto it = RowMap.find(RowName.ToString().Std());
        return it != RowMap.end() ? &it->second : nullptr;
    }

    void AddCurve(FName RowName, const FRichCurve& Curve) {
        RowMap[RowName.ToString().Std()] = Curve;
    }
};

struct FCurveTableRowHandle {
    const UCurveTable* CurveTable = nullptr;
    FName RowName = NAME_None;

    bool IsNull() const { return CurveTable == nullptr || RowName.IsNone(); }

    bool Eval(float XValue, float* YValueOut, const FString& ContextString = FString()) const {
        (void)ContextString;
        if (!CurveTable || RowName.IsNone()) return false;
        const FRichCurve* C = CurveTable->FindCurve(RowName);
        if (!C) return false;
        if (YValueOut) *YValueOut = C->Eval(XValue);
        return true;
    }
};
