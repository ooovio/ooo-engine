#pragma once

#include "CoreMinimal.h"

class UDeveloperSettings : public UObject {
    OOOVIO_DECLARE_CLASS(UDeveloperSettings, UObject, DeveloperSettings)
public:
    FName CategoryName = NAME_None;
    FName SectionName = NAME_None;

    virtual FName GetContainerName() const { return FName(TEXT("Project")); }
    virtual FName GetCategoryName() const {
        return CategoryName.IsNone() ? FName(TEXT("Game")) : CategoryName;
    }
    virtual FName GetSectionName() const {
        return SectionName.IsNone() ? FName(*GetClass()->ClassName) : SectionName;
    }
    virtual void PostInitProperties() override {}
};
