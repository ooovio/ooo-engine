#pragma once

#include "CoreMinimal.h"

enum class EDataValidationResult : uint8 {
    Invalid = 0,
    Valid = 1,
    NotValidated = 2
};

class FDataValidationContext {
public:
    void AddError(const FText& ErrorMessage) {
        Errors.Add(ErrorMessage);
    }

    void AddWarning(const FText& WarningMessage) {
        Warnings.Add(WarningMessage);
    }

    void AddMessage(const FText& Message) {
        Messages.Add(Message);
    }

    int32 GetNumErrors() const { return Errors.Num(); }
    int32 GetNumWarnings() const { return Warnings.Num(); }
    const TArray<FText>& GetErrors() const { return Errors; }
    const TArray<FText>& GetWarnings() const { return Warnings; }
    const TArray<FText>& GetMessages() const { return Messages; }

    void Reset() {
        Errors.Empty();
        Warnings.Empty();
        Messages.Empty();
    }

private:
    TArray<FText> Errors;
    TArray<FText> Warnings;
    TArray<FText> Messages;
};
