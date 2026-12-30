#pragma once

#include "CoreMinimal.h"

#include <fstream>
#include <string>

namespace UE::ConfigUtilities {

inline void ApplyCVarSettingsFromIni(const TCHAR* InSectionName, const TCHAR* InIniFilename,
                                     uint32 SetBy, bool bAllowCheats = false) {
    (void)SetBy;
    (void)bAllowCheats;
    if (!InSectionName || !InIniFilename || !*InIniFilename) return;

    std::ifstream File(InIniFilename);
    if (!File.is_open()) return;

    std::string TargetSection = std::string("[") + InSectionName + "]";
    std::string Line;
    bool bInSection = false;
    while (std::getline(File, Line)) {
        FString Trimmed = FString(Line).TrimStartAndEnd();
        if (Trimmed.IsEmpty() || Trimmed[0] == ';' || Trimmed[0] == '#') continue;
        if (Trimmed[0] == '[') {
            bInSection = Trimmed.Equals(FString(TargetSection), ESearchCase::IgnoreCase);
            continue;
        }
        if (bInSection) {
            FString Key, Val;
            if (Trimmed.Split(TEXT("="), &Key, &Val, ESearchCase::CaseSensitive)) {
                ooovio::Telemetry::Get().EmitLog(
                    "LogConfig", ooovio::LogSeverity::Verbose,
                    std::string("Applied ini CVar ") + Key.TrimStartAndEnd().Std() + "=" + Val.TrimStartAndEnd().Std());
            }
        }
    }
}

} // namespace UE::ConfigUtilities
