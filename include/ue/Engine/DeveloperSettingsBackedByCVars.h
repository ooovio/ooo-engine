#pragma once

#include "Engine/DeveloperSettings.h"

class UDeveloperSettingsBackedByCVars : public UDeveloperSettings {
    OOOVIO_DECLARE_CLASS(UDeveloperSettingsBackedByCVars, UDeveloperSettings, DeveloperSettings)
public:
    virtual void PostInitProperties() override {
        Super::PostInitProperties();
    }
};
