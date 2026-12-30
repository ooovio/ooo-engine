#pragma once

#include "CoreMinimal.h"
#include "UObject/Object.h"

class UInterface : public UObject {
    OOOVIO_DECLARE_CLASS(UInterface, UObject, CoreUObject)
};

class IInterface {
public:
    virtual ~IInterface() = default;
};

template <typename InterfaceType>
class TScriptInterface {
public:
    TScriptInterface() = default;
    TScriptInterface(std::nullptr_t) : ObjectPointer(nullptr), InterfacePointer(nullptr) {}

    TScriptInterface(UObject* InObject) : ObjectPointer(InObject) {
        InterfacePointer = InObject ? dynamic_cast<InterfaceType*>(InObject) : nullptr;
    }

    TScriptInterface(InterfaceType* InInterface) : InterfacePointer(InInterface) {
        ObjectPointer = InInterface ? dynamic_cast<UObject*>(InInterface) : nullptr;
    }

    template <typename U, typename = std::enable_if_t<std::is_base_of_v<UObject, U> && std::is_base_of_v<InterfaceType, U>>>
    TScriptInterface(U* InObj) : ObjectPointer(InObj), InterfacePointer(InObj) {}

    void SetObject(UObject* InObject) {
        ObjectPointer = InObject;
        InterfacePointer = InObject ? dynamic_cast<InterfaceType*>(InObject) : nullptr;
    }

    void SetInterface(InterfaceType* InInterface) {
        InterfacePointer = InInterface;
        ObjectPointer = InInterface ? dynamic_cast<UObject*>(InInterface) : nullptr;
    }

    UObject* GetObject() const { return ObjectPointer; }
    InterfaceType* GetInterface() const { return InterfacePointer; }

    InterfaceType* operator->() const { return InterfacePointer; }
    InterfaceType& operator*() const { return *InterfacePointer; }
    explicit operator bool() const { return InterfacePointer != nullptr && ObjectPointer != nullptr; }

    bool operator==(const TScriptInterface& O) const {
        return ObjectPointer == O.ObjectPointer && InterfacePointer == O.InterfacePointer;
    }
    bool operator!=(const TScriptInterface& O) const { return !(*this == O); }
    bool operator==(std::nullptr_t) const { return InterfacePointer == nullptr; }
    bool operator!=(std::nullptr_t) const { return InterfacePointer != nullptr; }

private:
    UObject* ObjectPointer = nullptr;
    InterfaceType* InterfacePointer = nullptr;
};
