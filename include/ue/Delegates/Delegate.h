#pragma once

#include "CoreMinimal.h"

#include <cstring>
#include <functional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

// Modern v1018 Delegates & Multicast Delegates (UUIDv7-backed handles)

struct FDelegateHandle {
    ooovio::Uuid7 HandleId;

    bool IsValid() const { return HandleId.IsValid(); }
    void Reset() { HandleId = ooovio::Uuid7::Nil(); }
    bool operator==(const FDelegateHandle& O) const { return HandleId == O.HandleId; }
    bool operator!=(const FDelegateHandle& O) const { return HandleId != O.HandleId; }

    static FDelegateHandle GenerateNew() {
        FDelegateHandle h;
        h.HandleId = ooovio::Uuid7::New();
        return h;
    }
};

inline uint32 GetTypeHash(const FDelegateHandle& H) {
    return static_cast<uint32>(std::hash<ooovio::Uuid7>{}(H.HandleId));
}

namespace std {
template <>
struct hash<FDelegateHandle> {
    size_t operator()(const FDelegateHandle& H) const noexcept {
        return std::hash<ooovio::Uuid7>{}(H.HandleId);
    }
};
} // namespace std

template <typename Signature>
class TDelegate;

template <typename RetType, typename... Args>
class TDelegate<RetType(Args...)> {
public:
    bool IsBound() const {
        if (!static_cast<bool>(Func)) return false;
        if (BoundObjectId.IsValid()) {
            UObject* obj = ooovio::ObjectRegistry::Get().FindObjectById(BoundObjectId);
            if (!IsValid(obj)) return false;
        }
        return true;
    }

    void Unbind() {
        Func = nullptr;
        BoundObjectId = ooovio::Uuid7::Nil();
        Handle.Reset();
    }
    void Clear() { Unbind(); }

    FDelegateHandle GetHandle() const { return Handle; }

    template <typename Functor>
    void BindLambda(Functor&& F) {
        BoundObjectId = ooovio::Uuid7::Nil();
        Handle = FDelegateHandle::GenerateNew();
        Func = std::forward<Functor>(F);
    }

    template <typename... ParamTypes, typename... VarTypes>
    void BindStatic(RetType (*StaticFn)(Args..., ParamTypes...), VarTypes&&... Vars) {
        BoundObjectId = ooovio::Uuid7::Nil();
        Handle = FDelegateHandle::GenerateNew();
        auto Captured = std::make_tuple(std::forward<VarTypes>(Vars)...);
        Func = [StaticFn, Captured = std::move(Captured)](Args... args) -> RetType {
            return std::apply([&](const auto&... boundVars) -> RetType {
                return StaticFn(std::forward<Args>(args)..., boundVars...);
            }, Captured);
        };
    }

    template <typename ObjType, typename BaseType, typename... ParamTypes, typename... VarTypes,
              typename = std::enable_if_t<std::is_base_of_v<BaseType, ObjType>>>
    void BindRaw(ObjType* Obj, RetType (BaseType::*Method)(Args..., ParamTypes...), VarTypes&&... Vars) {
        BoundObjectId = ooovio::Uuid7::Nil();
        Handle = FDelegateHandle::GenerateNew();
        auto Captured = std::make_tuple(std::forward<VarTypes>(Vars)...);
        Func = [Obj, Method, Captured = std::move(Captured)](Args... args) -> RetType {
            return std::apply([&](const auto&... boundVars) -> RetType {
                return (Obj->*Method)(std::forward<Args>(args)..., boundVars...);
            }, Captured);
        };
    }

    template <typename ObjType, typename BaseType, typename... ParamTypes, typename... VarTypes,
              typename = std::enable_if_t<std::is_base_of_v<BaseType, ObjType>>>
    void BindRaw(const ObjType* Obj, RetType (BaseType::*Method)(Args..., ParamTypes...) const, VarTypes&&... Vars) {
        BoundObjectId = ooovio::Uuid7::Nil();
        Handle = FDelegateHandle::GenerateNew();
        auto Captured = std::make_tuple(std::forward<VarTypes>(Vars)...);
        Func = [Obj, Method, Captured = std::move(Captured)](Args... args) -> RetType {
            return std::apply([&](const auto&... boundVars) -> RetType {
                return (Obj->*Method)(std::forward<Args>(args)..., boundVars...);
            }, Captured);
        };
    }

    template <typename ObjType, typename BaseType, typename... ParamTypes, typename... VarTypes,
              typename = std::enable_if_t<std::is_base_of_v<BaseType, ObjType>>>
    void BindUObject(ObjType* Obj, RetType (BaseType::*Method)(Args..., ParamTypes...), VarTypes&&... Vars) {
        BoundObjectId = Obj ? Obj->GetObjectId() : ooovio::Uuid7::Nil();
        Handle = FDelegateHandle::GenerateNew();
        auto Captured = std::make_tuple(std::forward<VarTypes>(Vars)...);
        Func = [Obj, Method, Captured = std::move(Captured)](Args... args) -> RetType {
            return std::apply([&](const auto&... boundVars) -> RetType {
                return (Obj->*Method)(std::forward<Args>(args)..., boundVars...);
            }, Captured);
        };
    }

    template <typename ObjType, typename BaseType, typename... ParamTypes, typename... VarTypes,
              typename = std::enable_if_t<std::is_base_of_v<BaseType, ObjType>>>
    void BindUObject(const ObjType* Obj, RetType (BaseType::*Method)(Args..., ParamTypes...) const, VarTypes&&... Vars) {
        BoundObjectId = Obj ? Obj->GetObjectId() : ooovio::Uuid7::Nil();
        Handle = FDelegateHandle::GenerateNew();
        auto Captured = std::make_tuple(std::forward<VarTypes>(Vars)...);
        Func = [Obj, Method, Captured = std::move(Captured)](Args... args) -> RetType {
            return std::apply([&](const auto&... boundVars) -> RetType {
                return (Obj->*Method)(std::forward<Args>(args)..., boundVars...);
            }, Captured);
        };
    }

    template <typename ObjType, typename BaseType, typename = std::enable_if_t<std::is_base_of_v<BaseType, ObjType>>>
    void __Internal_BindDynamic(ObjType* Obj, RetType (BaseType::*Method)(Args...), const TCHAR* FuncName) {
        (void)FuncName;
        BindUObject(Obj, Method);
    }

    template <typename Functor>
    static TDelegate CreateLambda(Functor&& F) {
        TDelegate D;
        D.BindLambda(std::forward<Functor>(F));
        return D;
    }

    template <typename Functor>
    static TDelegate CreateWeakLambda(const UObject* InUserObject, Functor&& F) {
        TDelegate D;
        D.BoundObjectId = InUserObject ? InUserObject->GetObjectId() : ooovio::Uuid7::Nil();
        D.Handle = FDelegateHandle::GenerateNew();
        D.Func = std::forward<Functor>(F);
        return D;
    }

    template <typename... ParamTypes, typename... VarTypes>
    static TDelegate CreateStatic(RetType (*StaticFn)(Args..., ParamTypes...), VarTypes&&... Vars) {
        TDelegate D;
        D.BindStatic(StaticFn, std::forward<VarTypes>(Vars)...);
        return D;
    }

    template <typename ObjType, typename BaseType, typename... ParamTypes, typename... VarTypes,
              typename = std::enable_if_t<std::is_base_of_v<BaseType, ObjType>>>
    static TDelegate CreateRaw(ObjType* Obj, RetType (BaseType::*Method)(Args..., ParamTypes...), VarTypes&&... Vars) {
        TDelegate D;
        D.BindRaw(Obj, Method, std::forward<VarTypes>(Vars)...);
        return D;
    }

    template <typename ObjType, typename BaseType, typename... ParamTypes, typename... VarTypes,
              typename = std::enable_if_t<std::is_base_of_v<BaseType, ObjType>>>
    static TDelegate CreateUObject(ObjType* Obj, RetType (BaseType::*Method)(Args..., ParamTypes...), VarTypes&&... Vars) {
        TDelegate D;
        D.BindUObject(Obj, Method, std::forward<VarTypes>(Vars)...);
        return D;
    }

    template <typename ObjType, typename BaseType, typename... ParamTypes, typename... VarTypes,
              typename = std::enable_if_t<std::is_base_of_v<BaseType, ObjType>>>
    static TDelegate CreateUObject(const ObjType* Obj, RetType (BaseType::*Method)(Args..., ParamTypes...) const, VarTypes&&... Vars) {
        TDelegate D;
        D.BindUObject(Obj, Method, std::forward<VarTypes>(Vars)...);
        return D;
    }

    RetType Execute(Args... args) const {
        check(static_cast<bool>(Func));
        return Func(std::forward<Args>(args)...);
    }

    bool ExecuteIfBound(Args... args) const {
        if (!IsBound()) return false;
        if constexpr (std::is_void_v<RetType>) {
            Func(std::forward<Args>(args)...);
        } else {
            (void)Func(std::forward<Args>(args)...);
        }
        return true;
    }

    bool operator==(const TDelegate& Other) const {
        return Handle == Other.Handle;
    }
    bool operator!=(const TDelegate& Other) const {
        return Handle != Other.Handle;
    }

private:
    FDelegateHandle Handle;
    std::function<RetType(Args...)> Func;
    ooovio::Uuid7 BoundObjectId;
};

template <typename RetType, typename... Args>
inline uint32 GetTypeHash(const TDelegate<RetType(Args...)>& Del) {
    return GetTypeHash(Del.GetHandle());
}

namespace std {
template <typename RetType, typename... Args>
struct hash<TDelegate<RetType(Args...)>> {
    size_t operator()(const TDelegate<RetType(Args...)>& Del) const noexcept {
        return std::hash<FDelegateHandle>{}(Del.GetHandle());
    }
};
} // namespace std

template <typename... Args>
class TMulticastDelegate {
public:
    struct Entry {
        FDelegateHandle Handle;
        ooovio::Uuid7 BoundObjectId;
        const void* UserObject = nullptr;
        const char* DynamicFuncName = nullptr;
        std::function<void(Args...)> Func;
    };

    template <typename Functor>
    FDelegateHandle AddLambda(Functor&& F) {
        FDelegateHandle h = FDelegateHandle::GenerateNew();
        Entries.push_back({h, ooovio::Uuid7::Nil(), nullptr, nullptr, std::forward<Functor>(F)});
        return h;
    }

    template <typename... ParamTypes, typename... VarTypes>
    FDelegateHandle AddStatic(void (*StaticFn)(Args..., ParamTypes...), VarTypes&&... Vars) {
        auto Captured = std::make_tuple(std::forward<VarTypes>(Vars)...);
        return AddLambda([StaticFn, Captured = std::move(Captured)](Args... args) {
            std::apply([&](const auto&... boundVars) {
                StaticFn(std::forward<Args>(args)..., boundVars...);
            }, Captured);
        });
    }

    template <typename ObjType, typename BaseType, typename... ParamTypes, typename... VarTypes,
              typename = std::enable_if_t<std::is_base_of_v<BaseType, ObjType>>>
    FDelegateHandle AddRaw(ObjType* Obj, void (BaseType::*Method)(Args..., ParamTypes...), VarTypes&&... Vars) {
        FDelegateHandle h = FDelegateHandle::GenerateNew();
        auto Captured = std::make_tuple(std::forward<VarTypes>(Vars)...);
        Entries.push_back({h, ooovio::Uuid7::Nil(), static_cast<const void*>(Obj), nullptr,
            [Obj, Method, Captured = std::move(Captured)](Args... args) {
                std::apply([&](const auto&... boundVars) {
                    (Obj->*Method)(std::forward<Args>(args)..., boundVars...);
                }, Captured);
            }});
        return h;
    }

    template <typename ObjType, typename BaseType, typename... ParamTypes, typename... VarTypes,
              typename = std::enable_if_t<std::is_base_of_v<BaseType, ObjType>>>
    FDelegateHandle AddUObject(ObjType* Obj, void (BaseType::*Method)(Args..., ParamTypes...), VarTypes&&... Vars) {
        FDelegateHandle h = FDelegateHandle::GenerateNew();
        ooovio::Uuid7 oid = Obj ? Obj->GetObjectId() : ooovio::Uuid7::Nil();
        auto Captured = std::make_tuple(std::forward<VarTypes>(Vars)...);
        Entries.push_back({h, oid, static_cast<const void*>(Obj), nullptr,
            [Obj, Method, Captured = std::move(Captured)](Args... args) {
                std::apply([&](const auto&... boundVars) {
                    (Obj->*Method)(std::forward<Args>(args)..., boundVars...);
                }, Captured);
            }});
        return h;
    }

    template <typename ObjType, typename BaseType, typename... ParamTypes, typename... VarTypes,
              typename = std::enable_if_t<std::is_base_of_v<BaseType, ObjType>>>
    FDelegateHandle AddUObject(const ObjType* Obj, void (BaseType::*Method)(Args..., ParamTypes...) const, VarTypes&&... Vars) {
        FDelegateHandle h = FDelegateHandle::GenerateNew();
        ooovio::Uuid7 oid = Obj ? Obj->GetObjectId() : ooovio::Uuid7::Nil();
        auto Captured = std::make_tuple(std::forward<VarTypes>(Vars)...);
        Entries.push_back({h, oid, static_cast<const void*>(Obj), nullptr,
            [Obj, Method, Captured = std::move(Captured)](Args... args) {
                std::apply([&](const auto&... boundVars) {
                    (Obj->*Method)(std::forward<Args>(args)..., boundVars...);
                }, Captured);
            }});
        return h;
    }

    template <typename ObjType>
    bool __Internal_IsAlreadyBound(const ObjType* Obj, void (ObjType::*Method)(Args...), const TCHAR* FuncName) const {
        (void)Method;
        const void* Ptr = static_cast<const void*>(Obj);
        for (const auto& e : Entries) {
            if (e.UserObject == Ptr && e.DynamicFuncName && FuncName &&
                std::strcmp(e.DynamicFuncName, FuncName) == 0) {
                return true;
            }
        }
        return false;
    }

    template <typename ObjType>
    void __Internal_AddDynamic(ObjType* Obj, void (ObjType::*Method)(Args...), const TCHAR* FuncName) {
        FDelegateHandle h = FDelegateHandle::GenerateNew();
        ooovio::Uuid7 oid = Obj ? Obj->GetObjectId() : ooovio::Uuid7::Nil();
        Entries.push_back({h, oid, static_cast<const void*>(Obj), FuncName,
            [Obj, Method](Args... args) { (Obj->*Method)(std::forward<Args>(args)...); }});
    }

    template <typename ObjType>
    void __Internal_AddUniqueDynamic(ObjType* Obj, void (ObjType::*Method)(Args...), const TCHAR* FuncName) {
        if (!__Internal_IsAlreadyBound(Obj, Method, FuncName)) {
            __Internal_AddDynamic(Obj, Method, FuncName);
        }
    }

    template <typename ObjType>
    void __Internal_RemoveDynamic(ObjType* Obj, void (ObjType::*Method)(Args...), const TCHAR* FuncName) {
        (void)Method;
        const void* Ptr = static_cast<const void*>(Obj);
        for (auto it = Entries.begin(); it != Entries.end(); ) {
            if (it->UserObject == Ptr && it->DynamicFuncName && FuncName &&
                std::strcmp(it->DynamicFuncName, FuncName) == 0) {
                it = Entries.erase(it);
            } else {
                ++it;
            }
        }
    }

    bool Remove(FDelegateHandle Handle) {
        for (auto it = Entries.begin(); it != Entries.end(); ++it) {
            if (it->Handle == Handle) {
                Entries.erase(it);
                return true;
            }
        }
        return false;
    }

    int32 RemoveAll(const void* InUserObject) {
        int32 Removed = 0;
        for (auto it = Entries.begin(); it != Entries.end(); ) {
            if (it->UserObject == InUserObject) {
                it = Entries.erase(it);
                ++Removed;
            } else {
                ++it;
            }
        }
        return Removed;
    }

    void Clear() { Entries.clear(); }
    bool IsBound() const { return !Entries.empty(); }
    int32 Num() const { return static_cast<int32>(Entries.size()); }

    void Broadcast(Args... args) const {
        auto snapshot = Entries; // safe against re-entrant Remove/Add during Broadcast
        for (const auto& e : snapshot) {
            if (!e.Func) continue;
            if (e.BoundObjectId.IsValid()) {
                UObject* obj = ooovio::ObjectRegistry::Get().FindObjectById(e.BoundObjectId);
                if (!IsValid(obj)) continue;
            }
            e.Func(args...);
        }
    }

private:
    std::vector<Entry> Entries;
};

#ifndef BindDynamic
#define BindDynamic(UserObject, FuncName) __Internal_BindDynamic(UserObject, FuncName, TEXT(#FuncName))
#endif
#ifndef AddDynamic
#define AddDynamic(UserObject, FuncName) __Internal_AddDynamic(UserObject, FuncName, TEXT(#FuncName))
#endif
#ifndef AddUniqueDynamic
#define AddUniqueDynamic(UserObject, FuncName) __Internal_AddUniqueDynamic(UserObject, FuncName, TEXT(#FuncName))
#endif
#ifndef RemoveDynamic
#define RemoveDynamic(UserObject, FuncName) __Internal_RemoveDynamic(UserObject, FuncName, TEXT(#FuncName))
#endif
#ifndef IsAlreadyBound
#define IsAlreadyBound(UserObject, FuncName) __Internal_IsAlreadyBound(UserObject, FuncName, TEXT(#FuncName))
#endif

// Standard single-cast delegates
#define DECLARE_DELEGATE(DelegateName) using DelegateName = TDelegate<void()>;
#define DECLARE_DELEGATE_OneParam(DelegateName, P1) using DelegateName = TDelegate<void(P1)>;
#define DECLARE_DELEGATE_TwoParams(DelegateName, P1, P2) using DelegateName = TDelegate<void(P1, P2)>;
#define DECLARE_DELEGATE_ThreeParams(DelegateName, P1, P2, P3) using DelegateName = TDelegate<void(P1, P2, P3)>;
#define DECLARE_DELEGATE_FourParams(DelegateName, P1, P2, P3, P4) using DelegateName = TDelegate<void(P1, P2, P3, P4)>;
#define DECLARE_DELEGATE_FiveParams(DelegateName, P1, P2, P3, P4, P5) using DelegateName = TDelegate<void(P1, P2, P3, P4, P5)>;
#define DECLARE_DELEGATE_SixParams(DelegateName, P1, P2, P3, P4, P5, P6) using DelegateName = TDelegate<void(P1, P2, P3, P4, P5, P6)>;
#define DECLARE_DELEGATE_SevenParams(DelegateName, P1, P2, P3, P4, P5, P6, P7) using DelegateName = TDelegate<void(P1, P2, P3, P4, P5, P6, P7)>;
#define DECLARE_DELEGATE_EightParams(DelegateName, P1, P2, P3, P4, P5, P6, P7, P8) using DelegateName = TDelegate<void(P1, P2, P3, P4, P5, P6, P7, P8)>;

#define DECLARE_DELEGATE_RetVal(Ret, DelegateName) using DelegateName = TDelegate<Ret()>;
#define DECLARE_DELEGATE_RetVal_OneParam(Ret, DelegateName, P1) using DelegateName = TDelegate<Ret(P1)>;
#define DECLARE_DELEGATE_RetVal_TwoParams(Ret, DelegateName, P1, P2) using DelegateName = TDelegate<Ret(P1, P2)>;
#define DECLARE_DELEGATE_RetVal_ThreeParams(Ret, DelegateName, P1, P2, P3) using DelegateName = TDelegate<Ret(P1, P2, P3)>;
#define DECLARE_DELEGATE_RetVal_FourParams(Ret, DelegateName, P1, P2, P3, P4) using DelegateName = TDelegate<Ret(P1, P2, P3, P4)>;
#define DECLARE_DELEGATE_RetVal_FiveParams(Ret, DelegateName, P1, P2, P3, P4, P5) using DelegateName = TDelegate<Ret(P1, P2, P3, P4, P5)>;

// Standard multicast delegates
#define DECLARE_MULTICAST_DELEGATE(DelegateName) using DelegateName = TMulticastDelegate<>;
#define DECLARE_MULTICAST_DELEGATE_OneParam(DelegateName, P1) using DelegateName = TMulticastDelegate<P1>;
#define DECLARE_MULTICAST_DELEGATE_TwoParams(DelegateName, P1, P2) using DelegateName = TMulticastDelegate<P1, P2>;
#define DECLARE_MULTICAST_DELEGATE_ThreeParams(DelegateName, P1, P2, P3) using DelegateName = TMulticastDelegate<P1, P2, P3>;
#define DECLARE_MULTICAST_DELEGATE_FourParams(DelegateName, P1, P2, P3, P4) using DelegateName = TMulticastDelegate<P1, P2, P3, P4>;
#define DECLARE_MULTICAST_DELEGATE_FiveParams(DelegateName, P1, P2, P3, P4, P5) using DelegateName = TMulticastDelegate<P1, P2, P3, P4, P5>;
#define DECLARE_MULTICAST_DELEGATE_SixParams(DelegateName, P1, P2, P3, P4, P5, P6) using DelegateName = TMulticastDelegate<P1, P2, P3, P4, P5, P6>;
#define DECLARE_MULTICAST_DELEGATE_SevenParams(DelegateName, P1, P2, P3, P4, P5, P6, P7) using DelegateName = TMulticastDelegate<P1, P2, P3, P4, P5, P6, P7>;
#define DECLARE_MULTICAST_DELEGATE_EightParams(DelegateName, P1, P2, P3, P4, P5, P6, P7, P8) using DelegateName = TMulticastDelegate<P1, P2, P3, P4, P5, P6, P7, P8>;

// Dynamic single-cast delegates
#define DECLARE_DYNAMIC_DELEGATE(DelegateName) using DelegateName = TDelegate<void()>;
#define DECLARE_DYNAMIC_DELEGATE_OneParam(DelegateName, P1, N1) using DelegateName = TDelegate<void(P1)>;
#define DECLARE_DYNAMIC_DELEGATE_TwoParams(DelegateName, P1, N1, P2, N2) using DelegateName = TDelegate<void(P1, P2)>;
#define DECLARE_DYNAMIC_DELEGATE_ThreeParams(DelegateName, P1, N1, P2, N2, P3, N3) using DelegateName = TDelegate<void(P1, P2, P3)>;
#define DECLARE_DYNAMIC_DELEGATE_FourParams(DelegateName, P1, N1, P2, N2, P3, N3, P4, N4) using DelegateName = TDelegate<void(P1, P2, P3, P4)>;
#define DECLARE_DYNAMIC_DELEGATE_FiveParams(DelegateName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5) using DelegateName = TDelegate<void(P1, P2, P3, P4, P5)>;
#define DECLARE_DYNAMIC_DELEGATE_SixParams(DelegateName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5, P6, N6) using DelegateName = TDelegate<void(P1, P2, P3, P4, P5, P6)>;
#define DECLARE_DYNAMIC_DELEGATE_SevenParams(DelegateName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5, P6, N6, P7, N7) using DelegateName = TDelegate<void(P1, P2, P3, P4, P5, P6, P7)>;
#define DECLARE_DYNAMIC_DELEGATE_EightParams(DelegateName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5, P6, N6, P7, N7, P8, N8) using DelegateName = TDelegate<void(P1, P2, P3, P4, P5, P6, P7, P8)>;

#define DECLARE_DYNAMIC_DELEGATE_RetVal(Ret, DelegateName) using DelegateName = TDelegate<Ret()>;
#define DECLARE_DYNAMIC_DELEGATE_RetVal_OneParam(Ret, DelegateName, P1, N1) using DelegateName = TDelegate<Ret(P1)>;
#define DECLARE_DYNAMIC_DELEGATE_RetVal_TwoParams(Ret, DelegateName, P1, N1, P2, N2) using DelegateName = TDelegate<Ret(P1, P2)>;
#define DECLARE_DYNAMIC_DELEGATE_RetVal_ThreeParams(Ret, DelegateName, P1, N1, P2, N2, P3, N3) using DelegateName = TDelegate<Ret(P1, P2, P3)>;
#define DECLARE_DYNAMIC_DELEGATE_RetVal_FourParams(Ret, DelegateName, P1, N1, P2, N2, P3, N3, P4, N4) using DelegateName = TDelegate<Ret(P1, P2, P3, P4)>;
#define DECLARE_DYNAMIC_DELEGATE_RetVal_FiveParams(Ret, DelegateName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5) using DelegateName = TDelegate<Ret(P1, P2, P3, P4, P5)>;

// Dynamic multicast delegates
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE(DelegateName) using DelegateName = TMulticastDelegate<>;
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE_OneParam(DelegateName, P1, N1) using DelegateName = TMulticastDelegate<P1>;
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE_TwoParams(DelegateName, P1, N1, P2, N2) using DelegateName = TMulticastDelegate<P1, P2>;
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE_ThreeParams(DelegateName, P1, N1, P2, N2, P3, N3) using DelegateName = TMulticastDelegate<P1, P2, P3>;
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE_FourParams(DelegateName, P1, N1, P2, N2, P3, N3, P4, N4) using DelegateName = TMulticastDelegate<P1, P2, P3, P4>;
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE_FiveParams(DelegateName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5) using DelegateName = TMulticastDelegate<P1, P2, P3, P4, P5>;
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE_SixParams(DelegateName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5, P6, N6) using DelegateName = TMulticastDelegate<P1, P2, P3, P4, P5, P6>;
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE_SevenParams(DelegateName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5, P6, N6, P7, N7) using DelegateName = TMulticastDelegate<P1, P2, P3, P4, P5, P6, P7>;
#define DECLARE_DYNAMIC_MULTICAST_DELEGATE_EightParams(DelegateName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5, P6, N6, P7, N7, P8, N8) using DelegateName = TMulticastDelegate<P1, P2, P3, P4, P5, P6, P7, P8>;

// Dynamic multicast sparse delegates
#define DECLARE_DYNAMIC_MULTICAST_SPARSE_DELEGATE(DelegateName, OwningClass, PropName) using DelegateName = TMulticastDelegate<>;
#define DECLARE_DYNAMIC_MULTICAST_SPARSE_DELEGATE_OneParam(DelegateName, OwningClass, PropName, P1, N1) using DelegateName = TMulticastDelegate<P1>;
#define DECLARE_DYNAMIC_MULTICAST_SPARSE_DELEGATE_TwoParams(DelegateName, OwningClass, PropName, P1, N1, P2, N2) using DelegateName = TMulticastDelegate<P1, P2>;
#define DECLARE_DYNAMIC_MULTICAST_SPARSE_DELEGATE_ThreeParams(DelegateName, OwningClass, PropName, P1, N1, P2, N2, P3, N3) using DelegateName = TMulticastDelegate<P1, P2, P3>;
#define DECLARE_DYNAMIC_MULTICAST_SPARSE_DELEGATE_FourParams(DelegateName, OwningClass, PropName, P1, N1, P2, N2, P3, N3, P4, N4) using DelegateName = TMulticastDelegate<P1, P2, P3, P4>;
#define DECLARE_DYNAMIC_MULTICAST_SPARSE_DELEGATE_FiveParams(DelegateName, OwningClass, PropName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5) using DelegateName = TMulticastDelegate<P1, P2, P3, P4, P5>;
#define DECLARE_DYNAMIC_MULTICAST_SPARSE_DELEGATE_SixParams(DelegateName, OwningClass, PropName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5, P6, N6) using DelegateName = TMulticastDelegate<P1, P2, P3, P4, P5, P6>;
#define DECLARE_DYNAMIC_MULTICAST_SPARSE_DELEGATE_SevenParams(DelegateName, OwningClass, PropName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5, P6, N6, P7, N7) using DelegateName = TMulticastDelegate<P1, P2, P3, P4, P5, P6, P7>;
#define DECLARE_DYNAMIC_MULTICAST_SPARSE_DELEGATE_EightParams(DelegateName, OwningClass, PropName, P1, N1, P2, N2, P3, N3, P4, N4, P5, N5, P6, N6, P7, N7, P8, N8) using DelegateName = TMulticastDelegate<P1, P2, P3, P4, P5, P6, P7, P8>;

// Common core delegates & async asset load helpers
DECLARE_DELEGATE(FSimpleDelegate);
DECLARE_MULTICAST_DELEGATE(FSimpleMulticastDelegate);
DECLARE_DELEGATE(FStreamableDelegate);
DECLARE_DELEGATE_TwoParams(FLoadSoftObjectPathAsyncDelegate, const FSoftObjectPath&, UObject*);
DECLARE_DELEGATE_ThreeParams(FLoadAssetAsyncDelegate, const FTopLevelAssetPath&, UObject*, EAsyncLoadingResult::Type);

inline int32 LoadAssetAsync(const FTopLevelAssetPath& InAssetPath, FLoadAssetAsyncDelegate InDelegate) {
    UObject* Loaded = ooovio::LoadAssetObject(UObject::StaticClass(), nullptr, *InAssetPath.ToString());
    InDelegate.ExecuteIfBound(InAssetPath, Loaded, Loaded ? EAsyncLoadingResult::Succeeded : EAsyncLoadingResult::Failed);
    return Loaded ? 1 : 0;
}

struct FCoreDelegates {
    inline static FSimpleMulticastDelegate OnBeginFrame;
    inline static FSimpleMulticastDelegate OnEndFrame;
    inline static FSimpleMulticastDelegate OnPreExit;
};

struct FCoreUObjectDelegates {
    inline static TMulticastDelegate<const FString&> PreLoadMap;
    inline static TMulticastDelegate<UWorld*> PostLoadMapWithWorld;
    inline static FSimpleMulticastDelegate PreGarbageCollect;
    inline static FSimpleMulticastDelegate PostGarbageCollect;
};
