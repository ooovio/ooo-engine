#pragma once

#include "CoreMinimal.h"

#include <initializer_list>
#include <sstream>
#include <string>
#include <type_traits>

namespace ooovio_logfmt {

struct FField {
    const char* Name = nullptr;
    std::string Value;
};

inline std::string ValueToString(const FString& V) { return V.Std(); }
inline std::string ValueToString(const FName& V) { return V.ToString().Std(); }
inline std::string ValueToString(const FText& V) { return V.ToString().Std(); }
inline std::string ValueToString(const std::string& V) { return V; }
inline std::string ValueToString(const char* V) { return V ? std::string(V) : std::string(); }
inline std::string ValueToString(bool V) { return V ? "true" : "false"; }
inline std::string ValueToString(const FVector& V) { return V.ToString().Std(); }
inline std::string ValueToString(const FGuid& G) { return G.ToString().Std(); }

template <typename T, typename = std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>>>
inline std::string ValueToString(T V) {
    return std::to_string(V);
}

template <typename T, typename = std::enable_if_t<std::is_floating_point_v<T>>, typename = void>
inline std::string ValueToString(T V) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", static_cast<double>(V));
    return std::string(buf);
}

template <typename T, typename = std::enable_if_t<std::is_enum_v<T>>, typename = void, typename = void>
inline std::string ValueToString(T V) {
    return std::to_string(static_cast<int64>(V));
}

template <typename T>
inline std::string ValueToString(const T* Ptr) {
    if (!Ptr) return "nullptr";
    if constexpr (std::is_base_of_v<UObject, T>) {
        return Ptr->GetName().Std();
    } else if constexpr (std::is_same_v<T, UClass>) {
        return Ptr->ClassName.Std();
    } else {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%p", static_cast<const void*>(Ptr));
        return std::string(buf);
    }
}

template <typename T>
inline std::string ValueToString(const TObjectPtr<T>& Ptr) {
    return ValueToString(Ptr.Get());
}

template <typename T>
inline std::string ValueToString(const TWeakObjectPtr<T>& Ptr) {
    return ValueToString(Ptr.Get());
}

template <typename T>
inline std::string ValueToString(const TSubclassOf<T>& Cls) {
    return ValueToString(Cls.Get());
}

template <typename T>
requires (!std::is_arithmetic_v<T> && !std::is_enum_v<T> && !std::is_pointer_v<T> &&
          !std::is_same_v<T, FString> && !std::is_same_v<T, FName> && !std::is_same_v<T, FText> &&
          !std::is_same_v<T, std::string> && !std::is_same_v<T, FVector> && !std::is_same_v<T, FGuid>)
inline std::string ValueToString(const T& Val) {
    if constexpr (requires { Val.ToString().Std(); }) {
        return Val.ToString().Std();
    } else if constexpr (requires { Val.GetName().Std(); }) {
        return Val.GetName().Std();
    } else {
        return "<value>";
    }
}

template <typename T>
inline FField MakeField(const T& Val) {
    return FField{nullptr, ValueToString(Val)};
}

template <typename T>
inline FField MakeField(const char* Name, const T& Val) {
    return FField{Name, ValueToString(Val)};
}

inline std::string FormatMessage(const char* Fmt, std::initializer_list<FField> Fields) {
    if (!Fmt) return {};
    std::string Out;
    const char* P = Fmt;
    size_t PositionalIdx = 0;
    while (*P) {
        if (*P == '{') {
            if (*(P + 1) == '{') {
                Out.push_back('{');
                P += 2;
                continue;
            }
            const char* Close = std::strchr(P + 1, '}');
            if (Close) {
                std::string Key(P + 1, static_cast<size_t>(Close - (P + 1)));
                bool bFound = false;
                for (const FField& F : Fields) {
                    if (F.Name && Key == F.Name) {
                        Out += F.Value;
                        bFound = true;
                        break;
                    }
                }
                if (!bFound) {
                    size_t Idx = 0;
                    for (const FField& F : Fields) {
                        if (Idx == PositionalIdx) {
                            Out += F.Value;
                            bFound = true;
                            break;
                        }
                        ++Idx;
                    }
                    ++PositionalIdx;
                }
                if (!bFound) {
                    Out.push_back('{');
                    Out += Key;
                    Out.push_back('}');
                }
                P = Close + 1;
                continue;
            }
        } else if (*P == '}' && *(P + 1) == '}') {
            Out.push_back('}');
            P += 2;
            continue;
        }
        Out.push_back(*P++);
    }
    return Out;
}

inline void EmitFmt(const FLogCategoryBase& Cat, const char* Verbosity, const char* Fmt,
                    std::initializer_list<FField> Fields = {}) {
    std::string Msg = FormatMessage(Fmt, Fields);
    ooovio::Telemetry::Get().EmitLog(Cat.CategoryName, ::ooovio_log::MapSeverity(Verbosity), Msg);
}

} // namespace ooovio_logfmt

// Preprocessor helpers to turn ("Key", Val) -> MakeField("Key", Val) and Val -> MakeField(Val)
// without triggering -Wunused-value comma operator warnings under -Wall -Wextra.
#define OOOVIO_LF_CAT_I(a, b) a##b
#define OOOVIO_LF_CAT(a, b) OOOVIO_LF_CAT_I(a, b)
#define OOOVIO_LF_PROBE(...) ~, 1
#define OOOVIO_LF_SECOND(a, b, ...) b
#define OOOVIO_LF_IS_PAREN_CHECK(...) OOOVIO_LF_SECOND(__VA_ARGS__, 0)
#define OOOVIO_LF_IS_PAREN(x) OOOVIO_LF_IS_PAREN_CHECK(OOOVIO_LF_PROBE x)
#define OOOVIO_LF_UNPACK(...) __VA_ARGS__
#define OOOVIO_LF_WRAP_0(x) ::ooovio_logfmt::MakeField(x)
#define OOOVIO_LF_WRAP_1(x) ::ooovio_logfmt::MakeField(OOOVIO_LF_UNPACK x)
#define OOOVIO_LF_WRAP(x) OOOVIO_LF_CAT(OOOVIO_LF_WRAP_, OOOVIO_LF_IS_PAREN(x))(x)

#define OOOVIO_LF_EXPAND(x) x
#define OOOVIO_LF_NARGS_IMPL(_1,_2,_3,_4,_5,_6,_7,_8,_9,_10,_11,_12,_13,_14,_15,_16,N,...) N
#define OOOVIO_LF_NARGS(...) OOOVIO_LF_NARGS_IMPL(__VA_ARGS__,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0)

#define OOOVIO_LF_MAP_1(a) OOOVIO_LF_WRAP(a)
#define OOOVIO_LF_MAP_2(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_1(__VA_ARGS__)
#define OOOVIO_LF_MAP_3(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_2(__VA_ARGS__)
#define OOOVIO_LF_MAP_4(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_3(__VA_ARGS__)
#define OOOVIO_LF_MAP_5(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_4(__VA_ARGS__)
#define OOOVIO_LF_MAP_6(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_5(__VA_ARGS__)
#define OOOVIO_LF_MAP_7(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_6(__VA_ARGS__)
#define OOOVIO_LF_MAP_8(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_7(__VA_ARGS__)
#define OOOVIO_LF_MAP_9(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_8(__VA_ARGS__)
#define OOOVIO_LF_MAP_10(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_9(__VA_ARGS__)
#define OOOVIO_LF_MAP_11(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_10(__VA_ARGS__)
#define OOOVIO_LF_MAP_12(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_11(__VA_ARGS__)
#define OOOVIO_LF_MAP_13(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_12(__VA_ARGS__)
#define OOOVIO_LF_MAP_14(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_13(__VA_ARGS__)
#define OOOVIO_LF_MAP_15(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_14(__VA_ARGS__)
#define OOOVIO_LF_MAP_16(a,...) OOOVIO_LF_WRAP(a), OOOVIO_LF_MAP_15(__VA_ARGS__)

#define OOOVIO_LF_MAP(...) OOOVIO_LF_CAT(OOOVIO_LF_MAP_, OOOVIO_LF_NARGS(__VA_ARGS__))(__VA_ARGS__)

#ifndef UE_LOGFMT
#define UE_LOGFMT(CategoryName, Verbosity, Format, ...) \
    ::ooovio_logfmt::EmitFmt(CategoryName, #Verbosity, Format, { __VA_OPT__(OOOVIO_LF_MAP(__VA_ARGS__)) })
#endif

#ifndef UE_LOGFMT_LOC
#define UE_LOGFMT_LOC(CategoryName, Verbosity, Namespace, Key, Format, ...) \
    ::ooovio_logfmt::EmitFmt(CategoryName, #Verbosity, Format, { __VA_OPT__(OOOVIO_LF_MAP(__VA_ARGS__)) })
#endif
