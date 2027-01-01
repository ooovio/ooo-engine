#pragma once

#include "ooo/uuid7.h"
#include "ooo/telemetry.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Modern v1018 primitive types
using int8    = int8_t;
using int16   = int16_t;
using int32   = int32_t;
using int64   = int64_t;
using uint8   = uint8_t;
using uint16  = uint16_t;
using uint32  = uint32_t;
using uint64  = uint64_t;
using ANSICHAR = char;
using UTF8CHAR = char;
using TCHAR    = char;

#ifndef TEXT
#define TEXT(x) x
#endif
#ifndef ANSI_TO_TCHAR
#define ANSI_TO_TCHAR(x) (x)
#endif
#ifndef UTF8_TO_TCHAR
#define UTF8_TO_TCHAR(x) (x)
#endif
#ifndef TCHAR_TO_UTF8
#define TCHAR_TO_UTF8(x) (x)
#endif
#ifndef TCHAR_TO_ANSI
#define TCHAR_TO_ANSI(x) (x)
#endif

#ifndef INDEX_NONE
static constexpr int32 INDEX_NONE = -1;
#endif

#ifndef UE_ARRAY_COUNT
template <typename T, size_t N>
char (&UE_ARRAY_COUNT_HELPER(const T (&)[N]))[N];
#define UE_ARRAY_COUNT(arr) (static_cast<int32>(sizeof(UE_ARRAY_COUNT_HELPER(arr))))
#endif

#ifndef SMALL_NUMBER
static constexpr double SMALL_NUMBER = 1.e-8;
#endif
#ifndef KINDA_SMALL_NUMBER
static constexpr double KINDA_SMALL_NUMBER = 1.e-4;
#endif
#ifndef BIG_NUMBER
static constexpr float BIG_NUMBER = 3.4e+38f;
#endif
#ifndef UE_SMALL_NUMBER
static constexpr double UE_SMALL_NUMBER = 1.e-8;
#endif
#ifndef UE_KINDA_SMALL_NUMBER
static constexpr double UE_KINDA_SMALL_NUMBER = 1.e-4;
#endif
#ifndef UE_BIG_NUMBER
static constexpr double UE_BIG_NUMBER = 3.4e+38;
#endif
#ifndef PI
static constexpr double PI = 3.1415926535897932384626433832795;
#endif
#ifndef UE_PI
static constexpr double UE_PI = 3.1415926535897932384626433832795;
#endif
#ifndef UE_DOUBLE_PI
static constexpr double UE_DOUBLE_PI = 3.1415926535897932384626433832795;
#endif
#ifndef MIN_int32
static constexpr int32 MIN_int32 = std::numeric_limits<int32>::min();
#endif
#ifndef MAX_int32
static constexpr int32 MAX_int32 = std::numeric_limits<int32>::max();
#endif
#ifndef MAX_uint32
static constexpr uint32 MAX_uint32 = std::numeric_limits<uint32>::max();
#endif
#ifndef MAX_flt
static constexpr float MAX_flt = std::numeric_limits<float>::max();
#endif
#ifndef MAX_dbl
static constexpr double MAX_dbl = std::numeric_limits<double>::max();
#endif

#ifndef UE_BUILD_SHIPPING
#define UE_BUILD_SHIPPING 0
#endif
#ifndef WITH_EDITOR
#define WITH_EDITOR 0
#endif
#ifndef WITH_SERVER_CODE
#define WITH_SERVER_CODE 1
#endif
#ifndef UE_ENABLE_DEBUG_DRAWING
#define UE_ENABLE_DEBUG_DRAWING 1
#endif
#ifndef FORCEINLINE
#define FORCEINLINE inline
#endif
#ifndef FORCENOINLINE
#define FORCENOINLINE
#endif
#ifndef PURE_VIRTUAL
#define PURE_VIRTUAL(func, extra) { extra }
#endif

inline bool IsRunningDedicatedServer() { return false; }
inline bool IsRunningClientOnly() { return false; }

template <typename T>
constexpr typename std::remove_reference<T>::type&& MoveTemp(T&& Obj) noexcept {
    return static_cast<typename std::remove_reference<T>::type&&>(Obj);
}

#ifndef DLLEXPORT
#ifdef _WIN32
#define DLLEXPORT __declspec(dllexport)
#else
#define DLLEXPORT __attribute__((visibility("default")))
#endif
#endif
#ifndef DLLIMPORT
#define DLLIMPORT
#endif

// Reflection macros (modern clean-room UHT hooks)
#define UCLASS(...)
#define USTRUCT(...)
#define UENUM(...)
#define UPROPERTY(...)
#define UFUNCTION(...)
#define UMETA(...)
#define UPARAM(...)
#define UINTERFACE(...)

#ifndef GENERATED_BODY
#define OOO_CAT_IMPL(a, b) a##b
#define OOO_CAT(a, b) OOO_CAT_IMPL(a, b)
#define OOO_CAT3_IMPL(a, b, c) a##b##c
#define OOO_CAT3(a, b, c) OOO_CAT3_IMPL(a, b, c)
#define GENERATED_BODY(...) OOO_CAT3(CURRENT_FILE_ID, _, OOO_CAT(__LINE__, _GENERATED_BODY))
#endif

#ifndef GENERATED_USTRUCT_BODY
#define GENERATED_USTRUCT_BODY(...) GENERATED_BODY(__VA_ARGS__)
#endif
#ifndef GENERATED_UCLASS_BODY
#define GENERATED_UCLASS_BODY(...) GENERATED_BODY(__VA_ARGS__)
#endif
#ifndef GENERATED_UINTERFACE_BODY
#define GENERATED_UINTERFACE_BODY(...) GENERATED_BODY(__VA_ARGS__)
#endif
#ifndef GENERATED_IINTERFACE_BODY
#define GENERATED_IINTERFACE_BODY(...) GENERATED_BODY(__VA_ARGS__)
#endif

#ifndef OOO_STR_IMPL
#define OOO_STR_IMPL(x) #x
#define OOO_STR(x) OOO_STR_IMPL(x)
#endif
#ifndef UE_INLINE_GENERATED_CPP_BY_NAME
#define UE_INLINE_GENERATED_CPP_BY_NAME(Name) OOO_STR(Name.gen.cpp)
#endif

// Network, lifecycle, collision, and async loading enums
enum ENetRole : uint8 {
    ROLE_None = 0,
    ROLE_SimulatedProxy = 1,
    ROLE_AutonomousProxy = 2,
    ROLE_Authority = 3,
    ROLE_MAX = 4
};

enum ENetMode : uint8 {
    NM_Standalone = 0,
    NM_DedicatedServer = 1,
    NM_ListenServer = 2,
    NM_Client = 3,
    NM_MAX = 4
};

namespace EEndPlayReason {
enum Type : uint8 {
    Destroyed = 0,
    LevelTransition = 1,
    EndPlayInEditor = 2,
    RemovedFromWorld = 3,
    Quit = 4
};
} // namespace EEndPlayReason

namespace EAsyncLoadingResult {
enum Type : uint8 {
    Failed = 0,
    Succeeded = 1,
    Canceled = 2
};
} // namespace EAsyncLoadingResult

enum ECollisionChannel : uint8;
#ifndef OOO_ECC_GAME_CHANNELS_DEFINED
#define OOO_ECC_GAME_CHANNELS_DEFINED 1
inline constexpr ECollisionChannel ECC_GameTraceChannel1 = static_cast<ECollisionChannel>(14);
inline constexpr ECollisionChannel ECC_GameTraceChannel2 = static_cast<ECollisionChannel>(15);
inline constexpr ECollisionChannel ECC_GameTraceChannel3 = static_cast<ECollisionChannel>(16);
inline constexpr ECollisionChannel ECC_GameTraceChannel4 = static_cast<ECollisionChannel>(17);
inline constexpr ECollisionChannel ECC_GameTraceChannel5 = static_cast<ECollisionChannel>(18);
inline constexpr ECollisionChannel ECC_GameTraceChannel6 = static_cast<ECollisionChannel>(19);
#endif

// Lightweight stat & profiling macros
struct TStatId {};
#ifndef STATGROUP_Tickables
#define STATGROUP_Tickables 0
#endif
#ifndef RETURN_QUICK_DECLARE_CYCLE_STAT
#define RETURN_QUICK_DECLARE_CYCLE_STAT(StatName, GroupId) return TStatId{}
#endif
#ifndef TRACE_CPUPROFILER_EVENT_SCOPE
#define TRACE_CPUPROFILER_EVENT_SCOPE(Name)
#endif
#ifndef TRACE_CPUPROFILER_EVENT_SCOPE_STR
#define TRACE_CPUPROFILER_EVENT_SCOPE_STR(Name)
#endif
#ifndef TRACE_BOOKMARK
#define TRACE_BOOKMARK(...) ((void)0)
#endif
#ifndef SCOPED_NAMED_EVENT
#define SCOPED_NAMED_EVENT(Name, Color) ((void)(Color))
#endif
#ifndef SCOPED_NAMED_EVENT_FSTRING
#define SCOPED_NAMED_EVENT_FSTRING(Text, Color) ((void)(Text), (void)(Color))
#endif
#ifndef SCOPED_NAMED_EVENT_TEXT
#define SCOPED_NAMED_EVENT_TEXT(Text, Color) ((void)(Text), (void)(Color))
#endif

// Memory & C-String utilities
struct FMemory {
    static int32 Memcmp(const void* A, const void* B, size_t Count) { return std::memcmp(A, B, Count); }
    static void* Memcpy(void* Dest, const void* Src, size_t Count) { return std::memcpy(Dest, Src, Count); }
    static void* Memmove(void* Dest, const void* Src, size_t Count) { return std::memmove(Dest, Src, Count); }
    static void* Memset(void* Dest, uint8 Char, size_t Count) { return std::memset(Dest, Char, Count); }
    static void* Memzero(void* Dest, size_t Count) { return std::memset(Dest, 0, Count); }
};

struct FCString {
    static int32 Strcmp(const TCHAR* A, const TCHAR* B) { return std::strcmp(A ? A : "", B ? B : ""); }
    static int32 Stricmp(const TCHAR* A, const TCHAR* B) {
        if (!A) A = "";
        if (!B) B = "";
        while (*A && *B) {
            int ca = std::tolower(static_cast<unsigned char>(*A));
            int cb = std::tolower(static_cast<unsigned char>(*B));
            if (ca != cb) return ca - cb;
            ++A; ++B;
        }
        return std::tolower(static_cast<unsigned char>(*A)) - std::tolower(static_cast<unsigned char>(*B));
    }
    static int32 Strncmp(const TCHAR* A, const TCHAR* B, size_t N) { return std::strncmp(A ? A : "", B ? B : "", N); }
    static int32 Strlen(const TCHAR* S) { return S ? static_cast<int32>(std::strlen(S)) : 0; }
    static const TCHAR* Strstr(const TCHAR* Hay, const TCHAR* Needle) { return (Hay && Needle) ? std::strstr(Hay, Needle) : nullptr; }
    static const TCHAR* Strchr(const TCHAR* S, TCHAR C) { return S ? std::strchr(S, C) : nullptr; }
    static int32 Atoi(const TCHAR* S) { return S ? std::atoi(S) : 0; }
    static int64 Atoi64(const TCHAR* S) { return S ? static_cast<int64>(std::strtoll(S, nullptr, 10)) : 0; }
    static float Atof(const TCHAR* S) { return S ? std::strtof(S, nullptr) : 0.f; }
    static double Atod(const TCHAR* S) { return S ? std::strtod(S, nullptr) : 0.0; }
};

// Search case enum
namespace ESearchCase {
enum Type : uint8 {
    CaseSensitive = 0,
    IgnoreCase = 1
};
} // namespace ESearchCase

namespace ESearchDir {
enum Type : uint8 {
    FromStart = 0,
    FromEnd = 1
};
} // namespace ESearchDir

// FMath
struct FMath {
    template <typename T> static constexpr T Abs(T A) { return A < T(0) ? -A : A; }
    template <typename T> static constexpr T Min(T A, T B) { return A < B ? A : B; }
    template <typename T> static constexpr T Max(T A, T B) { return A > B ? A : B; }
    template <typename A, typename B, typename = std::enable_if_t<!std::is_same_v<A, B> && std::is_arithmetic_v<A> && std::is_arithmetic_v<B>>>
    static constexpr auto Min(A a, B b) -> std::common_type_t<A, B> {
        using R = std::common_type_t<A, B>;
        return static_cast<R>(a) < static_cast<R>(b) ? static_cast<R>(a) : static_cast<R>(b);
    }
    template <typename A, typename B, typename = std::enable_if_t<!std::is_same_v<A, B> && std::is_arithmetic_v<A> && std::is_arithmetic_v<B>>>
    static constexpr auto Max(A a, B b) -> std::common_type_t<A, B> {
        using R = std::common_type_t<A, B>;
        return static_cast<R>(a) > static_cast<R>(b) ? static_cast<R>(a) : static_cast<R>(b);
    }
    template <typename T> static constexpr T Min3(T A, T B, T C) { return Min(Min(A, B), C); }
    template <typename T> static constexpr T Max3(T A, T B, T C) { return Max(Max(A, B), C); }
    template <typename T> static constexpr T Clamp(T X, T Lo, T Hi) { return X < Lo ? Lo : (X > Hi ? Hi : X); }
    template <typename T> static constexpr T Square(T X) { return X * X; }
    template <typename T, typename U> static constexpr T Lerp(const T& A, const T& B, const U& Alpha) {
        return static_cast<T>(A + (B - A) * Alpha);
    }

    static double Sin(double Rad) { return std::sin(Rad); }
    static float Sin(float Rad) { return std::sin(Rad); }
    static double Cos(double Rad) { return std::cos(Rad); }
    static float Cos(float Rad) { return std::cos(Rad); }
    static double Tan(double Rad) { return std::tan(Rad); }
    static float Tan(float Rad) { return std::tan(Rad); }
    static double Asin(double V) { return std::asin(Clamp(V, -1.0, 1.0)); }
    static double Acos(double V) { return std::acos(Clamp(V, -1.0, 1.0)); }
    static double Atan2(double Y, double X) { return std::atan2(Y, X); }
    static float Atan2(float Y, float X) { return std::atan2(Y, X); }
    static double Sqrt(double V) { return std::sqrt(V); }
    static float Sqrt(float V) { return std::sqrt(V); }
    static double InvSqrt(double V) { return 1.0 / std::sqrt(V); }
    static double Pow(double A, double B) { return std::pow(A, B); }
    static double Fmod(double X, double Y) { return std::fmod(X, Y); }
    static float Fmod(float X, float Y) { return std::fmod(X, Y); }

    static constexpr double DegreesToRadians(double Deg) { return Deg * (PI / 180.0); }
    static constexpr float DegreesToRadians(float Deg) { return Deg * static_cast<float>(PI / 180.0); }
    static constexpr double RadiansToDegrees(double Rad) { return Rad * (180.0 / PI); }
    static constexpr float RadiansToDegrees(float Rad) { return Rad * static_cast<float>(180.0 / PI); }

    static int32 FloorToInt(double V) { return static_cast<int32>(std::floor(V)); }
    static int32 FloorToInt(float V) { return static_cast<int32>(std::floor(V)); }
    static double Floor(double V) { return std::floor(V); }
    static float Floor(float V) { return std::floor(V); }
    static float FloorToFloat(float V) { return std::floor(V); }
    static double FloorToDouble(double V) { return std::floor(V); }
    static int32 CeilToInt(double V) { return static_cast<int32>(std::ceil(V)); }
    static int32 CeilToInt(float V) { return static_cast<int32>(std::ceil(V)); }
    static float CeilToFloat(float V) { return std::ceil(V); }
    static double CeilToDouble(double V) { return std::ceil(V); }
    static int32 RoundToInt(double V) { return static_cast<int32>(std::floor(V + 0.5)); }
    static int32 RoundToInt(float V) { return static_cast<int32>(std::floor(V + 0.5f)); }
    static int32 TruncToInt(double V) { return static_cast<int32>(V); }
    static int32 TruncToInt(float V) { return static_cast<int32>(V); }
    static float RoundToFloat(float V) { return std::floor(V + 0.5f); }
    static double RoundToDouble(double V) { return std::floor(V + 0.5); }

    template <typename T>
    static constexpr T DivideAndRoundUp(T Dividend, T Divisor) {
        return (Dividend + Divisor - 1) / Divisor;
    }

    static int32 Rand() { return std::rand(); }
    static float FRand() { return static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX); }
    static bool RandBool() { return (std::rand() & 1) != 0; }
    static int32 RandRange(int32 Min, int32 Max) {
        if (Max <= Min) return Min;
        const uint32 Range = static_cast<uint32>(Max - Min) + 1u;
        return Min + static_cast<int32>(static_cast<uint32>(std::rand()) % Range);
    }
    static float FRandRange(float InMin, float InMax) {
        return InMin + (InMax - InMin) * FRand();
    }
    static double FRandRange(double InMin, double InMax) {
        return InMin + (InMax - InMin) * static_cast<double>(FRand());
    }
    static float RandRange(float InMin, float InMax) { return FRandRange(InMin, InMax); }
    static double RandRange(double InMin, double InMax) { return FRandRange(InMin, InMax); }

    template <typename T>
    static T InterpEaseIn(const T& A, const T& B, float Alpha, float Exp) {
        const float ModifiedAlpha = std::pow(Clamp(Alpha, 0.f, 1.f), Exp);
        return Lerp(A, B, ModifiedAlpha);
    }
    template <typename T>
    static T InterpEaseOut(const T& A, const T& B, float Alpha, float Exp) {
        const float ModifiedAlpha = 1.f - std::pow(1.f - Clamp(Alpha, 0.f, 1.f), Exp);
        return Lerp(A, B, ModifiedAlpha);
    }
    template <typename T>
    static T InterpEaseInOut(const T& A, const T& B, float Alpha, float Exp) {
        const float Clamped = Clamp(Alpha, 0.f, 1.f);
        const float ModifiedAlpha = (Clamped < 0.5f)
            ? (0.5f * std::pow(2.f * Clamped, Exp))
            : (1.f - 0.5f * std::pow(2.f * (1.f - Clamped), Exp));
        return Lerp(A, B, ModifiedAlpha);
    }
    static float FInterpTo(float Current, float Target, float DeltaTime, float InterpSpeed) {
        if (InterpSpeed <= 0.f) return Target;
        const float Dist = Target - Current;
        if (Square(Dist) < SMALL_NUMBER) return Target;
        const float DeltaMove = Dist * Clamp(DeltaTime * InterpSpeed, 0.f, 1.f);
        return Current + DeltaMove;
    }

    inline static double PointDistToSegmentSquared(const struct FVector& Point, const struct FVector& StartPoint, const struct FVector& EndPoint);
    inline static double PointDistToSegment(const struct FVector& Point, const struct FVector& StartPoint, const struct FVector& EndPoint);
    inline static struct FVector ClosestPointOnSegment(const struct FVector& Point, const struct FVector& StartPoint, const struct FVector& EndPoint);

    static bool IsFinite(double V) { return std::isfinite(V); }
    static bool IsFinite(float V) { return std::isfinite(V); }
    static bool IsNaN(double V) { return std::isnan(V); }
    static bool IsNearlyZero(double V, double Tol = SMALL_NUMBER) { return std::fabs(V) <= Tol; }
    static bool IsNearlyEqual(double A, double B, double Tol = SMALL_NUMBER) { return std::fabs(A - B) <= Tol; }

    static double UnwindDegrees(double A) {
        while (A > 180.0) A -= 360.0;
        while (A < -180.0) A += 360.0;
        return A;
    }
    static float UnwindDegrees(float A) {
        while (A > 180.f) A -= 360.f;
        while (A < -180.f) A += 360.f;
        return A;
    }
    static double FindDeltaAngleDegrees(double A1, double A2) {
        double Delta = A2 - A1;
        if (Delta > 180.0) Delta -= 360.0;
        else if (Delta < -180.0) Delta += 360.0;
        return UnwindDegrees(Delta);
    }
    static float FindDeltaAngleDegrees(float A1, float A2) {
        return static_cast<float>(FindDeltaAngleDegrees(static_cast<double>(A1), static_cast<double>(A2)));
    }
};

// Forward decls for math & string types
class FString;
struct FVector2D;
struct FVector;
struct FRotator;
struct FQuat;
struct FTransform;

struct FVector2f {
    float X = 0.f, Y = 0.f;
    FVector2f() = default;
    explicit FVector2f(float InF) : X(InF), Y(InF) {}
    FVector2f(float InX, float InY) : X(InX), Y(InY) {}

    FVector2f operator+(const FVector2f& O) const { return {X + O.X, Y + O.Y}; }
    FVector2f operator-(const FVector2f& O) const { return {X - O.X, Y - O.Y}; }
    FVector2f operator-() const { return {-X, -Y}; }
    FVector2f operator*(float S) const { return {X * S, Y * S}; }
    FVector2f operator*(const FVector2f& O) const { return {X * O.X, Y * O.Y}; }
    FVector2f operator/(float S) const { return {X / S, Y / S}; }
    FVector2f& operator+=(const FVector2f& O) { X += O.X; Y += O.Y; return *this; }
    FVector2f& operator-=(const FVector2f& O) { X -= O.X; Y -= O.Y; return *this; }
    FVector2f& operator*=(float S) { X *= S; Y *= S; return *this; }
    FVector2f& operator/=(float S) { X /= S; Y /= S; return *this; }
    bool operator==(const FVector2f& O) const { return X == O.X && Y == O.Y; }
    bool operator!=(const FVector2f& O) const { return !(*this == O); }
    static const FVector2f ZeroVector;

    float SizeSquared() const { return X * X + Y * Y; }
    float Size() const { return std::sqrt(SizeSquared()); }
    FVector2f GetSafeNormal(float Tolerance = static_cast<float>(SMALL_NUMBER),
                            const FVector2f& ResultIfZero = ZeroVector) const {
        const float Sq = SizeSquared();
        if (Sq == 1.f) return *this;
        if (Sq <= Tolerance) return ResultIfZero;
        const float Inv = 1.f / std::sqrt(Sq);
        return {X * Inv, Y * Inv};
    }
    static float DotProduct(const FVector2f& A, const FVector2f& B) { return A.X * B.X + A.Y * B.Y; }
};
inline const FVector2f FVector2f::ZeroVector{0.f, 0.f};
inline FVector2f operator*(float S, const FVector2f& V) { return {V.X * S, V.Y * S}; }
static_assert(sizeof(FVector2f) == 8, "FVector2f must remain tightly packed (8 bytes)");

struct FVector3f {
    float X = 0.f, Y = 0.f, Z = 0.f;
    FVector3f() = default;
    explicit FVector3f(float InF) : X(InF), Y(InF), Z(InF) {}
    FVector3f(float InX, float InY, float InZ) : X(InX), Y(InY), Z(InZ) {}

    FVector3f operator+(const FVector3f& O) const { return {X + O.X, Y + O.Y, Z + O.Z}; }
    FVector3f operator-(const FVector3f& O) const { return {X - O.X, Y - O.Y, Z - O.Z}; }
    FVector3f operator-() const { return {-X, -Y, -Z}; }
    FVector3f operator*(float S) const { return {X * S, Y * S, Z * S}; }
    FVector3f operator*(const FVector3f& O) const { return {X * O.X, Y * O.Y, Z * O.Z}; }
    FVector3f operator/(float S) const { return {X / S, Y / S, Z / S}; }
    FVector3f& operator+=(const FVector3f& O) { X += O.X; Y += O.Y; Z += O.Z; return *this; }
    FVector3f& operator-=(const FVector3f& O) { X -= O.X; Y -= O.Y; Z -= O.Z; return *this; }
    FVector3f& operator*=(float S) { X *= S; Y *= S; Z *= S; return *this; }
    FVector3f& operator/=(float S) { X /= S; Y /= S; Z /= S; return *this; }
    bool operator==(const FVector3f& O) const { return X == O.X && Y == O.Y && Z == O.Z; }
    bool operator!=(const FVector3f& O) const { return !(*this == O); }
    static const FVector3f ZeroVector;

    float SizeSquared() const { return X * X + Y * Y + Z * Z; }
    float Size() const { return std::sqrt(SizeSquared()); }
    FVector3f GetSafeNormal(float Tolerance = static_cast<float>(SMALL_NUMBER),
                            const FVector3f& ResultIfZero = ZeroVector) const {
        const float Sq = SizeSquared();
        if (Sq == 1.f) return *this;
        if (Sq <= Tolerance) return ResultIfZero;
        const float Inv = 1.f / std::sqrt(Sq);
        return {X * Inv, Y * Inv, Z * Inv};
    }
    bool Normalize(float Tolerance = static_cast<float>(SMALL_NUMBER)) {
        const float Sq = SizeSquared();
        if (Sq > Tolerance) {
            const float Inv = 1.f / std::sqrt(Sq);
            X *= Inv; Y *= Inv; Z *= Inv;
            return true;
        }
        return false;
    }
    static float DotProduct(const FVector3f& A, const FVector3f& B) { return A.X * B.X + A.Y * B.Y + A.Z * B.Z; }
    static FVector3f CrossProduct(const FVector3f& A, const FVector3f& B) {
        return {A.Y * B.Z - A.Z * B.Y, A.Z * B.X - A.X * B.Z, A.X * B.Y - A.Y * B.X};
    }
};
inline const FVector3f FVector3f::ZeroVector{0.f, 0.f, 0.f};
inline FVector3f operator*(float S, const FVector3f& V) { return {V.X * S, V.Y * S, V.Z * S}; }
static_assert(sizeof(FVector3f) == 12, "FVector3f must remain tightly packed (12 bytes)");

struct FVector4f {
    float X = 0.f, Y = 0.f, Z = 0.f, W = 0.f;
    FVector4f() = default;
    explicit FVector4f(float InF) : X(InF), Y(InF), Z(InF), W(InF) {}
    FVector4f(float InX, float InY, float InZ, float InW) : X(InX), Y(InY), Z(InZ), W(InW) {}

    FVector4f operator+(const FVector4f& O) const { return {X + O.X, Y + O.Y, Z + O.Z, W + O.W}; }
    FVector4f operator-(const FVector4f& O) const { return {X - O.X, Y - O.Y, Z - O.Z, W - O.W}; }
    FVector4f operator-() const { return {-X, -Y, -Z, -W}; }
    FVector4f operator*(float S) const { return {X * S, Y * S, Z * S, W * S}; }
    FVector4f operator*(const FVector4f& O) const { return {X * O.X, Y * O.Y, Z * O.Z, W * O.W}; }
    FVector4f operator/(float S) const { return {X / S, Y / S, Z / S, W / S}; }
    FVector4f& operator+=(const FVector4f& O) { X += O.X; Y += O.Y; Z += O.Z; W += O.W; return *this; }
    FVector4f& operator-=(const FVector4f& O) { X -= O.X; Y -= O.Y; Z -= O.Z; W -= O.W; return *this; }
    FVector4f& operator*=(float S) { X *= S; Y *= S; Z *= S; W *= S; return *this; }
    FVector4f& operator/=(float S) { X /= S; Y /= S; Z /= S; W /= S; return *this; }
    bool operator==(const FVector4f& O) const { return X == O.X && Y == O.Y && Z == O.Z && W == O.W; }
    bool operator!=(const FVector4f& O) const { return !(*this == O); }
    float SizeSquared() const { return X * X + Y * Y + Z * Z + W * W; }
    float Size() const { return std::sqrt(SizeSquared()); }
    static float DotProduct(const FVector4f& A, const FVector4f& B) {
        return A.X * B.X + A.Y * B.Y + A.Z * B.Z + A.W * B.W;
    }
};
inline FVector4f operator*(float S, const FVector4f& V) { return {V.X * S, V.Y * S, V.Z * S, V.W * S}; }
static_assert(sizeof(FVector4f) == 16, "FVector4f must remain tightly packed (16 bytes)");

struct FVector2D {
    double X = 0.0, Y = 0.0;
    FVector2D() = default;
    FVector2D(double InX, double InY) : X(InX), Y(InY) {}
    explicit FVector2D(const FVector2f& V) : X(V.X), Y(V.Y) {}

    static const FVector2D ZeroVector;

    FVector2D operator+(const FVector2D& O) const { return {X + O.X, Y + O.Y}; }
    FVector2D operator-(const FVector2D& O) const { return {X - O.X, Y - O.Y}; }
    FVector2D operator*(double S) const { return {X * S, Y * S}; }
    FVector2D operator*(const FVector2D& O) const { return {X * O.X, Y * O.Y}; }
    FVector2D operator/(double S) const { return {X / S, Y / S}; }
    FVector2D& operator*=(double S) { X *= S; Y *= S; return *this; }
    FVector2D& operator/=(double S) { X /= S; Y /= S; return *this; }
    FVector2D& operator/=(float S) { X /= static_cast<double>(S); Y /= static_cast<double>(S); return *this; }
    double Size() const { return std::sqrt(X * X + Y * Y); }
    double SizeSquared() const { return X * X + Y * Y; }
};
inline const FVector2D FVector2D::ZeroVector{0.0, 0.0};

struct FVector {
    double X = 0.0, Y = 0.0, Z = 0.0;

    FVector() = default;
    explicit FVector(double InF) : X(InF), Y(InF), Z(InF) {}
    FVector(double InX, double InY, double InZ) : X(InX), Y(InY), Z(InZ) {}
    explicit FVector(const FVector3f& V) : X(V.X), Y(V.Y), Z(V.Z) {}

    static const FVector ZeroVector;
    static const FVector OneVector;
    static const FVector UpVector;
    static const FVector DownVector;
    static const FVector ForwardVector;
    static const FVector BackwardVector;
    static const FVector RightVector;
    static const FVector LeftVector;

    FVector operator+(const FVector& O) const { return {X + O.X, Y + O.Y, Z + O.Z}; }
    FVector operator-(const FVector& O) const { return {X - O.X, Y - O.Y, Z - O.Z}; }
    FVector operator-() const { return {-X, -Y, -Z}; }
    FVector operator*(double S) const { return {X * S, Y * S, Z * S}; }
    FVector operator*(const FVector& O) const { return {X * O.X, Y * O.Y, Z * O.Z}; }
    FVector operator/(double S) const { return {X / S, Y / S, Z / S}; }
    FVector operator/(const FVector& O) const { return {X / O.X, Y / O.Y, Z / O.Z}; }

    FVector& operator+=(const FVector& O) { X += O.X; Y += O.Y; Z += O.Z; return *this; }
    FVector& operator-=(const FVector& O) { X -= O.X; Y -= O.Y; Z -= O.Z; return *this; }
    FVector& operator*=(double S) { X *= S; Y *= S; Z *= S; return *this; }
    FVector& operator*=(const FVector& O) { X *= O.X; Y *= O.Y; Z *= O.Z; return *this; }
    FVector& operator/=(double S) { X /= S; Y /= S; Z /= S; return *this; }
    FVector& operator/=(const FVector& O) { X /= O.X; Y /= O.Y; Z /= O.Z; return *this; }

    bool operator==(const FVector& O) const { return X == O.X && Y == O.Y && Z == O.Z; }
    bool operator!=(const FVector& O) const { return !(*this == O); }

    double Size() const { return std::sqrt(X * X + Y * Y + Z * Z); }
    double Length() const { return Size(); }
    double SizeSquared() const { return X * X + Y * Y + Z * Z; }
    double SquaredLength() const { return SizeSquared(); }
    double Size2D() const { return std::sqrt(X * X + Y * Y); }
    double SizeSquared2D() const { return X * X + Y * Y; }

    FVector GetAbs() const { return {std::fabs(X), std::fabs(Y), std::fabs(Z)}; }
    bool IsNearlyZero(double Tol = KINDA_SMALL_NUMBER) const {
        return std::fabs(X) <= Tol && std::fabs(Y) <= Tol && std::fabs(Z) <= Tol;
    }
    bool IsZero() const { return X == 0.0 && Y == 0.0 && Z == 0.0; }
    bool ContainsNaN() const { return std::isnan(X) || std::isnan(Y) || std::isnan(Z); }
    bool Equals(const FVector& O, double Tol = KINDA_SMALL_NUMBER) const {
        return std::fabs(X - O.X) <= Tol && std::fabs(Y - O.Y) <= Tol && std::fabs(Z - O.Z) <= Tol;
    }

    FVector GetSafeNormal(double Tol = SMALL_NUMBER, const FVector& ResultIfZero = ZeroVector) const {
        const double Sq = X * X + Y * Y + Z * Z;
        if (Sq == 1.0) return *this;
        if (Sq <= Tol) return ResultIfZero;
        const double Inv = 1.0 / std::sqrt(Sq);
        return {X * Inv, Y * Inv, Z * Inv};
    }
    FVector GetUnsafeNormal() const {
        const double Inv = 1.0 / std::sqrt(X * X + Y * Y + Z * Z);
        return {X * Inv, Y * Inv, Z * Inv};
    }
    bool Normalize(double Tol = SMALL_NUMBER) {
        const double Sq = X * X + Y * Y + Z * Z;
        if (Sq > Tol) {
            const double Inv = 1.0 / std::sqrt(Sq);
            X *= Inv; Y *= Inv; Z *= Inv;
            return true;
        }
        return false;
    }
    FVector GetSafeNormal2D(double Tol = SMALL_NUMBER, const FVector& ResultIfZero = ZeroVector) const {
        const double Sq = X * X + Y * Y;
        if (Sq <= Tol) return ResultIfZero;
        const double Inv = 1.0 / std::sqrt(Sq);
        return {X * Inv, Y * Inv, 0.0};
    }
    FVector GetClampedToMaxSize(double MaxSize) const {
        if (MaxSize < KINDA_SMALL_NUMBER) return ZeroVector;
        const double VSq = SizeSquared();
        if (VSq > MaxSize * MaxSize) {
            const double Scale = MaxSize / std::sqrt(VSq);
            return {X * Scale, Y * Scale, Z * Scale};
        }
        return *this;
    }
    FVector GetClampedToSize(double Min, double Max) const {
        const double VecSize = Size();
        if (VecSize < SMALL_NUMBER) return ZeroVector;
        const double Clamped = FMath::Clamp(VecSize, Min, Max);
        return (*this) * (Clamped / VecSize);
    }

    inline FRotator Rotation() const;
    inline FRotator ToOrientationRotator() const;
    inline FQuat ToOrientationQuat() const;
    inline FString ToString() const;

    static double DotProduct(const FVector& A, const FVector& B) { return A.X * B.X + A.Y * B.Y + A.Z * B.Z; }
    static double Dot(const FVector& A, const FVector& B) { return DotProduct(A, B); }
    static FVector CrossProduct(const FVector& A, const FVector& B) {
        return {A.Y * B.Z - A.Z * B.Y, A.Z * B.X - A.X * B.Z, A.X * B.Y - A.Y * B.X};
    }
    static FVector Cross(const FVector& A, const FVector& B) { return CrossProduct(A, B); }
    static double Distance(const FVector& A, const FVector& B) { return (A - B).Size(); }
    static double Dist(const FVector& A, const FVector& B) { return Distance(A, B); }
    static double DistSquared(const FVector& A, const FVector& B) { return (A - B).SizeSquared(); }
    static double Dist2D(const FVector& A, const FVector& B) { return (A - B).Size2D(); }
    static double DistSquared2D(const FVector& A, const FVector& B) { return (A - B).SizeSquared2D(); }
    static FVector VectorPlaneProject(const FVector& V, const FVector& PlaneNormal) {
        return V - PlaneNormal * DotProduct(V, PlaneNormal);
    }
};
inline FVector operator*(double S, const FVector& V) { return V * S; }

inline FVector FMath::ClosestPointOnSegment(const FVector& Point, const FVector& StartPoint, const FVector& EndPoint) {
    const FVector Segment = EndPoint - StartPoint;
    const double SegLenSq = Segment.SizeSquared();
    if (SegLenSq <= SMALL_NUMBER) return StartPoint;
    const double T = Clamp(FVector::DotProduct(Point - StartPoint, Segment) / SegLenSq, 0.0, 1.0);
    return StartPoint + Segment * T;
}
inline double FMath::PointDistToSegmentSquared(const FVector& Point, const FVector& StartPoint, const FVector& EndPoint) {
    return FVector::DistSquared(Point, ClosestPointOnSegment(Point, StartPoint, EndPoint));
}
inline double FMath::PointDistToSegment(const FVector& Point, const FVector& StartPoint, const FVector& EndPoint) {
    return std::sqrt(PointDistToSegmentSquared(Point, StartPoint, EndPoint));
}

inline const FVector FVector::ZeroVector{0.0, 0.0, 0.0};
inline const FVector FVector::OneVector{1.0, 1.0, 1.0};
inline const FVector FVector::UpVector{0.0, 0.0, 1.0};
inline const FVector FVector::DownVector{0.0, 0.0, -1.0};
inline const FVector FVector::ForwardVector{1.0, 0.0, 0.0};
inline const FVector FVector::BackwardVector{-1.0, 0.0, 0.0};
inline const FVector FVector::RightVector{0.0, 1.0, 0.0};
inline const FVector FVector::LeftVector{0.0, -1.0, 0.0};

struct FQuat {
    double X = 0.0, Y = 0.0, Z = 0.0, W = 1.0;

    FQuat() = default;
    FQuat(double InX, double InY, double InZ, double InW) : X(InX), Y(InY), Z(InZ), W(InW) {}
    FQuat(const FVector& Axis, double AngleRad) {
        const double Half = 0.5 * AngleRad;
        const double S = std::sin(Half);
        const double C = std::cos(Half);
        FVector N = Axis.GetSafeNormal();
        X = N.X * S; Y = N.Y * S; Z = N.Z * S; W = C;
    }
    inline explicit FQuat(const FRotator& R);

    static const FQuat Identity;

    FQuat operator*(const FQuat& Q) const {
        return {
            W * Q.X + X * Q.W + Y * Q.Z - Z * Q.Y,
            W * Q.Y - X * Q.Z + Y * Q.W + Z * Q.X,
            W * Q.Z + X * Q.Y - Y * Q.X + Z * Q.W,
            W * Q.W - X * Q.X - Y * Q.Y - Z * Q.Z
        };
    }

    FQuat Inverse() const { return {-X, -Y, -Z, W}; }

    FQuat GetNormalized(double Tol = SMALL_NUMBER) const {
        const double Sq = X * X + Y * Y + Z * Z + W * W;
        if (Sq > Tol) {
            const double Inv = 1.0 / std::sqrt(Sq);
            return {X * Inv, Y * Inv, Z * Inv, W * Inv};
        }
        return Identity;
    }

    FVector RotateVector(const FVector& V) const {
        const FVector Q(X, Y, Z);
        const FVector T = FVector::CrossProduct(Q, V) * 2.0;
        return V + T * W + FVector::CrossProduct(Q, T);
    }

    FVector UnrotateVector(const FVector& V) const {
        return Inverse().RotateVector(V);
    }

    inline FRotator Rotator() const;

    static FQuat Slerp(const FQuat& Quat1, const FQuat& Quat2, double SlerpVal) {
        double CosAngle = Quat1.X * Quat2.X + Quat1.Y * Quat2.Y + Quat1.Z * Quat2.Z + Quat1.W * Quat2.W;
        FQuat Q2 = Quat2;
        if (CosAngle < 0.0) {
            CosAngle = -CosAngle;
            Q2 = FQuat(-Q2.X, -Q2.Y, -Q2.Z, -Q2.W);
        }
        double S0, S1;
        if (CosAngle > 0.999999) {
            S0 = 1.0 - SlerpVal;
            S1 = SlerpVal;
        } else {
            double Angle = std::acos(FMath::Clamp(CosAngle, -1.0, 1.0));
            double InvSin = 1.0 / std::sin(Angle);
            S0 = std::sin((1.0 - SlerpVal) * Angle) * InvSin;
            S1 = std::sin(SlerpVal * Angle) * InvSin;
        }
        return FQuat(Quat1.X * S0 + Q2.X * S1,
                     Quat1.Y * S0 + Q2.Y * S1,
                     Quat1.Z * S0 + Q2.Z * S1,
                     Quat1.W * S0 + Q2.W * S1).GetNormalized();
    }

    static FQuat FindBetweenNormals(const FVector& A, const FVector& B) {
        const double WVal = 1.0 + FVector::DotProduct(A, B);
        if (WVal < 1e-6) {
            FVector Ortho = (std::fabs(A.X) > std::fabs(A.Z)) ? FVector(-A.Y, A.X, 0.0) : FVector(0.0, -A.Z, A.Y);
            Ortho = Ortho.GetSafeNormal(SMALL_NUMBER, FVector::RightVector);
            return FQuat(Ortho.X, Ortho.Y, Ortho.Z, 0.0).GetNormalized();
        }
        FVector C = FVector::CrossProduct(A, B);
        return FQuat(C.X, C.Y, C.Z, WVal).GetNormalized();
    }

    static FQuat FindBetweenVectors(const FVector& A, const FVector& B) {
        const double NormAB = std::sqrt(A.SizeSquared() * B.SizeSquared());
        if (NormAB <= SMALL_NUMBER) return Identity;
        return FindBetweenNormals(A.GetSafeNormal(), B.GetSafeNormal());
    }
};
inline const FQuat FQuat::Identity{0.0, 0.0, 0.0, 1.0};

struct FRotator {
    double Pitch = 0.0; // Rotation around right axis (Y)
    double Yaw   = 0.0; // Rotation around up axis (Z)
    double Roll  = 0.0; // Rotation around forward axis (X)

    FRotator() = default;
    explicit FRotator(double InF) : Pitch(InF), Yaw(InF), Roll(InF) {}
    FRotator(double InPitch, double InYaw, double InRoll) : Pitch(InPitch), Yaw(InYaw), Roll(InRoll) {}
    explicit FRotator(const FQuat& Q) { *this = Q.Rotator(); }

    static const FRotator ZeroRotator;

    FRotator operator+(const FRotator& O) const { return {Pitch + O.Pitch, Yaw + O.Yaw, Roll + O.Roll}; }
    FRotator operator-(const FRotator& O) const { return {Pitch - O.Pitch, Yaw - O.Yaw, Roll - O.Roll}; }
    FRotator operator*(double S) const { return {Pitch * S, Yaw * S, Roll * S}; }

    FQuat Quaternion() const {
        const double DegToHalfRad = PI / 360.0;
        const double SP = std::sin(Pitch * DegToHalfRad), CP = std::cos(Pitch * DegToHalfRad);
        const double SY = std::sin(Yaw   * DegToHalfRad), CY = std::cos(Yaw   * DegToHalfRad);
        const double SR = std::sin(Roll  * DegToHalfRad), CR = std::cos(Roll  * DegToHalfRad);
        return FQuat(
             CR * SP * SY - SR * CP * CY,
            -CR * SP * CY - SR * CP * SY,
             CR * CP * SY - SR * SP * CY,
             CR * CP * CY + SR * SP * SY
        );
    }

    FVector Vector() const {
        const double P = FMath::DegreesToRadians(Pitch);
        const double Y = FMath::DegreesToRadians(Yaw);
        const double CP = std::cos(P);
        return {CP * std::cos(Y), CP * std::sin(Y), std::sin(P)};
    }

    FVector RotateVector(const FVector& V) const { return Quaternion().RotateVector(V); }
    FVector UnrotateVector(const FVector& V) const { return Quaternion().UnrotateVector(V); }
    FRotator GetInverse() const { return Quaternion().Inverse().Rotator(); }
    FRotator GetNormalized() const {
        return {FMath::UnwindDegrees(Pitch), FMath::UnwindDegrees(Yaw), FMath::UnwindDegrees(Roll)};
    }
};
inline const FRotator FRotator::ZeroRotator{0.0, 0.0, 0.0};

inline FQuat::FQuat(const FRotator& R) { *this = R.Quaternion(); }

inline FRotator FQuat::Rotator() const {
    const double SingularityTest = Z * X - W * Y;
    const double YawY = 2.0 * (W * Z + X * Y);
    const double YawX = (1.0 - 2.0 * (Y * Y + Z * Z));
    const double SingularityThreshold = 0.4999995;
    const double RadToDeg = 180.0 / PI;
    FRotator R;
    if (SingularityTest < -SingularityThreshold) {
        R.Pitch = -90.0;
        R.Yaw = std::atan2(YawY, YawX) * RadToDeg;
        R.Roll = FMath::UnwindDegrees(-R.Yaw - (2.0 * std::atan2(X, W) * RadToDeg));
    } else if (SingularityTest > SingularityThreshold) {
        R.Pitch = 90.0;
        R.Yaw = std::atan2(YawY, YawX) * RadToDeg;
        R.Roll = FMath::UnwindDegrees(R.Yaw - (2.0 * std::atan2(X, W) * RadToDeg));
    } else {
        R.Pitch = std::asin(2.0 * SingularityTest) * RadToDeg;
        R.Yaw = std::atan2(YawY, YawX) * RadToDeg;
        R.Roll = std::atan2(-2.0 * (W * X + Y * Z), (1.0 - 2.0 * (X * X + Y * Y))) * RadToDeg;
    }
    return R;
}

inline FRotator FVector::Rotation() const {
    FRotator R;
    R.Yaw = std::atan2(Y, X) * (180.0 / PI);
    R.Pitch = std::atan2(Z, std::sqrt(X * X + Y * Y)) * (180.0 / PI);
    R.Roll = 0.0;
    return R;
}
inline FRotator FVector::ToOrientationRotator() const { return Rotation(); }
inline FQuat FVector::ToOrientationQuat() const { return Rotation().Quaternion(); }

struct FMatrix {
    double M[4][4]{};

    FMatrix() {
        M[0][0] = M[1][1] = M[2][2] = M[3][3] = 1.0;
    }
    FMatrix(const FVector& InX, const FVector& InY, const FVector& InZ, const FVector& InW) {
        M[0][0] = InX.X; M[0][1] = InX.Y; M[0][2] = InX.Z; M[0][3] = 0.0;
        M[1][0] = InY.X; M[1][1] = InY.Y; M[1][2] = InY.Z; M[1][3] = 0.0;
        M[2][0] = InZ.X; M[2][1] = InZ.Y; M[2][2] = InZ.Z; M[2][3] = 0.0;
        M[3][0] = InW.X; M[3][1] = InW.Y; M[3][2] = InW.Z; M[3][3] = 1.0;
    }

    FQuat ToQuat() const {
        // Shepperd's method from UE row-major basis rows (X=M[0], Y=M[1], Z=M[2])
        double tr = M[0][0] + M[1][1] + M[2][2];
        FQuat q;
        if (tr > 0.0) {
            double s = std::sqrt(tr + 1.0);
            q.W = s * 0.5;
            double inv = 0.5 / s;
            q.X = (M[1][2] - M[2][1]) * inv;
            q.Y = (M[2][0] - M[0][2]) * inv;
            q.Z = (M[0][1] - M[1][0]) * inv;
        } else {
            int i = 0;
            if (M[1][1] > M[0][0]) i = 1;
            if (M[2][2] > M[i][i]) i = 2;
            static constexpr int nxt[3] = {1, 2, 0};
            int j = nxt[i], k = nxt[j];
            double s = std::sqrt(M[i][i] - M[j][j] - M[k][k] + 1.0);
            double qt[4];
            qt[i] = 0.5 * s;
            double inv = (s != 0.0) ? (0.5 / s) : 0.0;
            qt[3] = (M[j][k] - M[k][j]) * inv;
            qt[j] = (M[i][j] + M[j][i]) * inv;
            qt[k] = (M[i][k] + M[k][i]) * inv;
            q = FQuat(qt[0], qt[1], qt[2], qt[3]);
        }
        return q.GetNormalized();
    }

    FRotator Rotator() const { return ToQuat().Rotator(); }
};

struct FRotationMatrix : public FMatrix {
    using FMatrix::FMatrix;
    static FMatrix MakeFromXZ(const FVector& XAxis, const FVector& ZAxis) {
        FVector X = XAxis.GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector);
        FVector Y = FVector::CrossProduct(ZAxis, X).GetSafeNormal(SMALL_NUMBER, FVector::RightVector);
        FVector Z = FVector::CrossProduct(X, Y).GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
        return FMatrix(X, Y, Z, FVector::ZeroVector);
    }
    static FMatrix MakeFromXY(const FVector& XAxis, const FVector& YAxis) {
        FVector X = XAxis.GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector);
        FVector Z = FVector::CrossProduct(X, YAxis).GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
        FVector Y = FVector::CrossProduct(Z, X).GetSafeNormal(SMALL_NUMBER, FVector::RightVector);
        return FMatrix(X, Y, Z, FVector::ZeroVector);
    }
    static FMatrix MakeFromYX(const FVector& YAxis, const FVector& XAxis) {
        FVector Y = YAxis.GetSafeNormal(SMALL_NUMBER, FVector::RightVector);
        FVector Z = FVector::CrossProduct(XAxis, Y).GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
        FVector X = FVector::CrossProduct(Y, Z).GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector);
        return FMatrix(X, Y, Z, FVector::ZeroVector);
    }
    static FMatrix MakeFromZX(const FVector& ZAxis, const FVector& XAxis) {
        FVector Z = ZAxis.GetSafeNormal(SMALL_NUMBER, FVector::UpVector);
        FVector Y = FVector::CrossProduct(Z, XAxis).GetSafeNormal(SMALL_NUMBER, FVector::RightVector);
        FVector X = FVector::CrossProduct(Y, Z).GetSafeNormal(SMALL_NUMBER, FVector::ForwardVector);
        return FMatrix(X, Y, Z, FVector::ZeroVector);
    }
};

struct FTransform {
    FQuat Rotation = FQuat::Identity;
    FVector Translation = FVector::ZeroVector;
    FVector Scale3D = FVector::OneVector;

    FTransform() = default;
    explicit FTransform(const FVector& InTranslation) : Translation(InTranslation) {}
    explicit FTransform(const FQuat& InRotation) : Rotation(InRotation) {}
    explicit FTransform(const FRotator& InRotation) : Rotation(InRotation.Quaternion()) {}
    FTransform(const FQuat& InRotation, const FVector& InTranslation, const FVector& InScale = FVector::OneVector)
        : Rotation(InRotation), Translation(InTranslation), Scale3D(InScale) {}
    FTransform(const FRotator& InRotation, const FVector& InTranslation, const FVector& InScale = FVector::OneVector)
        : Rotation(InRotation.Quaternion()), Translation(InTranslation), Scale3D(InScale) {}

    static const FTransform Identity;

    const FVector& GetLocation() const { return Translation; }
    const FVector& GetTranslation() const { return Translation; }
    const FQuat& GetRotation() const { return Rotation; }
    const FVector& GetScale3D() const { return Scale3D; }
    FRotator Rotator() const { return Rotation.Rotator(); }

    void SetLocation(const FVector& L) { Translation = L; }
    void SetTranslation(const FVector& T) { Translation = T; }
    void SetRotation(const FQuat& R) { Rotation = R; }
    void SetScale3D(const FVector& S) { Scale3D = S; }

    FVector TransformPosition(const FVector& V) const {
        return Rotation.RotateVector(V * Scale3D) + Translation;
    }
    FVector TransformPositionNoScale(const FVector& V) const {
        return Rotation.RotateVector(V) + Translation;
    }
    FVector TransformVector(const FVector& V) const {
        return Rotation.RotateVector(V * Scale3D);
    }
    FVector TransformVectorNoScale(const FVector& V) const {
        return Rotation.RotateVector(V);
    }
    FVector InverseTransformPosition(const FVector& V) const {
        FVector InvS(Scale3D.X != 0.0 ? 1.0 / Scale3D.X : 0.0,
                     Scale3D.Y != 0.0 ? 1.0 / Scale3D.Y : 0.0,
                     Scale3D.Z != 0.0 ? 1.0 / Scale3D.Z : 0.0);
        return Rotation.UnrotateVector(V - Translation) * InvS;
    }
    FVector InverseTransformVector(const FVector& V) const {
        FVector InvS(Scale3D.X != 0.0 ? 1.0 / Scale3D.X : 0.0,
                     Scale3D.Y != 0.0 ? 1.0 / Scale3D.Y : 0.0,
                     Scale3D.Z != 0.0 ? 1.0 / Scale3D.Z : 0.0);
        return Rotation.UnrotateVector(V) * InvS;
    }

    FTransform Inverse() const {
        FQuat InvR = Rotation.Inverse();
        FVector InvS(Scale3D.X != 0.0 ? 1.0 / Scale3D.X : 0.0,
                     Scale3D.Y != 0.0 ? 1.0 / Scale3D.Y : 0.0,
                     Scale3D.Z != 0.0 ? 1.0 / Scale3D.Z : 0.0);
        FVector InvT = InvR.RotateVector(-Translation) * InvS;
        return FTransform(InvR, InvT, InvS);
    }

    // UE convention: A * B transforms by A first, then B (i.e., Local * Parent = World)
    FTransform operator*(const FTransform& Parent) const {
        FTransform Out;
        Out.Rotation = (Parent.Rotation * Rotation).GetNormalized();
        Out.Scale3D = Parent.Scale3D * Scale3D;
        Out.Translation = Parent.Rotation.RotateVector(Parent.Scale3D * Translation) + Parent.Translation;
        return Out;
    }
    FTransform& operator*=(const FTransform& Parent) {
        *this = (*this) * Parent;
        return *this;
    }

    // Exact UE GetRelativeTransform: returns C such that C * Other == *this
    FTransform GetRelativeTransform(const FTransform& Other) const {
        FVector InvS(Other.Scale3D.X != 0.0 ? 1.0 / Other.Scale3D.X : 0.0,
                     Other.Scale3D.Y != 0.0 ? 1.0 / Other.Scale3D.Y : 0.0,
                     Other.Scale3D.Z != 0.0 ? 1.0 / Other.Scale3D.Z : 0.0);
        FTransform Out;
        Out.Scale3D = Scale3D * InvS;
        Out.Rotation = (Other.Rotation.Inverse() * Rotation).GetNormalized();
        Out.Translation = Other.Rotation.UnrotateVector(Translation - Other.Translation) * InvS;
        return Out;
    }
};
inline const FTransform FTransform::Identity{};

struct FColor {
    uint8 B = 0, G = 0, R = 0, A = 255;

    FColor() = default;
    FColor(uint8 InR, uint8 InG, uint8 InB, uint8 InA = 255) : B(InB), G(InG), R(InR), A(InA) {}
    explicit FColor(uint32 InColor) {
        A = static_cast<uint8>((InColor >> 24) & 0xFFu);
        R = static_cast<uint8>((InColor >> 16) & 0xFFu);
        G = static_cast<uint8>((InColor >> 8) & 0xFFu);
        B = static_cast<uint8>(InColor & 0xFFu);
    }

    uint32 DWColor() const {
        return (static_cast<uint32>(A) << 24) | (static_cast<uint32>(R) << 16) |
               (static_cast<uint32>(G) << 8) | static_cast<uint32>(B);
    }

    bool operator==(const FColor& O) const { return R == O.R && G == O.G && B == O.B && A == O.A; }
    bool operator!=(const FColor& O) const { return !(*this == O); }

    static const FColor White;
    static const FColor Black;
    static const FColor Transparent;
    static const FColor Red;
    static const FColor Green;
    static const FColor Blue;
    static const FColor Yellow;
    static const FColor Cyan;
    static const FColor Magenta;
    static const FColor Orange;
    static const FColor Purple;
    static const FColor Turquoise;
    static const FColor Silver;
    static const FColor Emerald;
};
inline const FColor FColor::White{255, 255, 255, 255};
inline const FColor FColor::Black{0, 0, 0, 255};
inline const FColor FColor::Transparent{0, 0, 0, 0};
inline const FColor FColor::Red{255, 0, 0, 255};
inline const FColor FColor::Green{0, 255, 0, 255};
inline const FColor FColor::Blue{0, 0, 255, 255};
inline const FColor FColor::Yellow{255, 255, 0, 255};
inline const FColor FColor::Cyan{0, 255, 255, 255};
inline const FColor FColor::Magenta{255, 0, 255, 255};
inline const FColor FColor::Orange{243, 156, 18, 255};
inline const FColor FColor::Purple{169, 7, 228, 255};
inline const FColor FColor::Turquoise{26, 188, 156, 255};
inline const FColor FColor::Silver{189, 195, 199, 255};
inline const FColor FColor::Emerald{46, 204, 113, 255};

struct FLinearColor {
    float R = 0.f, G = 0.f, B = 0.f, A = 1.f;

    FLinearColor() = default;
    FLinearColor(float InR, float InG, float InB, float InA = 1.f) : R(InR), G(InG), B(InB), A(InA) {}
    explicit FLinearColor(const FColor& C)
        : R(C.R / 255.f), G(C.G / 255.f), B(C.B / 255.f), A(C.A / 255.f) {}

    float& Component(int32 Index) { return (&R)[Index]; }
    const float& Component(int32 Index) const { return (&R)[Index]; }

    FColor ToFColor(bool bSRGB) const {
        auto toByte = [bSRGB](float v) -> uint8 {
            v = FMath::Clamp(v, 0.f, 1.f);
            if (bSRGB) v = (v <= 0.0031308f) ? (v * 12.92f) : (1.055f * std::pow(v, 1.f / 2.4f) - 0.055f);
            return static_cast<uint8>(FMath::Clamp(std::round(v * 255.f), 0.f, 255.f));
        };
        return FColor(toByte(R), toByte(G), toByte(B), static_cast<uint8>(FMath::Clamp(std::round(A * 255.f), 0.f, 255.f)));
    }

    static const FLinearColor White;
    static const FLinearColor Black;
    static const FLinearColor Red;
    static const FLinearColor Green;
    static const FLinearColor Blue;
    static const FLinearColor Yellow;
    static const FLinearColor Gray;
    static const FLinearColor Transparent;
};
inline const FLinearColor FLinearColor::White{1.f, 1.f, 1.f, 1.f};
inline const FLinearColor FLinearColor::Black{0.f, 0.f, 0.f, 1.f};
inline const FLinearColor FLinearColor::Red{1.f, 0.f, 0.f, 1.f};
inline const FLinearColor FLinearColor::Green{0.f, 1.f, 0.f, 1.f};
inline const FLinearColor FLinearColor::Blue{0.f, 0.f, 1.f, 1.f};
inline const FLinearColor FLinearColor::Yellow{1.f, 1.f, 0.f, 1.f};
inline const FLinearColor FLinearColor::Gray{0.5f, 0.5f, 0.5f, 1.f};
inline const FLinearColor FLinearColor::Transparent{0.f, 0.f, 0.f, 0.f};

// FRandomStream
struct FRandomStream {
    int32 InitialSeed = 0;
    mutable uint32 Seed = 0;

    FRandomStream() = default;
    explicit FRandomStream(int32 InSeed) : InitialSeed(InSeed), Seed(static_cast<uint32>(InSeed)) {}
    explicit FRandomStream(float InSeed)
        : InitialSeed(static_cast<int32>(InSeed)), Seed(static_cast<uint32>(static_cast<int32>(InSeed))) {}

    void Initialize(int32 InSeed) {
        InitialSeed = InSeed;
        Seed = static_cast<uint32>(InSeed);
    }
    void Reset() const { Seed = static_cast<uint32>(InitialSeed); }
    int32 GetInitialSeed() const { return InitialSeed; }
    int32 GetCurrentSeed() const { return static_cast<int32>(Seed); }

    uint32 GetUnsignedInt() const {
        Seed = (Seed * 196314165u) + 907633515u;
        return Seed;
    }
    float GetFraction() const {
        return static_cast<float>(GetUnsignedInt() >> 8) / static_cast<float>(1u << 24);
    }
    float FRand() const { return GetFraction(); }
    float FRandRange(float InMin, float InMax) const {
        return InMin + (InMax - InMin) * GetFraction();
    }
    double FRandRange(double InMin, double InMax) const {
        return InMin + (InMax - InMin) * static_cast<double>(GetFraction());
    }
    int32 RandRange(int32 InMin, int32 InMax) const {
        if (InMax <= InMin) return InMin;
        const uint32 Range = static_cast<uint32>(InMax - InMin) + 1u;
        return InMin + static_cast<int32>(GetUnsignedInt() % Range);
    }
    int32 RandHelper(int32 A) const {
        return (A > 0) ? static_cast<int32>(GetUnsignedInt() % static_cast<uint32>(A)) : 0;
    }
};

// GetTypeHash & HashCombine
inline uint32 HashCombine(uint32 A, uint32 B) {
    return A ^ (B + 0x9e3779b9u + (A << 6) + (A >> 2));
}

template <typename T, typename = std::enable_if_t<std::is_integral_v<T> || std::is_enum_v<T>>>
inline uint32 GetTypeHash(T Val) {
    return static_cast<uint32>(std::hash<uint64>{}(static_cast<uint64>(Val)));
}
inline uint32 GetTypeHash(float Val) { return static_cast<uint32>(std::hash<float>{}(Val)); }
inline uint32 GetTypeHash(double Val) { return static_cast<uint32>(std::hash<double>{}(Val)); }
inline uint32 GetTypeHash(const void* Ptr) { return static_cast<uint32>(std::hash<const void*>{}(Ptr)); }

namespace ooo_detail {
template <typename T, typename = void>
struct HasGetTypeHash : std::false_type {};

template <typename T>
struct HasGetTypeHash<T, std::void_t<decltype(GetTypeHash(std::declval<const T&>()))>> : std::true_type {};

template <typename K>
struct TMapKeyHasher {
    size_t operator()(const K& Key) const noexcept {
        if constexpr (HasGetTypeHash<K>::value) {
            return static_cast<size_t>(GetTypeHash(Key));
        } else {
            return std::hash<K>{}(Key);
        }
    }
};
} // namespace ooo_detail

// Forward decl for TObjectPtr so TArray converting ctor can reference it
template <typename T> class TObjectPtr;

// TArray
enum class EAllowShrinking : uint8 {
    No  = 0,
    Yes = 1
};

template <typename T>
class TArray {
public:
    using ElementType = T;

    TArray() = default;
    TArray(std::initializer_list<T> Init) : Data(Init) {}
    template <typename U, typename = std::enable_if_t<std::is_pointer_v<T> && std::is_convertible_v<U*, T>>>
    TArray(const TArray<TObjectPtr<U>>& Other) {
        Data.reserve(static_cast<size_t>(Other.Num()));
        for (int32 i = 0; i < Other.Num(); ++i) Data.push_back(Other[i].Get());
    }

    int32 Num() const { return static_cast<int32>(Data.size()); }
    bool IsEmpty() const { return Data.empty(); }
    bool IsValidIndex(int32 Idx) const { return Idx >= 0 && Idx < Num(); }

    void Reserve(int32 N) { if (N > 0) Data.reserve(static_cast<size_t>(N)); }
    void Reset(int32 NewSize = 0) { Data.clear(); if (NewSize > 0) Data.reserve(static_cast<size_t>(NewSize)); }
    void Empty(int32 Slack = 0) { Data.clear(); if (Slack > 0) Data.reserve(static_cast<size_t>(Slack)); }
    void Shrink() { Data.shrink_to_fit(); }
    void SetNum(int32 NewNum) { Data.resize(static_cast<size_t>(std::max(0, NewNum))); }
    void SetNumZeroed(int32 NewNum) { Data.resize(static_cast<size_t>(std::max(0, NewNum)), T{}); }
    void SetNumUninitialized(int32 NewNum) { Data.resize(static_cast<size_t>(std::max(0, NewNum))); }
    void Init(const T& Val, int32 Count) { Data.assign(static_cast<size_t>(std::max(0, Count)), Val); }

    int32 AddZeroed(int32 Count = 1) {
        int32 Start = Num();
        for (int32 i = 0; i < Count; ++i) Data.emplace_back();
        return Start;
    }

    int32 Add(const T& Item) { Data.push_back(Item); return Num() - 1; }
    int32 Add(T&& Item) { Data.push_back(std::move(Item)); return Num() - 1; }
    void Push(const T& Item) { Data.push_back(Item); }
    void Push(T&& Item) { Data.push_back(std::move(Item)); }
    T& Top() { return Data.back(); }
    const T& Top() const { return Data.back(); }
    int32 AddUnique(const T& Item) {
        for (int32 i = 0; i < Num(); ++i) if (Data[static_cast<size_t>(i)] == Item) return i;
        return Add(Item);
    }
    template <typename... Args>
    int32 Emplace(Args&&... args) { Data.emplace_back(std::forward<Args>(args)...); return Num() - 1; }
    int32 Insert(const T& Item, int32 Index) {
        int32 Clamped = FMath::Clamp(Index, 0, Num());
        Data.insert(Data.begin() + Clamped, Item);
        return Clamped;
    }
    template <typename... Args>
    int32 EmplaceAt(int32 Index, Args&&... args) {
        int32 Clamped = FMath::Clamp(Index, 0, Num());
        Data.emplace(Data.begin() + Clamped, std::forward<Args>(args)...);
        return Clamped;
    }

    void Append(const TArray<T>& Other) { Data.insert(Data.end(), Other.Data.begin(), Other.Data.end()); }
    void Append(const T* Ptr, int32 Count) {
        if (Ptr && Count > 0) Data.insert(Data.end(), Ptr, Ptr + Count);
    }
    void RemoveAt(int32 Index, int32 Count = 1, bool bAllowShrinking = true) {
        (void)bAllowShrinking;
        if (Index < 0 || Count <= 0 || Index >= Num()) return;
        int32 EndIdx = FMath::Min(Index + Count, Num());
        Data.erase(Data.begin() + Index, Data.begin() + EndIdx);
    }
    template <typename... Args>
    T& Emplace_GetRef(Args&&... args) {
        Data.emplace_back(std::forward<Args>(args)...);
        return Data.back();
    }
    void Empty(int32 Slack, EAllowShrinking AllowShrinking) { (void)AllowShrinking; Empty(Slack); }
    void Reset(int32 NewSize, EAllowShrinking AllowShrinking) { (void)AllowShrinking; Reset(NewSize); }
    void RemoveAt(int32 Index, int32 Count, EAllowShrinking AllowShrinking) { (void)AllowShrinking; RemoveAt(Index, Count); }
    void RemoveAt(int32 Index, EAllowShrinking AllowShrinking) { (void)AllowShrinking; RemoveAt(Index, 1); }
    void RemoveAtSwap(int32 Index, int32 Count, EAllowShrinking AllowShrinking) { (void)AllowShrinking; RemoveAtSwap(Index, Count, true); }
    void RemoveAtSwap(int32 Index, EAllowShrinking AllowShrinking) { (void)AllowShrinking; RemoveAtSwap(Index, 1, true); }
    int32 RemoveSingleSwap(const T& Item, EAllowShrinking AllowShrinking) { (void)AllowShrinking; return RemoveSingleSwap(Item, true); }
    int32 RemoveSwap(const T& Item, EAllowShrinking AllowShrinking) { (void)AllowShrinking; return RemoveSwap(Item, true); }
    template <typename Pred>
    int32 RemoveAllSwap(Pred P, EAllowShrinking AllowShrinking) { (void)AllowShrinking; return RemoveAllSwap(std::move(P), true); }

    void RemoveAtSwap(int32 Index, int32 Count = 1, bool bAllowShrinking = true) {
        (void)bAllowShrinking;
        if (Index < 0 || Count <= 0 || Index >= Num()) return;
        int32 ActualCount = FMath::Min(Count, Num() - Index);
        for (int32 k = 0; k < ActualCount; ++k) {
            int32 TailIdx = Num() - 1;
            if (Index + k < TailIdx) {
                Data[static_cast<size_t>(Index + k)] = std::move(Data[static_cast<size_t>(TailIdx)]);
            }
            Data.pop_back();
        }
    }
    int32 Remove(const T& Item) {
        int32 Removed = 0;
        for (auto it = Data.begin(); it != Data.end(); ) {
            if (*it == Item) { it = Data.erase(it); ++Removed; }
            else { ++it; }
        }
        return Removed;
    }
    int32 RemoveSingle(const T& Item) {
        for (auto it = Data.begin(); it != Data.end(); ++it) {
            if (*it == Item) { Data.erase(it); return 1; }
        }
        return 0;
    }
    int32 RemoveSingleSwap(const T& Item, bool bAllowShrinking = true) {
        int32 Idx = Find(Item);
        if (Idx != INDEX_NONE) { RemoveAtSwap(Idx, 1, bAllowShrinking); return 1; }
        return 0;
    }
    int32 RemoveSwap(const T& Item, bool bAllowShrinking = true) {
        int32 Removed = 0;
        for (int32 i = Num() - 1; i >= 0; --i) {
            if (Data[static_cast<size_t>(i)] == Item) { RemoveAtSwap(i, 1, bAllowShrinking); ++Removed; }
        }
        return Removed;
    }
    template <typename Pred>
    int32 RemoveAll(Pred P) {
        int32 Removed = 0;
        for (auto it = Data.begin(); it != Data.end(); ) {
            if (P(*it)) { it = Data.erase(it); ++Removed; }
            else { ++it; }
        }
        return Removed;
    }
    template <typename Pred>
    int32 RemoveAllSwap(Pred P, bool bAllowShrinking = true) {
        int32 Removed = 0;
        for (int32 i = Num() - 1; i >= 0; --i) {
            if (P(Data[static_cast<size_t>(i)])) { RemoveAtSwap(i, 1, bAllowShrinking); ++Removed; }
        }
        return Removed;
    }
    void Swap(int32 FirstIndex, int32 SecondIndex) {
        if (IsValidIndex(FirstIndex) && IsValidIndex(SecondIndex)) {
            std::swap(Data[static_cast<size_t>(FirstIndex)], Data[static_cast<size_t>(SecondIndex)]);
        }
    }
    T Pop() { T V = std::move(Data.back()); Data.pop_back(); return V; }

    T& Last(int32 IndexFromEnd = 0) { return Data[Data.size() - 1 - static_cast<size_t>(IndexFromEnd)]; }
    const T& Last(int32 IndexFromEnd = 0) const { return Data[Data.size() - 1 - static_cast<size_t>(IndexFromEnd)]; }

    T* GetData() { return Data.data(); }
    const T* GetData() const { return Data.data(); }
    size_t GetAllocatedSize() const { return Data.capacity() * sizeof(T); }

    T& operator[](int32 Idx) { return Data[static_cast<size_t>(Idx)]; }
    const T& operator[](int32 Idx) const { return Data[static_cast<size_t>(Idx)]; }
    bool operator==(const TArray<T>& Other) const { return Data == Other.Data; }
    bool operator!=(const TArray<T>& Other) const { return Data != Other.Data; }

    template <typename Pred>
    int32 IndexOfByPredicate(Pred P) const {
        for (int32 i = 0; i < Num(); ++i) {
            if (P(Data[static_cast<size_t>(i)])) return i;
        }
        return INDEX_NONE;
    }

    template <typename Pred>
    bool ContainsByPredicate(Pred P) const {
        return IndexOfByPredicate(P) != INDEX_NONE;
    }

    template <typename Pred>
    T* FindByPredicate(Pred P) {
        for (int32 i = 0; i < Num(); ++i) {
            if (P(Data[static_cast<size_t>(i)])) return &Data[static_cast<size_t>(i)];
        }
        return nullptr;
    }

    template <typename Pred>
    const T* FindByPredicate(Pred P) const {
        int32 idx = IndexOfByPredicate(P);
        return idx != INDEX_NONE ? &Data[static_cast<size_t>(idx)] : nullptr;
    }

    int32 Find(const T& Item) const {
        for (int32 i = 0; i < Num(); ++i) if (Data[static_cast<size_t>(i)] == Item) return i;
        return INDEX_NONE;
    }
    int32 FindLast(const T& Item) const {
        for (int32 i = Num() - 1; i >= 0; --i) if (Data[static_cast<size_t>(i)] == Item) return i;
        return INDEX_NONE;
    }
    template <typename KeyType>
    int32 IndexOfByKey(const KeyType& Key) const {
        for (int32 i = 0; i < Num(); ++i) if (Data[static_cast<size_t>(i)] == Key) return i;
        return INDEX_NONE;
    }
    template <typename KeyType>
    T* FindByKey(const KeyType& Key) {
        int32 idx = IndexOfByKey(Key);
        return idx != INDEX_NONE ? &Data[static_cast<size_t>(idx)] : nullptr;
    }
    template <typename KeyType>
    const T* FindByKey(const KeyType& Key) const {
        int32 idx = IndexOfByKey(Key);
        return idx != INDEX_NONE ? &Data[static_cast<size_t>(idx)] : nullptr;
    }
    template <typename Pred>
    TArray<T> FilterByPredicate(Pred P) const {
        TArray<T> Out;
        for (const T& Elem : Data) if (P(Elem)) Out.Add(Elem);
        return Out;
    }
    bool Contains(const T& Item) const { return Find(Item) != INDEX_NONE; }

    void Sort() { std::sort(Data.begin(), Data.end()); }
    template <typename Comp>
    void Sort(Comp C) { std::sort(Data.begin(), Data.end(), C); }
    void StableSort() { std::stable_sort(Data.begin(), Data.end()); }
    template <typename Comp>
    void StableSort(Comp C) { std::stable_sort(Data.begin(), Data.end(), C); }

    auto begin() { return Data.begin(); }
    auto end() { return Data.end(); }
    auto begin() const { return Data.begin(); }
    auto end() const { return Data.end(); }

private:
    std::vector<T> Data;
};

struct FBox {
    FVector Min = FVector::ZeroVector;
    FVector Max = FVector::ZeroVector;
    uint8 IsValid = 0;

    FBox() = default;
    FBox(const FVector& InMin, const FVector& InMax) : Min(InMin), Max(InMax), IsValid(1) {}
    explicit FBox(const TArray<FVector>& Points) {
        for (const FVector& P : Points) *this += P;
    }

    FBox& operator+=(const FVector& P) {
        if (!IsValid) {
            Min = Max = P;
            IsValid = 1;
        } else {
            Min.X = FMath::Min(Min.X, P.X); Min.Y = FMath::Min(Min.Y, P.Y); Min.Z = FMath::Min(Min.Z, P.Z);
            Max.X = FMath::Max(Max.X, P.X); Max.Y = FMath::Max(Max.Y, P.Y); Max.Z = FMath::Max(Max.Z, P.Z);
        }
        return *this;
    }
    FBox& operator+=(const FBox& B) {
        if (B.IsValid) { *this += B.Min; *this += B.Max; }
        return *this;
    }

    FVector GetCenter() const { return (Min + Max) * 0.5; }
    FVector GetExtent() const { return (Max - Min) * 0.5; }
    FVector GetSize() const { return Max - Min; }
};

struct FBoxSphereBounds {
    FVector Origin = FVector::ZeroVector;
    FVector BoxExtent = FVector::ZeroVector;
    double SphereRadius = 0.0;

    FBoxSphereBounds() = default;
    FBoxSphereBounds(const FVector& InOrigin, const FVector& InBoxExtent, double InSphereRadius)
        : Origin(InOrigin), BoxExtent(InBoxExtent), SphereRadius(InSphereRadius) {}
    explicit FBoxSphereBounds(const FBox& Box) {
        if (Box.IsValid) {
            Origin = Box.GetCenter();
            BoxExtent = Box.GetExtent();
            SphereRadius = BoxExtent.Size();
        }
    }
    FBox GetBox() const { return FBox(Origin - BoxExtent, Origin + BoxExtent); }
};

// TArrayView / TConstArrayView
template <typename ElementType>
class TArrayView {
public:
    TArrayView() = default;
    TArrayView(ElementType* InData, int32 InCount) : DataPtr(InData), ArrayNum(InCount) {}

    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, ElementType*>>>
    TArrayView(TArray<U>& Arr) : DataPtr(Arr.GetData()), ArrayNum(Arr.Num()) {}

    template <typename U, typename = std::enable_if_t<std::is_convertible_v<const U*, ElementType*>>>
    TArrayView(const TArray<U>& Arr) : DataPtr(Arr.GetData()), ArrayNum(Arr.Num()) {}

    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, ElementType*>>>
    TArrayView(const TArrayView<U>& Other) : DataPtr(Other.GetData()), ArrayNum(Other.Num()) {}

    template <size_t N>
    TArrayView(ElementType (&Arr)[N]) : DataPtr(Arr), ArrayNum(static_cast<int32>(N)) {}

    ElementType* GetData() const { return DataPtr; }
    int32 Num() const { return ArrayNum; }
    bool IsEmpty() const { return ArrayNum == 0; }
    bool IsValidIndex(int32 Index) const { return Index >= 0 && Index < ArrayNum; }

    ElementType& operator[](int32 Index) const { return DataPtr[Index]; }
    ElementType* begin() const { return DataPtr; }
    ElementType* end() const { return DataPtr ? (DataPtr + ArrayNum) : nullptr; }

private:
    ElementType* DataPtr = nullptr;
    int32 ArrayNum = 0;
};

template <typename ElementType>
using TConstArrayView = TArrayView<const ElementType>;

template <typename ElementType>
TArrayView<ElementType> MakeArrayView(ElementType* Ptr, int32 Num) {
    return TArrayView<ElementType>(Ptr, Num);
}
template <typename ElementType>
TArrayView<ElementType> MakeArrayView(TArray<ElementType>& Arr) {
    return TArrayView<ElementType>(Arr);
}
template <typename ElementType>
TConstArrayView<ElementType> MakeArrayView(const TArray<ElementType>& Arr) {
    return TConstArrayView<ElementType>(Arr);
}

// TFunction / TFunctionRef / TOptional
template <typename Signature>
class TFunction;

template <typename RetType, typename... Args>
class TFunction<RetType(Args...)> {
public:
    TFunction() = default;
    TFunction(std::nullptr_t) : Fn(nullptr) {}
    TFunction(const TFunction&) = default;
    TFunction(TFunction&&) noexcept = default;
    TFunction& operator=(const TFunction&) = default;
    TFunction& operator=(TFunction&&) noexcept = default;
    TFunction& operator=(std::nullptr_t) { Fn = nullptr; return *this; }

    template <typename Functor,
              typename = std::enable_if_t<!std::is_same_v<std::decay_t<Functor>, TFunction> &&
                                          std::is_invocable_r_v<RetType, Functor&, Args...>>>
    TFunction(Functor&& InFunc) : Fn(std::forward<Functor>(InFunc)) {}

    bool IsSet() const { return static_cast<bool>(Fn); }
    explicit operator bool() const { return static_cast<bool>(Fn); }
    void Reset() { Fn = nullptr; }

    RetType operator()(Args... args) const {
        return Fn(std::forward<Args>(args)...);
    }

private:
    std::function<RetType(Args...)> Fn;
};

template <typename Signature>
using TFunctionRef = TFunction<Signature>;

template <typename T>
class TOptional {
public:
    TOptional() = default;
    TOptional(const T& Val) : Opt(Val) {}
    TOptional(T&& Val) : Opt(std::move(Val)) {}

    bool IsSet() const { return Opt.has_value(); }
    explicit operator bool() const { return Opt.has_value(); }
    void Reset() { Opt.reset(); }
    template <typename... Args>
    T& Emplace(Args&&... args) { return Opt.emplace(std::forward<Args>(args)...); }
    T& GetValue() { return *Opt; }
    const T& GetValue() const { return *Opt; }
    const T& Get(const T& DefaultValue) const { return Opt.has_value() ? *Opt : DefaultValue; }
    T& operator*() { return *Opt; }
    const T& operator*() const { return *Opt; }
    T* operator->() { return &(*Opt); }
    const T* operator->() const { return &(*Opt); }

private:
    std::optional<T> Opt;
};

// TPair / TMap / TSet
template <typename KeyType, typename ValueType>
struct TPair {
    KeyType Key;
    ValueType Value;
    KeyType& first;
    ValueType& second;

    TPair() : Key(), Value(), first(Key), second(Value) {}
    explicit TPair(const KeyType& InKey) : Key(InKey), Value(), first(Key), second(Value) {}
    TPair(const KeyType& InKey, const ValueType& InValue)
        : Key(InKey), Value(InValue), first(Key), second(Value) {}
    TPair(const KeyType& InKey, ValueType&& InValue)
        : Key(InKey), Value(std::move(InValue)), first(Key), second(Value) {}
    TPair(const TPair& Other)
        : Key(Other.Key), Value(Other.Value), first(Key), second(Value) {}
    TPair(TPair&& Other) noexcept(std::is_nothrow_move_constructible_v<KeyType> &&
                                  std::is_nothrow_move_constructible_v<ValueType>)
        : Key(std::move(Other.Key)), Value(std::move(Other.Value)), first(Key), second(Value) {}
    TPair& operator=(const TPair& Other) {
        if (this != &Other) { Key = Other.Key; Value = Other.Value; }
        return *this;
    }
    TPair& operator=(TPair&& Other) noexcept(std::is_nothrow_move_assignable_v<KeyType> &&
                                             std::is_nothrow_move_assignable_v<ValueType>) {
        if (this != &Other) { Key = std::move(Other.Key); Value = std::move(Other.Value); }
        return *this;
    }

    template <size_t I>
    auto& get() & {
        if constexpr (I == 0) return Key;
        else return Value;
    }
    template <size_t I>
    const auto& get() const& {
        if constexpr (I == 0) return Key;
        else return Value;
    }
    template <size_t I>
    auto&& get() && {
        if constexpr (I == 0) return std::move(Key);
        else return std::move(Value);
    }
};

namespace std {
template <typename K, typename V>
struct tuple_size<TPair<K, V>> : integral_constant<size_t, 2> {};
template <typename K, typename V>
struct tuple_element<0, TPair<K, V>> { using type = K; };
template <typename K, typename V>
struct tuple_element<1, TPair<K, V>> { using type = V; };
} // namespace std

template <typename K, typename V>
class TMap {
public:
    using PairType = TPair<K, V>;
    using MapType = std::unordered_map<K, PairType, ooo_detail::TMapKeyHasher<K>>;

    struct iterator {
        typename MapType::iterator It;
        PairType& operator*() const { return It->second; }
        PairType* operator->() const { return &It->second; }
        iterator& operator++() { ++It; return *this; }
        bool operator==(const iterator& O) const { return It == O.It; }
        bool operator!=(const iterator& O) const { return It != O.It; }
    };

    struct const_iterator {
        typename MapType::const_iterator It;
        const PairType& operator*() const { return It->second; }
        const PairType* operator->() const { return &It->second; }
        const_iterator& operator++() { ++It; return *this; }
        bool operator==(const const_iterator& O) const { return It == O.It; }
        bool operator!=(const const_iterator& O) const { return It != O.It; }
    };

    class TIterator {
    public:
        TIterator(TMap* InOwner, typename MapType::iterator InCur)
            : Owner(InOwner), Cur(InCur), bRemovedCurrent(false) {}

        explicit operator bool() const { return Owner && Cur != Owner->Data.end(); }
        TIterator& operator++() {
            if (bRemovedCurrent) {
                bRemovedCurrent = false;
            } else if (Owner && Cur != Owner->Data.end()) {
                ++Cur;
            }
            return *this;
        }
        const K& Key() const { return Cur->second.Key; }
        V& Value() const { return Cur->second.Value; }
        PairType& operator*() const { return Cur->second; }
        PairType* operator->() const { return &Cur->second; }
        void RemoveCurrent() {
            if (Owner && Cur != Owner->Data.end()) {
                Cur = Owner->Data.erase(Cur);
                bRemovedCurrent = true;
            }
        }

    private:
        TMap* Owner = nullptr;
        typename MapType::iterator Cur;
        bool bRemovedCurrent = false;
    };

    class TConstIterator {
    public:
        TConstIterator(const TMap* InOwner, typename MapType::const_iterator InCur)
            : Owner(InOwner), Cur(InCur) {}

        explicit operator bool() const { return Owner && Cur != Owner->Data.end(); }
        TConstIterator& operator++() {
            if (Owner && Cur != Owner->Data.end()) ++Cur;
            return *this;
        }
        const K& Key() const { return Cur->second.Key; }
        const V& Value() const { return Cur->second.Value; }
        const PairType& operator*() const { return Cur->second; }
        const PairType* operator->() const { return &Cur->second; }

    private:
        const TMap* Owner = nullptr;
        typename MapType::const_iterator Cur;
    };

    V& Add(const K& Key, const V& Val) {
        auto it = Data.find(Key);
        if (it != Data.end()) {
            it->second.Value = Val;
            return it->second.Value;
        }
        return Data.emplace(std::piecewise_construct,
                            std::forward_as_tuple(Key),
                            std::forward_as_tuple(Key, Val)).first->second.Value;
    }
    V& Add(const K& Key, V&& Val) {
        auto it = Data.find(Key);
        if (it != Data.end()) {
            it->second.Value = std::move(Val);
            return it->second.Value;
        }
        return Data.emplace(std::piecewise_construct,
                            std::forward_as_tuple(Key),
                            std::forward_as_tuple(Key, std::move(Val))).first->second.Value;
    }
    V& Add(const K& Key) { return FindOrAdd(Key); }
    template <typename... Args>
    V& Emplace(const K& Key, Args&&... args) {
        return Add(Key, V(std::forward<Args>(args)...));
    }
    V& FindOrAdd(const K& Key) {
        auto it = Data.find(Key);
        if (it != Data.end()) return it->second.Value;
        return Data.emplace(std::piecewise_construct,
                            std::forward_as_tuple(Key),
                            std::forward_as_tuple(Key)).first->second.Value;
    }
    V* Find(const K& Key) {
        auto it = Data.find(Key);
        return it != Data.end() ? &it->second.Value : nullptr;
    }
    const V* Find(const K& Key) const {
        auto it = Data.find(Key);
        return it != Data.end() ? &it->second.Value : nullptr;
    }
    V& FindChecked(const K& Key) {
        auto it = Data.find(Key);
        if (it == Data.end()) { std::fprintf(stderr, "TMap::FindChecked failed\n"); std::abort(); }
        return it->second.Value;
    }
    const V& FindChecked(const K& Key) const {
        auto it = Data.find(Key);
        if (it == Data.end()) { std::fprintf(stderr, "TMap::FindChecked failed\n"); std::abort(); }
        return it->second.Value;
    }
    V FindRef(const K& Key) const {
        auto it = Data.find(Key);
        return it != Data.end() ? it->second.Value : V{};
    }
    bool Contains(const K& Key) const { return Data.find(Key) != Data.end(); }
    const K* FindKey(const V& Value) const {
        for (const auto& kv : Data) {
            if (kv.second.Value == Value) return &kv.second.Key;
        }
        return nullptr;
    }
    int32 Remove(const K& Key) { return static_cast<int32>(Data.erase(Key)); }
    void Reset() { Data.clear(); }
    void Empty(int32 ExpectedNumElements = 0) {
        Data.clear();
        if (ExpectedNumElements > 0) Data.reserve(static_cast<size_t>(ExpectedNumElements));
    }
    void Reserve(int32 Number) { if (Number > 0) Data.reserve(static_cast<size_t>(Number)); }
    int32 Num() const { return static_cast<int32>(Data.size()); }
    bool IsEmpty() const { return Data.empty(); }
    V& operator[](const K& Key) { return FindOrAdd(Key); }

    int32 GetKeys(TArray<K>& OutKeys) const {
        OutKeys.Reset(Num());
        for (const auto& kv : Data) OutKeys.Add(kv.second.Key);
        return OutKeys.Num();
    }
    int32 GenerateKeyArray(TArray<K>& OutKeys) const { return GetKeys(OutKeys); }
    int32 GenerateValueArray(TArray<V>& OutValues) const {
        OutValues.Reset(Num());
        for (const auto& kv : Data) OutValues.Add(kv.second.Value);
        return OutValues.Num();
    }

    TIterator CreateIterator() { return TIterator(this, Data.begin()); }
    TConstIterator CreateConstIterator() const { return TConstIterator(this, Data.begin()); }

    iterator begin() { return iterator{Data.begin()}; }
    iterator end() { return iterator{Data.end()}; }
    const_iterator begin() const { return const_iterator{Data.begin()}; }
    const_iterator end() const { return const_iterator{Data.end()}; }

private:
    MapType Data;
};

template <typename T>
class TSet {
public:
    void Add(const T& V) { Data.insert(V); }
    void Add(T&& V) { Data.insert(std::move(V)); }
    template <typename... Args>
    void Emplace(Args&&... args) { Data.emplace(std::forward<Args>(args)...); }
    bool Contains(const T& V) const { return Data.find(V) != Data.end(); }
    int32 Remove(const T& V) { return static_cast<int32>(Data.erase(V)); }
    void Reset() { Data.clear(); }
    void Empty(int32 ExpectedNumElements = 0) {
        Data.clear();
        if (ExpectedNumElements > 0) Data.reserve(static_cast<size_t>(ExpectedNumElements));
    }
    void Reserve(int32 Number) { if (Number > 0) Data.reserve(static_cast<size_t>(Number)); }
    int32 Num() const { return static_cast<int32>(Data.size()); }
    bool IsEmpty() const { return Data.empty(); }
    TArray<T> Array() const {
        TArray<T> Out;
        Out.Reserve(Num());
        for (const auto& V : Data) Out.Add(V);
        return Out;
    }
    auto begin() { return Data.begin(); }
    auto end() { return Data.end(); }
    auto begin() const { return Data.begin(); }
    auto end() const { return Data.end(); }

private:
    std::unordered_set<T, ooo_detail::TMapKeyHasher<T>> Data;
};

// Smart pointers
template <typename T>
class TUniquePtr {
public:
    TUniquePtr() = default;
    TUniquePtr(std::nullptr_t) : Ptr(nullptr) {}
    explicit TUniquePtr(T* Raw) : Ptr(Raw) {}
    TUniquePtr(std::unique_ptr<T>&& U) : Ptr(std::move(U)) {}
    TUniquePtr(TUniquePtr&&) noexcept = default;
    TUniquePtr& operator=(TUniquePtr&&) noexcept = default;
    TUniquePtr& operator=(std::nullptr_t) { Ptr.reset(); return *this; }

    T* Get() const { return Ptr.get(); }
    T* operator->() const { return Ptr.get(); }
    T& operator*() const { return *Ptr; }
    explicit operator bool() const { return static_cast<bool>(Ptr); }
    bool IsValid() const { return static_cast<bool>(Ptr); }
    void Reset(T* NewPtr = nullptr) { Ptr.reset(NewPtr); }
    T* Release() { return Ptr.release(); }

private:
    std::unique_ptr<T> Ptr;
};

template <typename T, typename... Args>
TUniquePtr<T> MakeUnique(Args&&... args) {
    return TUniquePtr<T>(std::make_unique<T>(std::forward<Args>(args)...));
}

template <typename T>
class TSharedPtr {
public:
    TSharedPtr() = default;
    TSharedPtr(std::nullptr_t) : Ptr(nullptr) {}
    TSharedPtr(std::shared_ptr<T> S) : Ptr(std::move(S)) {}

    T* Get() const { return Ptr.get(); }
    T* operator->() const { return Ptr.get(); }
    T& operator*() const { return *Ptr; }
    explicit operator bool() const { return static_cast<bool>(Ptr); }
    bool IsValid() const { return static_cast<bool>(Ptr); }
    void Reset() { Ptr.reset(); }

    bool operator==(std::nullptr_t) const { return Ptr == nullptr; }
    bool operator!=(std::nullptr_t) const { return Ptr != nullptr; }

private:
    std::shared_ptr<T> Ptr;
};

template <typename T, typename... Args>
TSharedPtr<T> MakeShared(Args&&... args) {
    return TSharedPtr<T>(std::make_shared<T>(std::forward<Args>(args)...));
}

template <typename T>
class TWeakObjectPtr {
public:
    TWeakObjectPtr() = default;
    TWeakObjectPtr(std::nullptr_t) : Ptr(nullptr) {}
    TWeakObjectPtr(T* Raw) : Ptr(Raw) {}
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    TWeakObjectPtr(U* Raw) : Ptr(Raw) {}
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    TWeakObjectPtr(const TWeakObjectPtr<U>& Other) : Ptr(Other.Get()) {}
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    TWeakObjectPtr(const TObjectPtr<U>& Other) : Ptr(Other.Get()) {}

    TWeakObjectPtr& operator=(T* Raw) { Ptr = Raw; return *this; }
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    TWeakObjectPtr& operator=(U* Raw) { Ptr = Raw; return *this; }
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    TWeakObjectPtr& operator=(const TWeakObjectPtr<U>& Other) { Ptr = Other.Get(); return *this; }
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    TWeakObjectPtr& operator=(const TObjectPtr<U>& Other) { Ptr = Other.Get(); return *this; }
    TWeakObjectPtr& operator=(std::nullptr_t) { Ptr = nullptr; return *this; }

    T* Get() const { return Ptr; }
    T* operator->() const { return Ptr; }
    T& operator*() const { return *Ptr; }
    operator T*() const { return Ptr; }
    bool IsValid(bool bEvenIfPendingKill = false) const {
        if (Ptr == nullptr) return false;
        if constexpr (requires(const T* P) { P->IsGarbage(); }) {
            if (!bEvenIfPendingKill && Ptr->IsGarbage()) return false;
        }
        return true;
    }
    bool IsStale() const { return !IsValid(); }
    explicit operator bool() const { return IsValid(); }
    void Reset() { Ptr = nullptr; }

    template <typename U> bool operator==(const TWeakObjectPtr<U>& O) const { return Ptr == O.Get(); }
    bool operator==(std::nullptr_t) const { return Ptr == nullptr; }

private:
    T* Ptr = nullptr;
};

template <typename T>
inline uint32 GetTypeHash(const TWeakObjectPtr<T>& P) { return GetTypeHash(static_cast<const void*>(P.Get())); }

namespace std {
template <typename T>
struct hash<TWeakObjectPtr<T>> {
    size_t operator()(const TWeakObjectPtr<T>& P) const noexcept {
        return std::hash<const void*>{}(P.Get());
    }
};
} // namespace std

template <typename T>
TSharedPtr<T> MakeShareable(T* Raw) {
    return TSharedPtr<T>(std::shared_ptr<T>(Raw));
}

template <typename T>
class TObjectPtr {
public:
    TObjectPtr() = default;
    TObjectPtr(std::nullptr_t) : Ptr(nullptr) {}
    TObjectPtr(T* InPtr) : Ptr(InPtr) {}
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    TObjectPtr(U* InPtr) : Ptr(InPtr) {}
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    TObjectPtr(const TObjectPtr<U>& Other) : Ptr(Other.Get()) {}

    TObjectPtr& operator=(T* InPtr) { Ptr = InPtr; return *this; }
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    TObjectPtr& operator=(U* InPtr) { Ptr = InPtr; return *this; }
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    TObjectPtr& operator=(const TObjectPtr<U>& Other) { Ptr = Other.Get(); return *this; }
    TObjectPtr& operator=(std::nullptr_t) { Ptr = nullptr; return *this; }

    T* Get() const { return Ptr; }
    operator T*() const { return Ptr; }
    template <typename U, typename = std::enable_if_t<!std::is_same_v<U, T> && std::is_convertible_v<T*, U*>>>
    operator U*() const { return Ptr; }
    T* operator->() const { return Ptr; }
    T& operator*() const { return *Ptr; }
    explicit operator bool() const { return Ptr != nullptr; }

    template <typename U> bool operator==(const TObjectPtr<U>& O) const { return Ptr == O.Get(); }
    bool operator==(std::nullptr_t) const { return Ptr == nullptr; }

private:
    T* Ptr = nullptr;
};

template <typename T>
inline uint32 GetTypeHash(const TObjectPtr<T>& P) { return GetTypeHash(static_cast<const void*>(P.Get())); }

namespace std {
template <typename T>
struct hash<TObjectPtr<T>> {
    size_t operator()(const TObjectPtr<T>& P) const noexcept {
        return std::hash<const void*>{}(P.Get());
    }
};
} // namespace std

// FString (modern UTF-8)
class FString {
public:
    FString() = default;
    FString(const TCHAR* S) : Str(S ? S : "") {}
    FString(const std::string& S) : Str(S) {}
    FString(std::string&& S) : Str(std::move(S)) {}
    FString(int32 Count, const TCHAR* S) : Str(S ? S : "", static_cast<size_t>(std::max(0, Count))) {}

    const TCHAR* operator*() const { return Str.c_str(); }
    const std::string& Std() const { return Str; }
    std::string& Std() { return Str; }
    auto begin() { return Str.begin(); }
    auto end() { return Str.end(); }
    auto begin() const { return Str.begin(); }
    auto end() const { return Str.end(); }

    int32 Len() const { return static_cast<int32>(Str.size()); }
    bool IsEmpty() const { return Str.empty(); }
    void Empty(int32 Slack = 0) { Str.clear(); if (Slack > 0) Str.reserve(static_cast<size_t>(Slack)); }
    void Reset(int32 NewReservedSize = 0) { Str.clear(); if (NewReservedSize > 0) Str.reserve(static_cast<size_t>(NewReservedSize)); }
    void Reserve(int32 CharacterCount) { if (CharacterCount > 0) Str.reserve(static_cast<size_t>(CharacterCount)); }

    FString& Append(const FString& Other) { Str += Other.Str; return *this; }
    FString& Append(const TCHAR* S) { if (S) Str += S; return *this; }
    FString& AppendChar(TCHAR C) { Str.push_back(C); return *this; }
    void Appendf(const TCHAR* Fmt, ...) {
        if (!Fmt) return;
        va_list ap;
        va_start(ap, Fmt);
        va_list ap2;
        va_copy(ap2, ap);
        int needed = std::vsnprintf(nullptr, 0, Fmt, ap);
        va_end(ap);
        if (needed > 0) {
            std::string tmp(static_cast<size_t>(needed), '\0');
            std::vsnprintf(tmp.data(), static_cast<size_t>(needed) + 1, Fmt, ap2);
            Str += tmp;
        }
        va_end(ap2);
    }

    bool Split(const FString& InS, FString* LeftS, FString* RightS,
               ESearchCase::Type SearchCase = ESearchCase::IgnoreCase,
               ESearchDir::Type SearchDir = ESearchDir::FromStart) const {
        int32 Idx = Find(InS, SearchCase, SearchDir);
        if (Idx == INDEX_NONE) return false;
        if (LeftS) *LeftS = Left(Idx);
        if (RightS) *RightS = Mid(Idx + InS.Len());
        return true;
    }

    TCHAR& operator[](int32 Idx) { return Str[static_cast<size_t>(Idx)]; }
    TCHAR operator[](int32 Idx) const { return Str[static_cast<size_t>(Idx)]; }

    FString& operator+=(const FString& O) { Str += O.Str; return *this; }
    FString& operator+=(const TCHAR* S) { if (S) Str += S; return *this; }
    FString& operator+=(TCHAR C) { Str.push_back(C); return *this; }

    FString operator+(const FString& O) const { return FString(Str + O.Str); }
    FString operator+(const TCHAR* S) const { return FString(Str + (S ? S : "")); }

    // UE path concatenation operator
    FString operator/(const FString& O) const { return CombinePath(Str, O.Str); }
    FString operator/(const TCHAR* S) const { return CombinePath(Str, S ? std::string(S) : std::string()); }

    bool operator==(const FString& O) const { return Equals(O, ESearchCase::IgnoreCase); }
    bool operator!=(const FString& O) const { return !(*this == O); }
    bool operator==(const TCHAR* S) const { return Equals(FString(S), ESearchCase::IgnoreCase); }
    bool operator!=(const TCHAR* S) const { return !(*this == S); }
    bool operator<(const FString& O) const { return FCString::Stricmp(Str.c_str(), O.Str.c_str()) < 0; }

    bool Equals(const FString& O, ESearchCase::Type Case = ESearchCase::CaseSensitive) const {
        if (Case == ESearchCase::CaseSensitive) return Str == O.Str;
        return FCString::Stricmp(Str.c_str(), O.Str.c_str()) == 0;
    }

    int32 Compare(const FString& O, ESearchCase::Type Case = ESearchCase::CaseSensitive) const {
        if (Case == ESearchCase::CaseSensitive) return Str.compare(O.Str);
        return FCString::Stricmp(Str.c_str(), O.Str.c_str());
    }

    bool StartsWith(const FString& Prefix, ESearchCase::Type Case = ESearchCase::IgnoreCase) const {
        if (Prefix.Str.size() > Str.size()) return false;
        if (Case == ESearchCase::CaseSensitive) return Str.compare(0, Prefix.Str.size(), Prefix.Str) == 0;
        for (size_t i = 0; i < Prefix.Str.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(Str[i])) !=
                std::tolower(static_cast<unsigned char>(Prefix.Str[i]))) return false;
        }
        return true;
    }

    bool EndsWith(const FString& Suffix, ESearchCase::Type Case = ESearchCase::IgnoreCase) const {
        if (Suffix.Str.size() > Str.size()) return false;
        const size_t Off = Str.size() - Suffix.Str.size();
        if (Case == ESearchCase::CaseSensitive) return Str.compare(Off, Suffix.Str.size(), Suffix.Str) == 0;
        for (size_t i = 0; i < Suffix.Str.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(Str[Off + i])) !=
                std::tolower(static_cast<unsigned char>(Suffix.Str[i]))) return false;
        }
        return true;
    }

    int32 Find(const FString& Sub, ESearchCase::Type Case = ESearchCase::IgnoreCase,
               ESearchDir::Type Dir = ESearchDir::FromStart, int32 StartPos = -1) const {
        std::string Hay = (Case == ESearchCase::CaseSensitive) ? Str : ToLower().Str;
        std::string Nee = (Case == ESearchCase::CaseSensitive) ? Sub.Str : Sub.ToLower().Str;
        size_t pos = std::string::npos;
        if (Dir == ESearchDir::FromStart) {
            size_t st = StartPos >= 0 ? static_cast<size_t>(StartPos) : 0;
            pos = Hay.find(Nee, st);
        } else {
            size_t st = StartPos >= 0 ? static_cast<size_t>(StartPos) : std::string::npos;
            pos = Hay.rfind(Nee, st);
        }
        return pos == std::string::npos ? INDEX_NONE : static_cast<int32>(pos);
    }

    bool Contains(const FString& Sub, ESearchCase::Type Case = ESearchCase::IgnoreCase) const {
        return Find(Sub, Case) != INDEX_NONE;
    }

    FString Left(int32 Count) const {
        if (Count <= 0) return {};
        return FString(Str.substr(0, static_cast<size_t>(Count)));
    }
    FString Right(int32 Count) const {
        if (Count <= 0) return {};
        size_t c = static_cast<size_t>(Count);
        if (c >= Str.size()) return *this;
        return FString(Str.substr(Str.size() - c));
    }
    FString Mid(int32 Start, int32 Count = std::numeric_limits<int32>::max()) const {
        if (Start < 0) { Count += Start; Start = 0; }
        if (Count <= 0 || static_cast<size_t>(Start) >= Str.size()) return {};
        return FString(Str.substr(static_cast<size_t>(Start), static_cast<size_t>(Count)));
    }
    FString RightChop(int32 Count) const {
        if (Count <= 0) return *this;
        if (static_cast<size_t>(Count) >= Str.size()) return {};
        return FString(Str.substr(static_cast<size_t>(Count)));
    }
    FString LeftChop(int32 Count) const {
        if (Count <= 0) return *this;
        if (static_cast<size_t>(Count) >= Str.size()) return {};
        return FString(Str.substr(0, Str.size() - static_cast<size_t>(Count)));
    }

    FString ToLower() const {
        std::string R = Str;
        for (char& c : R) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return FString(std::move(R));
    }
    FString ToUpper() const {
        std::string R = Str;
        for (char& c : R) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        return FString(std::move(R));
    }

    FString TrimStartAndEnd() const {
        size_t a = 0, b = Str.size();
        while (a < b && std::isspace(static_cast<unsigned char>(Str[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(Str[b - 1]))) --b;
        return FString(Str.substr(a, b - a));
    }

    FString Replace(const TCHAR* From, const TCHAR* To, ESearchCase::Type Case = ESearchCase::IgnoreCase) const {
        if (!From || !*From) return *this;
        std::string out = Str;
        std::string f = From, t = To ? To : "";
        size_t pos = 0;
        while (true) {
            FString cur(out);
            int32 idx = cur.Find(FString(f), Case, ESearchDir::FromStart, static_cast<int32>(pos));
            if (idx == INDEX_NONE) break;
            out.replace(static_cast<size_t>(idx), f.size(), t);
            pos = static_cast<size_t>(idx) + t.size();
        }
        return FString(std::move(out));
    }

    int32 ReplaceInline(const TCHAR* SearchText, const TCHAR* ReplacementText,
                        ESearchCase::Type SearchCase = ESearchCase::IgnoreCase) {
        if (!SearchText || !*SearchText) return 0;
        std::string f = SearchText, t = ReplacementText ? ReplacementText : "";
        int32 count = 0;
        size_t pos = 0;
        while (true) {
            int32 idx = Find(FString(f), SearchCase, ESearchDir::FromStart, static_cast<int32>(pos));
            if (idx == INDEX_NONE) break;
            Str.replace(static_cast<size_t>(idx), f.size(), t);
            pos = static_cast<size_t>(idx) + t.size();
            ++count;
        }
        return count;
    }

    int32 ParseIntoArray(TArray<FString>& OutArray, const TCHAR* Delim, bool bCullEmpty = true) const {
        OutArray.Empty();
        if (!Delim || !*Delim) return 0;
        std::string d(Delim);
        size_t start = 0;
        while (start <= Str.size()) {
            size_t pos = Str.find(d, start);
            std::string part = (pos == std::string::npos) ? Str.substr(start) : Str.substr(start, pos - start);
            if (!bCullEmpty || !part.empty()) OutArray.Add(FString(std::move(part)));
            if (pos == std::string::npos) break;
            start = pos + d.size();
        }
        return OutArray.Num();
    }

    static FString FromInt(int32 V) { return FString(std::to_string(V)); }
    static FString SanitizeFloat(double V) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.6g", V);
        return FString(buf);
    }

    static FString Printf(const TCHAR* Fmt, ...) {
        if (!Fmt) return {};
        va_list ap;
        va_start(ap, Fmt);
        va_list ap2;
        va_copy(ap2, ap);
        int needed = std::vsnprintf(nullptr, 0, Fmt, ap);
        va_end(ap);
        if (needed <= 0) { va_end(ap2); return {}; }
        std::string out(static_cast<size_t>(needed), '\0');
        std::vsnprintf(out.data(), static_cast<size_t>(needed) + 1, Fmt, ap2);
        va_end(ap2);
        return FString(std::move(out));
    }

private:
    static FString CombinePath(const std::string& A, const std::string& B) {
        if (A.empty()) return FString(B);
        if (B.empty()) return FString(A);
        bool aSlash = (A.back() == '/' || A.back() == '\\');
        bool bSlash = (B.front() == '/' || B.front() == '\\');
        if (aSlash && bSlash) return FString(A + B.substr(1));
        if (!aSlash && !bSlash) return FString(A + "/" + B);
        return FString(A + B);
    }

    std::string Str;
};

inline FString operator+(const TCHAR* A, const FString& B) { return FString(A) + B; }

inline FString FVector::ToString() const {
    return FString::Printf(TEXT("X=%.3f Y=%.3f Z=%.3f"), X, Y, Z);
}

inline FString BytesToHex(const uint8* In, int32 Count) {
    static const char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(static_cast<size_t>(std::max(0, Count)) * 2);
    for (int32 i = 0; i < Count; ++i) {
        out.push_back(kHex[(In[i] >> 4) & 0xF]);
        out.push_back(kHex[In[i] & 0xF]);
    }
    return FString(std::move(out));
}

namespace std {
template <>
struct hash<FString> {
    size_t operator()(const FString& S) const noexcept {
        return std::hash<std::string>{}(S.ToLower().Std());
    }
};
} // namespace std

inline uint32 GetTypeHash(const FString& S) {
    return static_cast<uint32>(std::hash<FString>{}(S));
}

// FGuid (RFC 9562 UUIDv7-backed)
struct FGuid {
    uint32 A = 0;
    uint32 B = 0;
    uint32 C = 0;
    uint32 D = 0;

    FGuid() = default;
    FGuid(uint32 InA, uint32 InB, uint32 InC, uint32 InD) : A(InA), B(InB), C(InC), D(InD) {}

    bool IsValid() const { return (A | B | C | D) != 0u; }
    void Invalidate() { A = B = C = D = 0u; }

    static FGuid NewGuid() {
        ooo::Uuid7 u = ooo::Uuid7::New();
        const uint8* b = u.raw.bytes;
        auto rd32 = [](const uint8* p) -> uint32 {
            return (static_cast<uint32>(p[0]) << 24) | (static_cast<uint32>(p[1]) << 16) |
                   (static_cast<uint32>(p[2]) << 8) | static_cast<uint32>(p[3]);
        };
        return FGuid(rd32(b), rd32(b + 4), rd32(b + 8), rd32(b + 12));
    }

    FString ToString() const {
        return FString::Printf(TEXT("%08X%08X%08X%08X"), A, B, C, D);
    }

    bool operator==(const FGuid& O) const { return A == O.A && B == O.B && C == O.C && D == O.D; }
    bool operator!=(const FGuid& O) const { return !(*this == O); }
    bool operator<(const FGuid& O) const {
        if (A != O.A) return A < O.A;
        if (B != O.B) return B < O.B;
        if (C != O.C) return C < O.C;
        return D < O.D;
    }
};

inline uint32 GetTypeHash(const FGuid& G) {
    return HashCombine(HashCombine(G.A, G.B), HashCombine(G.C, G.D));
}

namespace std {
template <>
struct hash<FGuid> {
    size_t operator()(const FGuid& G) const noexcept { return static_cast<size_t>(GetTypeHash(G)); }
};
} // namespace std

// FName (case-insensitive interned symbol backed by UUIDv7 in core_runtime.cpp)
enum EName : int32 { NAME_None = 0 };

class FName {
public:
    FName() = default;
    FName(EName) : Index(0) {}
    FName(const TCHAR* Str);
    explicit FName(const FString& Str);

    bool IsNone() const { return Index == 0; }
    bool IsValid() const { return Index != 0; }
    int32 GetComparisonIndex() const { return Index; }
    ooo::Uuid7 GetEntryId() const;
    FString ToString() const;
    FString GetPlainNameString() const { return ToString(); }

    bool operator==(const FName& O) const { return Index == O.Index; }
    bool operator!=(const FName& O) const { return Index != O.Index; }
    bool operator==(EName E) const { return Index == static_cast<int32>(E); }
    bool operator!=(EName E) const { return Index != static_cast<int32>(E); }
    bool operator<(const FName& O) const { return Index < O.Index; }

private:
    int32 Index = 0;
};

inline uint32 GetTypeHash(const FName& N) {
    return static_cast<uint32>(N.GetComparisonIndex());
}

namespace std {
template <>
struct hash<FName> {
    size_t operator()(const FName& N) const noexcept {
        return std::hash<int32>{}(N.GetComparisonIndex());
    }
};
} // namespace std

// FText (UTF-8 localized text wrapper)
class FText {
public:
    FText() = default;
    explicit FText(const FString& InStr) : SourceString(InStr) {}
    explicit FText(FString&& InStr) : SourceString(std::move(InStr)) {}

    static const FText& GetEmpty() {
        static const FText EmptyText;
        return EmptyText;
    }

    static FText FromString(const FString& InString) { return FText(InString); }
    static FText FromString(FString&& InString) { return FText(std::move(InString)); }
    static FText FromStringView(const TCHAR* InStr) { return FText(FString(InStr ? InStr : "")); }
    static FText FromName(const FName& InName) { return FText(InName.ToString()); }

    static FText AsNumber(int32 Val) { return FText(FString::FromInt(Val)); }
    static FText AsNumber(int64 Val) { return FText(FString(std::to_string(Val))); }
    static FText AsNumber(uint32 Val) { return FText(FString(std::to_string(Val))); }
    static FText AsNumber(uint64 Val) { return FText(FString(std::to_string(Val))); }
    static FText AsNumber(float Val) { return FText(FString::SanitizeFloat(static_cast<double>(Val))); }
    static FText AsNumber(double Val) { return FText(FString::SanitizeFloat(Val)); }
    static FText AsPercent(float Val) { return FText(FString::Printf(TEXT("%.0f%%"), Val * 100.f)); }
    static FText AsPercent(double Val) { return FText(FString::Printf(TEXT("%.0f%%"), Val * 100.0)); }

    const FString& ToString() const { return SourceString; }
    bool IsEmpty() const { return SourceString.IsEmpty(); }
    bool IsEmptyOrWhitespace() const { return SourceString.TrimStartAndEnd().IsEmpty(); }
    bool EqualTo(const FText& Other) const { return SourceString.Equals(Other.SourceString, ESearchCase::CaseSensitive); }

    template <typename... Args>
    static FText Format(const FText& Fmt, Args&&... InArgs) {
        TArray<FString> ArgStrings;
        (ArgStrings.Add(FormatArgToString(std::forward<Args>(InArgs))), ...);
        FString Result = Fmt.SourceString;
        for (int32 i = 0; i < ArgStrings.Num(); ++i) {
            FString Token = FString::Printf(TEXT("{%d}"), i);
            Result = Result.Replace(*Token, *ArgStrings[i], ESearchCase::CaseSensitive);
        }
        return FText(std::move(Result));
    }

private:
    static FString FormatArgToString(const FText& V) { return V.ToString(); }
    static FString FormatArgToString(const FString& V) { return V; }
    static FString FormatArgToString(const FName& V) { return V.ToString(); }
    static FString FormatArgToString(const TCHAR* V) { return FString(V ? V : ""); }
    static FString FormatArgToString(bool V) { return V ? FString(TEXT("true")) : FString(TEXT("false")); }
    template <typename T, typename = std::enable_if_t<std::is_integral_v<T>>>
    static FString FormatArgToString(T V) { return FString(std::to_string(V)); }
    template <typename T, typename = std::enable_if_t<std::is_floating_point_v<T>>, typename = void>
    static FString FormatArgToString(T V) { return FString::SanitizeFloat(static_cast<double>(V)); }

    FString SourceString;
};

#ifndef NSLOCTEXT
#define NSLOCTEXT(InNamespace, InKey, InTextLiteral) FText::FromString(TEXT(InTextLiteral))
#endif
#ifndef LOCTEXT
#define LOCTEXT(InKey, InTextLiteral) FText::FromString(TEXT(InTextLiteral))
#endif
#ifndef INVTEXT
#define INVTEXT(InTextLiteral) FText::FromString(TEXT(InTextLiteral))
#endif

// Asset path & PrimaryAssetId types
struct FTopLevelAssetPath {
    FName PackageName;
    FName AssetName;

    FTopLevelAssetPath() = default;
    FTopLevelAssetPath(FName InPackageName, FName InAssetName)
        : PackageName(InPackageName), AssetName(InAssetName) {}
    explicit FTopLevelAssetPath(const FString& PathStr) { SetPath(PathStr); }
    explicit FTopLevelAssetPath(const TCHAR* PathStr) { SetPath(FString(PathStr ? PathStr : "")); }

    void SetPath(const FString& PathStr) {
        FString Left, Right;
        if (PathStr.Split(TEXT("."), &Left, &Right, ESearchCase::CaseSensitive, ESearchDir::FromEnd)) {
            PackageName = FName(Left);
            AssetName = FName(Right);
        } else {
            PackageName = FName(PathStr);
            AssetName = NAME_None;
        }
    }

    bool IsValid() const { return !PackageName.IsNone(); }
    bool IsNull() const { return PackageName.IsNone(); }
    FName GetPackageName() const { return PackageName; }
    FName GetAssetName() const { return AssetName; }
    FString ToString() const {
        if (PackageName.IsNone()) return {};
        if (AssetName.IsNone()) return PackageName.ToString();
        return PackageName.ToString() + TEXT(".") + AssetName.ToString();
    }

    bool operator==(const FTopLevelAssetPath& O) const { return PackageName == O.PackageName && AssetName == O.AssetName; }
    bool operator!=(const FTopLevelAssetPath& O) const { return !(*this == O); }
};

inline uint32 GetTypeHash(const FTopLevelAssetPath& P) {
    return HashCombine(GetTypeHash(P.PackageName), GetTypeHash(P.AssetName));
}

struct FSoftObjectPath {
    FString PathString;

    FSoftObjectPath() = default;
    FSoftObjectPath(const FString& InPath) : PathString(InPath) {}
    FSoftObjectPath(const TCHAR* InPath) : PathString(InPath ? InPath : "") {}
    FSoftObjectPath(const FTopLevelAssetPath& InAssetPath) : PathString(InAssetPath.ToString()) {}

    bool IsValid() const { return !PathString.IsEmpty(); }
    bool IsNull() const { return PathString.IsEmpty(); }
    void Reset() { PathString.Empty(); }
    const FString& ToString() const { return PathString; }
    const FString& GetAssetPathString() const { return PathString; }
    FTopLevelAssetPath GetAssetPath() const { return FTopLevelAssetPath(PathString); }
    FString GetAssetName() const {
        FString Left, Right;
        if (PathString.Split(TEXT("."), &Left, &Right, ESearchCase::CaseSensitive, ESearchDir::FromEnd)) return Right;
        return PathString;
    }
    operator const FString&() const { return PathString; }

    bool operator==(const FSoftObjectPath& O) const { return PathString == O.PathString; }
    bool operator!=(const FSoftObjectPath& O) const { return PathString != O.PathString; }
};

inline uint32 GetTypeHash(const FSoftObjectPath& P) { return GetTypeHash(P.PathString); }

struct FPrimaryAssetType {
    FName Name;

    FPrimaryAssetType() = default;
    FPrimaryAssetType(FName InName) : Name(InName) {}
    FPrimaryAssetType(const TCHAR* InName) : Name(InName) {}
    explicit FPrimaryAssetType(const FString& InName) : Name(InName) {}

    bool IsValid() const { return !Name.IsNone(); }
    FName GetName() const { return Name; }
    FString ToString() const { return Name.ToString(); }
    bool operator==(const FPrimaryAssetType& O) const { return Name == O.Name; }
    bool operator!=(const FPrimaryAssetType& O) const { return Name != O.Name; }
};

inline uint32 GetTypeHash(const FPrimaryAssetType& T) { return GetTypeHash(T.Name); }

struct FPrimaryAssetId {
    FPrimaryAssetType PrimaryAssetType;
    FName PrimaryAssetName;

    FPrimaryAssetId() = default;
    FPrimaryAssetId(FPrimaryAssetType InType, FName InName)
        : PrimaryAssetType(InType), PrimaryAssetName(InName) {}
    explicit FPrimaryAssetId(const FString& TypeAndName) {
        FString Left, Right;
        if (TypeAndName.Split(TEXT(":"), &Left, &Right, ESearchCase::CaseSensitive)) {
            PrimaryAssetType = FPrimaryAssetType(FName(Left));
            PrimaryAssetName = FName(Right);
        }
    }

    bool IsValid() const { return PrimaryAssetType.IsValid() && !PrimaryAssetName.IsNone(); }
    FString ToString() const {
        if (!IsValid()) return {};
        return PrimaryAssetType.ToString() + TEXT(":") + PrimaryAssetName.ToString();
    }
    bool operator==(const FPrimaryAssetId& O) const {
        return PrimaryAssetType == O.PrimaryAssetType && PrimaryAssetName == O.PrimaryAssetName;
    }
    bool operator!=(const FPrimaryAssetId& O) const { return !(*this == O); }
};

inline uint32 GetTypeHash(const FPrimaryAssetId& Id) {
    return HashCombine(GetTypeHash(Id.PrimaryAssetType), GetTypeHash(Id.PrimaryAssetName));
}

// FArchive base
class FArchive {
public:
    bool ArIsSaveGame = false;
    bool ArIsPersistent = false;

    virtual ~FArchive() = default;
    virtual void Serialize(void* V, int64 Length) = 0;
    virtual int64 Tell() { return 0; }
    virtual int64 TotalSize() { return 0; }
    virtual void Seek(int64 InPos) {}
    virtual bool IsLoading() const { return true; }
    virtual bool IsSaving() const { return !IsLoading(); }
    virtual bool IsError() const { return bError; }
    void SetError() { bError = true; }

    template <typename T, typename = std::enable_if_t<std::is_arithmetic_v<T>>>
    FArchive& operator<<(T& Val) {
        Serialize(&Val, static_cast<int64>(sizeof(T)));
        return *this;
    }

    FArchive& operator<<(FString& Val) {
        if (IsLoading()) {
            int32 Len = 0;
            Serialize(&Len, sizeof(Len));
            if (Len > 0 && !IsError()) {
                std::string Tmp(static_cast<size_t>(Len), '\0');
                Serialize(Tmp.data(), Len);
                Val = FString(std::move(Tmp));
            } else {
                Val.Empty();
            }
        } else {
            int32 Len = Val.Len();
            Serialize(&Len, sizeof(Len));
            if (Len > 0) Serialize(const_cast<char*>(Val.Std().data()), Len);
        }
        return *this;
    }

    FArchive& operator<<(FName& Val) {
        FString Str = IsLoading() ? FString() : Val.ToString();
        *this << Str;
        if (IsLoading()) Val = FName(Str);
        return *this;
    }

    FArchive& operator<<(FVector& V) { return *this << V.X << V.Y << V.Z; }
    FArchive& operator<<(FRotator& R) { return *this << R.Pitch << R.Yaw << R.Roll; }
    FArchive& operator<<(FQuat& Q) { return *this << Q.X << Q.Y << Q.Z << Q.W; }
    FArchive& operator<<(FTransform& T) { return *this << T.Rotation << T.Translation << T.Scale3D; }
    FArchive& operator<<(FGuid& G) { return *this << G.A << G.B << G.C << G.D; }

    template <typename T>
    FArchive& operator<<(TArray<T>& Arr) {
        int32 Count = Arr.Num();
        *this << Count;
        if (IsLoading()) {
            Arr.Empty(Count > 0 ? Count : 0);
            for (int32 i = 0; i < Count && !IsError(); ++i) {
                T Elem{};
                *this << Elem;
                Arr.Add(std::move(Elem));
            }
        } else {
            for (int32 i = 0; i < Count; ++i) *this << Arr[i];
        }
        return *this;
    }

protected:
    bool bError = false;
};

// Logging
struct FLogCategoryBase {
    const char* CategoryName;
    explicit constexpr FLogCategoryBase(const char* Name) : CategoryName(Name) {}
};

#define DEFINE_LOG_CATEGORY_STATIC(CategoryName, DefaultVerbosity, CompileTimeVerbosity) \
    static struct FLogCategory##CategoryName : public FLogCategoryBase { \
        constexpr FLogCategory##CategoryName() : FLogCategoryBase(#CategoryName) {} \
    } CategoryName

#define DECLARE_LOG_CATEGORY_EXTERN(CategoryName, DefaultVerbosity, CompileTimeVerbosity) \
    extern struct FLogCategory##CategoryName : public FLogCategoryBase { \
        constexpr FLogCategory##CategoryName() : FLogCategoryBase(#CategoryName) {} \
    } CategoryName

#define DEFINE_LOG_CATEGORY(CategoryName) \
    FLogCategory##CategoryName CategoryName

inline struct FLogCategoryLogTemp : public FLogCategoryBase {
    constexpr FLogCategoryLogTemp() : FLogCategoryBase("LogTemp") {}
} LogTemp;

inline struct FLogCategoryLogNet : public FLogCategoryBase {
    constexpr FLogCategoryLogNet() : FLogCategoryBase("LogNet") {}
} LogNet;

namespace ooo_log {
inline ooo::LogSeverity MapSeverity(const char* v) {
    if (!v) return ooo::LogSeverity::Log;
    if (std::strcmp(v, "Verbose") == 0 || std::strcmp(v, "VeryVerbose") == 0) return ooo::LogSeverity::Verbose;
    if (std::strcmp(v, "Display") == 0) return ooo::LogSeverity::Display;
    if (std::strcmp(v, "Warning") == 0) return ooo::LogSeverity::Warning;
    if (std::strcmp(v, "Error") == 0) return ooo::LogSeverity::Error;
    if (std::strcmp(v, "Fatal") == 0) return ooo::LogSeverity::Fatal;
    return ooo::LogSeverity::Log;
}
inline void Emit(const FLogCategoryBase& Cat, const char* Verbosity, const TCHAR* Fmt, ...) {
    va_list ap;
    va_start(ap, Fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int needed = std::vsnprintf(nullptr, 0, Fmt ? Fmt : "", ap);
    va_end(ap);
    std::string msg;
    if (needed > 0) {
        msg.resize(static_cast<size_t>(needed));
        std::vsnprintf(msg.data(), static_cast<size_t>(needed) + 1, Fmt, ap2);
    }
    va_end(ap2);
    ooo::Telemetry::Get().EmitLog(Cat.CategoryName, MapSeverity(Verbosity), msg);
}
} // namespace ooo_log

#define UE_LOG(CategoryName, Verbosity, Format, ...) \
    { ::ooo_log::Emit(CategoryName, #Verbosity, Format, ##__VA_ARGS__); }

#define UE_CLOG(Conditional, CategoryName, Verbosity, Format, ...) \
    do { if (Conditional) { ::ooo_log::Emit(CategoryName, #Verbosity, Format, ##__VA_ARGS__); } } while (0)

// Platform & App helpers
struct FApp {
    static const TCHAR* GetProjectName() { return TEXT("ooo"); }
    static FString GetName() { return FString(TEXT("ooo")); }
};

inline FString GEditorPerProjectIni = TEXT("EditorPerProjectUserSettings.ini");

// Console variable registration wrappers
template <typename T>
class TAutoConsoleVariable {
public:
    TAutoConsoleVariable(const TCHAR* InName, T InDefaultValue, const TCHAR* InHelp = TEXT(""), uint32 InFlags = 0)
        : Name(InName ? InName : ""), Value(InDefaultValue), Help(InHelp ? InHelp : ""), Flags(InFlags) {}

    T GetValueOnGameThread() const { return Value; }
    T GetValueOnAnyThread() const { return Value; }
    T GetValueOnRenderThread() const { return Value; }
    void Set(T NewValue) { Value = NewValue; }
    const FString& GetName() const { return Name; }
    const FString& GetHelp() const { return Help; }
    uint32 GetFlags() const { return Flags; }

private:
    FString Name;
    T Value;
    FString Help;
    uint32 Flags = 0;
};

class FAutoConsoleVariableRef {
public:
    template <typename T>
    FAutoConsoleVariableRef(const TCHAR* InName, T& InRefValue, const TCHAR* InHelp = TEXT(""), uint32 InFlags = 0)
        : Name(InName ? InName : ""), Help(InHelp ? InHelp : ""), Flags(InFlags) {
        (void)InRefValue;
    }

    const FString& GetName() const { return Name; }
    const FString& GetHelp() const { return Help; }
    uint32 GetFlags() const { return Flags; }

private:
    FString Name;
    FString Help;
    uint32 Flags = 0;
};

// Iris replication forward declarations
namespace UE::Net {
class FFragmentRegistrationContext;
enum class EFragmentRegistrationFlags : uint32;
} // namespace UE::Net

// Common engine forward declarations
class UWorld;
class ULevel;
class UGameInstance;
class UEngine;
class AActor;
class APawn;
class ACharacter;
class AController;
class APlayerController;
class AGameModeBase;
class AGameStateBase;
class APlayerState;
class UActorComponent;
class USceneComponent;
class UPrimitiveComponent;
class UStaticMeshComponent;
class USkeletalMeshComponent;
class UStaticMesh;
class USkeletalMesh;
class UDataAsset;
class UPrimaryDataAsset;
class UCurveFloat;
class UAnimSequence;
class UAnimMontage;
class UAnimInstance;
class UTexture2D;
class UMaterialInterface;
class UMaterialInstanceDynamic;
class USoundBase;
class USoundCue;
class UAudioComponent;
class UInputComponent;
class UUserWidget;
class FLifetimeProperty;
struct FHitResult;
struct FOverlapResult;
struct FAnimNotifyEvent;
struct FAnimNotifyEventReference;
struct FActorTickFunction;
struct FActorComponentTickFunction;

#if defined(_WIN32) && defined(ooo_EXPORTS)
extern __declspec(dllexport) UEngine* GEngine;
#elif defined(_WIN32)
extern __declspec(dllimport) UEngine* GEngine;
#else
extern UEngine* GEngine;
#endif

#ifndef OOO_ECVF_DEFINED
#define OOO_ECVF_DEFINED 1
enum EConsoleVariableFlags : uint32 {
    ECVF_Default              = 0x00000000u,
    ECVF_Cheat                = 0x00000004u,
    ECVF_Scalability          = 0x00000020u,
    ECVF_SetByProjectSetting  = 0x02000000u,
    ECVF_SetByCode            = 0x04000000u
};
#endif

template <typename TEnum>
class TEnumAsByte {
public:
    TEnumAsByte() = default;
    TEnumAsByte(TEnum InValue) : Value(static_cast<uint8>(InValue)) {}
    explicit TEnumAsByte(uint8 InValue) : Value(InValue) {}
    explicit TEnumAsByte(int32 InValue) : Value(static_cast<uint8>(InValue)) {}
    operator TEnum() const { return static_cast<TEnum>(Value); }
    TEnum GetValue() const { return static_cast<TEnum>(Value); }
    uint8 GetIntValue() const { return Value; }
    bool operator==(TEnum O) const { return Value == static_cast<uint8>(O); }
    bool operator!=(TEnum O) const { return Value != static_cast<uint8>(O); }
    bool operator==(const TEnumAsByte& O) const { return Value == O.Value; }
    bool operator!=(const TEnumAsByte& O) const { return Value != O.Value; }
private:
    uint8 Value = 0;
};

template <typename T>
struct TStructOpsTypeTraitsBase2 {
    enum {
        WithZeroConstructor = false,
        WithNoInitConstructor = false,
        WithNoDestructor = false,
        WithCopy = !std::is_abstract_v<T>,
        WithIdenticalViaEquality = false,
        WithIdentical = false,
        WithExportTextItem = false,
        WithImportTextItem = false,
        WithAddStructReferencedObjects = false,
        WithSerializer = false,
        WithStructuredSerializer = false,
        WithPostSerialize = false,
        WithNetSerializer = false,
        WithNetDeltaSerializer = false,
        WithSerializeFromMismatchedTag = false,
        WithStructuredSerializeFromMismatchedTag = false,
        WithPostScriptConstruct = false,
        WithNetSharedSerialization = false,
        WithGetPreloadDependencies = false,
        WithPureVirtual = false,
        WithFindInnerPropertyInstance = false,
        WithCanEditChange = false
    };
};

template <typename T>
struct TStructOpsTypeTraits : public TStructOpsTypeTraitsBase2<T> {};

struct FVector_NetQuantize : public FVector {
    using FVector::FVector;
    FVector_NetQuantize() = default;
    FVector_NetQuantize(const FVector& V) : FVector(V) {}
};
struct FVector_NetQuantize10 : public FVector {
    using FVector::FVector;
    FVector_NetQuantize10() = default;
    FVector_NetQuantize10(const FVector& V) : FVector(V) {}
};
struct FVector_NetQuantize100 : public FVector {
    using FVector::FVector;
    FVector_NetQuantize100() = default;
    FVector_NetQuantize100(const FVector& V) : FVector(V) {}
};
struct FVector_NetQuantizeNormal : public FVector {
    using FVector::FVector;
    FVector_NetQuantizeNormal() = default;
    FVector_NetQuantizeNormal(const FVector& V) : FVector(V) {}
};

struct FPrimitiveInstanceId {
    int32 Id = INDEX_NONE;
    FPrimitiveInstanceId() = default;
    explicit FPrimitiveInstanceId(int32 InId) : Id(InId) {}
    bool IsValid() const { return Id != INDEX_NONE; }
    bool operator==(const FPrimitiveInstanceId& O) const { return Id == O.Id; }
    bool operator!=(const FPrimitiveInstanceId& O) const { return Id != O.Id; }
};
inline uint32 GetTypeHash(const FPrimitiveInstanceId& P) { return static_cast<uint32>(P.Id); }

enum ELevelTick : uint8 {
    LEVELTICK_TimeOnly = 0,
    LEVELTICK_ViewportsOnly = 1,
    LEVELTICK_All = 2,
    LEVELTICK_PauseTick = 3
};

enum class ESpawnActorCollisionHandlingMethod : uint8 {
    Undefined = 0,
    AlwaysSpawn = 1,
    AdjustIfPossibleButAlwaysSpawn = 2,
    AdjustIfPossibleButDontSpawnIfColliding = 3,
    DontSpawnIfColliding = 4
};

struct FActorSpawnParameters {
    FName Name = NAME_None;
    AActor* Template = nullptr;
    AActor* Owner = nullptr;
    APawn* Instigator = nullptr;
    ESpawnActorCollisionHandlingMethod SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::Undefined;
    bool bDeferConstruction = false;
    bool bNoFail = false;
    uint32 ObjectFlags = 0;
};

struct FTraceHandle {
    uint64 _Data = 0;
    FTraceHandle() = default;
    explicit FTraceHandle(uint64 InData) : _Data(InData) {}
    bool IsValid() const { return _Data != 0; }
    bool operator==(const FTraceHandle& O) const { return _Data == O._Data; }
    bool operator!=(const FTraceHandle& O) const { return _Data != O._Data; }
};
inline uint32 GetTypeHash(const FTraceHandle& H) { return static_cast<uint32>(H._Data ^ (H._Data >> 32)); }

namespace ENamedThreads {
enum Type : int32 {
    GameThread = 0,
    AnyThread = 1,
    AnyBackgroundThreadNormalTask = 2,
    AnyHiPriThreadNormalTask = 3,
    AnyNormalThreadNormalTask = 4
};
} // namespace ENamedThreads

struct FGraphEvent {
    bool bComplete = true;
    bool IsComplete() const { return bComplete; }
};
using FGraphEventRef = TSharedPtr<FGraphEvent>;

struct FFunctionGraphTask {
    static FGraphEventRef CreateAndDispatchWhenReady(
        TFunction<void()> InFunction,
        TStatId = TStatId(),
        const FGraphEventRef* = nullptr,
        ENamedThreads::Type = ENamedThreads::GameThread) {
        if (InFunction) InFunction();
        return MakeShared<FGraphEvent>();
    }
};

struct FPlatformMisc {
    static void RequestExit(bool Force);
    static void RequestExitWithStatus(bool Force, uint8 ReturnCode);
    static bool IsExitRequested();
    static int32 GetExitStatus();
    static void ResetExitRequest();
};

struct FPlatformTime {
    static double Seconds();
    static uint64 Cycles64() { return static_cast<uint64>(Seconds() * 1e9); }
    static double ToMilliseconds64(uint64 Cycles) { return static_cast<double>(Cycles) * 1e-6; }
};

inline bool IsInGameThread() { return true; }
inline bool IsRunningCommandlet() { return false; }

template <typename T, uint32 NumInlineElements = 8>
using TInlineComponentArray = TArray<T>;

enum class ETeleportType : uint8 {
    None = 0,
    TeleportPhysics = 1,
    ResetPhysics = 2
};

enum ETickingGroup : uint8 {
    TG_PrePhysics = 0,
    TG_StartPhysics = 1,
    TG_DuringPhysics = 2,
    TG_EndPhysics = 3,
    TG_PostPhysics = 4,
    TG_PostUpdateWork = 5,
    TG_LastDemotable = 6,
    TG_NewlySpawned = 7,
    TG_MAX = 8
};

namespace EWorldType {
enum Type : uint8 {
    None = 0,
    Game = 1,
    Editor = 2,
    PIE = 3,
    EditorPreview = 4,
    GamePreview = 5,
    GameRPC = 6,
    Inactive = 7
};
} // namespace EWorldType

enum EInputEvent : uint8 {
    IE_Pressed = 0,
    IE_Released = 1,
    IE_Repeat = 2,
    IE_DoubleClick = 3,
    IE_Axis = 4,
    IE_MAX = 5
};

namespace EDrawDebugTrace {
enum Type : uint8 {
    None = 0,
    ForOneFrame = 1,
    ForDuration = 2,
    Persistent = 3
};
} // namespace EDrawDebugTrace

enum class EVisibilityBasedAnimTickOption : uint8 {
    AlwaysTickPoseAndRefreshBones = 0,
    AlwaysTickPose = 1,
    OnlyTickMontagesWhenNotRendered = 2,
    OnlyTickPoseWhenRendered = 3
};

namespace EKinematicBonesUpdateToPhysics {
enum Type : uint8 {
    SkipSimulatingBones = 0,
    SkipAllBones = 1
};
} // namespace EKinematicBonesUpdateToPhysics

struct UCollisionProfile {
    static inline FName NoCollision_ProfileName = FName(TEXT("NoCollision"));
    static inline FName BlockAll_ProfileName = FName(TEXT("BlockAll"));
    static inline FName Pawn_ProfileName = FName(TEXT("Pawn"));
    static inline FName PhysicsActor_ProfileName = FName(TEXT("PhysicsActor"));
};

struct FPoseSnapshot {
    TArray<FTransform> LocalTransforms;
    TArray<FName> BoneNames;
    FName SkeletalMeshName = NAME_None;
    FName SnapshotName = NAME_None;
    bool bIsValid = false;
};

// Modern UObject + UClass reflection & GC system (UUIDv7-indexed!)
class UObject;
class UClass;

enum EObjectFlags : uint32 {
    RF_NoFlags            = 0x00000000u,
    RF_Public             = 0x00000001u,
    RF_Transient          = 0x00000008u,
    RF_ClassDefaultObject = 0x00000010u,
    RF_ArchetypeObject    = 0x00000020u,
    RF_RootSet            = 0x00000080u,
    RF_PendingKill        = 0x00000100u,
    RF_Garbage            = 0x00000200u,
    RF_DefaultSubObject   = 0x00040000u
};

enum class EPropertyType : uint8 {
    Unknown = 0,
    Bool, Int32, Int64, Float, Double,
    FString, FName, FVector, FRotator, FQuat, FTransform,
    LinearColor, GameplayTag, GameplayTagContainer,
    ObjectPtr, ClassPtr, Struct, Array, Map
};

namespace ooo {

enum class EReflectedValueKind : uint8 {
    None = 0,
    Bool,
    Int,
    Float,
    Double,
    Name,
    String,
    Vector,
    Rotator,
    Color,
    ObjectPath,
    ClassPath,
    GameplayTag,
    ObjectPtr,
    ClassPtr,
    Array,
    Map
};

struct FReflectedPropValue {
    EReflectedValueKind kind = EReflectedValueKind::None;
    bool bool_val = false;
    int64_t int_val = 0;
    double double_val = 0.0;
    std::string str_val;
    FVector vec_val = FVector::ZeroVector;
    FRotator rot_val = FRotator::ZeroRotator;
    FLinearColor color_val = FLinearColor::White;
    UObject* obj_val = nullptr;
    UClass* class_val = nullptr;
    std::vector<FReflectedPropValue> array_val;
    std::unordered_map<std::string, FReflectedPropValue> map_val;

    static FReflectedPropValue MakeBool(bool v) { FReflectedPropValue r; r.kind = EReflectedValueKind::Bool; r.bool_val = v; r.int_val = v ? 1 : 0; r.double_val = v ? 1.0 : 0.0; return r; }
    static FReflectedPropValue MakeInt(int64_t v) { FReflectedPropValue r; r.kind = EReflectedValueKind::Int; r.int_val = v; r.double_val = static_cast<double>(v); r.bool_val = (v != 0); return r; }
    static FReflectedPropValue MakeFloat(float v) { FReflectedPropValue r; r.kind = EReflectedValueKind::Float; r.double_val = static_cast<double>(v); r.int_val = static_cast<int64_t>(v); return r; }
    static FReflectedPropValue MakeDouble(double v) { FReflectedPropValue r; r.kind = EReflectedValueKind::Double; r.double_val = v; r.int_val = static_cast<int64_t>(v); return r; }
    static FReflectedPropValue MakeName(std::string v) { FReflectedPropValue r; r.kind = EReflectedValueKind::Name; r.str_val = std::move(v); return r; }
    static FReflectedPropValue MakeString(std::string v) { FReflectedPropValue r; r.kind = EReflectedValueKind::String; r.str_val = std::move(v); return r; }
    static FReflectedPropValue MakeVector(const FVector& v) { FReflectedPropValue r; r.kind = EReflectedValueKind::Vector; r.vec_val = v; return r; }
    static FReflectedPropValue MakeRotator(const FRotator& v) { FReflectedPropValue r; r.kind = EReflectedValueKind::Rotator; r.rot_val = v; return r; }
    static FReflectedPropValue MakeColor(const FLinearColor& v) { FReflectedPropValue r; r.kind = EReflectedValueKind::Color; r.color_val = v; return r; }
    static FReflectedPropValue MakeObjectPath(std::string p) { FReflectedPropValue r; r.kind = EReflectedValueKind::ObjectPath; r.str_val = std::move(p); return r; }
    static FReflectedPropValue MakeClassPath(std::string p) { FReflectedPropValue r; r.kind = EReflectedValueKind::ClassPath; r.str_val = std::move(p); return r; }
    static FReflectedPropValue MakeGameplayTag(std::string t) { FReflectedPropValue r; r.kind = EReflectedValueKind::GameplayTag; r.str_val = std::move(t); return r; }
    static FReflectedPropValue MakeObjectPtr(UObject* o) { FReflectedPropValue r; r.kind = EReflectedValueKind::ObjectPtr; r.obj_val = o; return r; }
    static FReflectedPropValue MakeClassPtr(UClass* c) { FReflectedPropValue r; r.kind = EReflectedValueKind::ClassPtr; r.class_val = c; return r; }
};

using UAssetObjectResolverFn = UObject* (*)(UClass* expected_class, const std::string& path);
using UAssetClassResolverFn = UClass* (*)(const std::string& path);

void SetAssetResolvers(UAssetObjectResolverFn obj_fn, UAssetClassResolverFn cls_fn);
UObject* ResolveAssetObject(UClass* expected_class, const std::string& path);
UClass* ResolveAssetClass(const std::string& path);

bool ApplyReflectedProperties(UObject* obj, const std::unordered_map<std::string, FReflectedPropValue>& props);
bool ReadReplicatedProperties(const UObject* obj, std::unordered_map<std::string, FReflectedPropValue>& out_props);

} // namespace ooo

class FReferenceCollector {
public:
    virtual ~FReferenceCollector() = default;
    virtual void AddReferencedObject(UObject* Obj) = 0;
};

struct FProperty {
    ooo::Uuid7 PropertyId;
    FName Name;
    EPropertyType Type = EPropertyType::Unknown;
    size_t Offset = 0;
    size_t ElementSize = 0;
    FString TypeName;
    bool bReplicated = false;
    std::function<bool(UObject*, const ooo::FReflectedPropValue&)> Setter;
    std::function<bool(const UObject*, ooo::FReflectedPropValue&)> Getter;
    std::function<void*(void*)> ValuePtrFn;

    FString GetName() const { return Name.ToString(); }
    FName GetFName() const { return Name; }

    void* ContainerPtrToValuePtr(void* Container) const {
        if (ValuePtrFn) return ValuePtrFn(Container);
        return static_cast<uint8*>(Container) + Offset;
    }
    const void* ContainerPtrToValuePtr(const void* Container) const {
        if (ValuePtrFn) return ValuePtrFn(const_cast<void*>(Container));
        return static_cast<const uint8*>(Container) + Offset;
    }
    template <typename ValueType>
    ValueType* ContainerPtrToValuePtr(void* Container, int32 ArrayIndex = 0) const {
        uint8* Base = ValuePtrFn
            ? static_cast<uint8*>(ValuePtrFn(Container))
            : (static_cast<uint8*>(Container) + Offset);
        return Base ? reinterpret_cast<ValueType*>(Base + static_cast<size_t>(ArrayIndex) * ElementSize) : nullptr;
    }
    template <typename ValueType>
    const ValueType* ContainerPtrToValuePtr(const void* Container, int32 ArrayIndex = 0) const {
        const uint8* Base = ValuePtrFn
            ? static_cast<const uint8*>(ValuePtrFn(const_cast<void*>(Container)))
            : (static_cast<const uint8*>(Container) + Offset);
        return Base ? reinterpret_cast<const ValueType*>(Base + static_cast<size_t>(ArrayIndex) * ElementSize) : nullptr;
    }
};

struct FStructProperty : public FProperty {
    struct UScriptStruct* Struct = nullptr;
};

struct UFunction {
    ooo::Uuid7 FunctionId;
    FName Name;
    uint32 FunctionFlags = 0;
    TArray<uint8> Script; // VioScript bytecode
    std::function<void(UObject*, void*)> NativeFunc;
};

struct UStruct {
    ooo::Uuid7 StructId;
    FString StructName;
    size_t StructSize = 0;
    UStruct* SuperStruct = nullptr;
    TArray<FProperty> Properties;

    virtual ~UStruct() = default;
    FString GetName() const { return StructName; }
    FName GetFName() const { return FName(StructName); }
    bool IsChildOf(const UStruct* SomeBase) const {
        if (!SomeBase) return false;
        for (const UStruct* S = this; S; S = S->SuperStruct) {
            if (S == SomeBase || S->StructId == SomeBase->StructId) return true;
        }
        return false;
    }
    const FProperty* FindPropertyByName(FName PropName) const {
        for (const UStruct* S = this; S; S = S->SuperStruct) {
            for (const auto& p : S->Properties) if (p.Name == PropName) return &p;
        }
        return nullptr;
    }
};

struct UScriptStruct : public UStruct {
};

namespace ooo {
using UObjectFactoryFn = UObject* (*)();

class ClassRegistry {
public:
    static ClassRegistry& Get();
    UClass* RegisterClass(const char* ScriptPath, const char* ClassName, UClass* SuperClass, UObjectFactoryFn Factory);
    UClass* FindClassById(const Uuid7& id) const;
    UClass* FindClassByPath(const std::string& path) const;
    UClass* FindClassByName(const std::string& name) const;
    void GetAllClasses(std::vector<UClass*>& OutClasses) const;
    UScriptStruct* RegisterStruct(const char* StructName, size_t Size);
    UScriptStruct* FindStructByName(const std::string& name) const;
};

class ObjectRegistry {
public:
    static ObjectRegistry& Get();
    Uuid7 RegisterObject(UObject* Obj);
    void UnregisterObject(const Uuid7& id);
    bool RebindObjectId(UObject* Obj, const Uuid7& NewId);
    UObject* FindObjectById(const Uuid7& id) const;
    void GetAllObjects(std::vector<UObject*>& OutObjects) const;
    size_t Count() const;
    void DestroyAll();
};
} // namespace ooo

class UClass {
public:
    ooo::Uuid7 ClassId;
    FString ScriptPath;
    FString ClassName;
    UClass* SuperClass = nullptr;
    ooo::UObjectFactoryFn Factory = nullptr;
    TArray<FProperty> Properties;
    TArray<UFunction> Functions;
    TArray<UClass*> Interfaces;
    mutable UObject* ClassDefaultObject = nullptr;

    FName GetFName() const { return FName(ClassName); }
    FString GetName() const { return ClassName; }

    bool IsChildOf(const UClass* Other) const {
        for (const UClass* C = this; C != nullptr; C = C->SuperClass) {
            if (C == Other) return true;
        }
        return false;
    }

    bool ImplementsInterface(const UClass* SomeInterface) const {
        if (!SomeInterface) return false;
        for (const UClass* C = this; C != nullptr; C = C->SuperClass) {
            for (const UClass* Iface : C->Interfaces) {
                if (Iface && Iface->IsChildOf(SomeInterface)) return true;
            }
        }
        return false;
    }

    FProperty& AddProperty(FName PropName, EPropertyType Type, size_t Offset, size_t ElemSize, const char* TypeStr = "") {
        FProperty p;
        p.PropertyId = ooo::Uuid7::New();
        p.Name = PropName;
        p.Type = Type;
        p.Offset = Offset;
        p.ElementSize = ElemSize;
        p.TypeName = FString(TypeStr);
        int32 idx = Properties.Add(std::move(p));
        return Properties[idx];
    }

    UFunction& AddFunction(FName FuncName, std::function<void(UObject*, void*)> Native = nullptr) {
        UFunction fn;
        fn.FunctionId = ooo::Uuid7::New();
        fn.Name = FuncName;
        fn.NativeFunc = std::move(Native);
        int32 idx = Functions.Add(std::move(fn));
        return Functions[idx];
    }

    const FProperty* FindPropertyByName(FName PropName) const {
        for (const UClass* C = this; C != nullptr; C = C->SuperClass) {
            for (const auto& p : C->Properties) if (p.Name == PropName) return &p;
        }
        return nullptr;
    }

    UFunction* FindFunctionByName(FName FuncName) {
        for (UClass* C = this; C != nullptr; C = C->SuperClass) {
            for (auto& f : C->Functions) if (f.Name == FuncName) return &f;
        }
        return nullptr;
    }

    const UFunction* FindFunctionByName(FName FuncName) const {
        for (const UClass* C = this; C != nullptr; C = C->SuperClass) {
            for (const auto& f : C->Functions) if (f.Name == FuncName) return &f;
        }
        return nullptr;
    }

    UObject* CreateInstance() const {
        return Factory ? Factory() : nullptr;
    }

    inline UObject* GetDefaultObject(bool bCreateIfNeeded = true) const;
    template <typename T>
    T* GetDefaultObject(bool bCreateIfNeeded = true) const;
};

template <typename PropType>
class TFieldIterator {
public:
    explicit TFieldIterator(const UClass* InClass, bool bIncludeSuper = true) {
        for (const UClass* C = InClass; C != nullptr; C = bIncludeSuper ? C->SuperClass : nullptr) {
            for (int32 i = 0; i < C->Properties.Num(); ++i) {
                const FProperty& Prop = C->Properties[i];
                if constexpr (std::is_same_v<PropType, FStructProperty>) {
                    if (Prop.Type != EPropertyType::Struct) continue;
                }
                Matched.Add(&Prop);
            }
        }
    }

    explicit operator bool() const { return CurrentIndex < Matched.Num(); }
    TFieldIterator& operator++() { ++CurrentIndex; return *this; }
    const FProperty* operator*() const { return Matched[CurrentIndex]; }
    const FProperty* operator->() const { return Matched[CurrentIndex]; }

private:
    TArray<const FProperty*> Matched;
    int32 CurrentIndex = 0;
};

template <typename T>
class TSubclassOf {
public:
    TSubclassOf() = default;
    TSubclassOf(std::nullptr_t) : Class(nullptr) {}
    TSubclassOf(UClass* From) : Class(From) {}
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    TSubclassOf(const TSubclassOf<U>& From) : Class(From.Get()) {}

    TSubclassOf& operator=(UClass* From) { Class = From; return *this; }
    TSubclassOf& operator=(std::nullptr_t) { Class = nullptr; return *this; }
    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    TSubclassOf& operator=(const TSubclassOf<U>& From) { Class = From.Get(); return *this; }

    UClass* Get() const { return Class; }
    UClass* operator*() const { return Class; }
    UClass* operator->() const { return Class; }
    operator UClass*() const { return Class; }
    explicit operator bool() const { return Class != nullptr; }

    T* GetDefaultObject() const {
        return Class ? Class->template GetDefaultObject<T>() : nullptr;
    }

    bool operator==(const TSubclassOf& O) const { return Class == O.Class; }
    bool operator!=(const TSubclassOf& O) const { return Class != O.Class; }
    bool operator==(const UClass* O) const { return Class == O; }
    bool operator!=(const UClass* O) const { return Class != O; }
    bool operator==(std::nullptr_t) const { return Class == nullptr; }
    bool operator!=(std::nullptr_t) const { return Class != nullptr; }

private:
    UClass* Class = nullptr;
};

template <typename T>
inline uint32 GetTypeHash(const TSubclassOf<T>& S) { return GetTypeHash(static_cast<const void*>(S.Get())); }

namespace std {
template <typename T>
struct hash<TSubclassOf<T>> {
    size_t operator()(const TSubclassOf<T>& S) const noexcept {
        return std::hash<const void*>{}(S.Get());
    }
};
} // namespace std

struct UEnum {
    template <typename EnumType>
    static FString GetValueAsString(EnumType Value) {
        return FString::FromInt(static_cast<int32>(Value));
    }
    template <typename EnumType>
    static FName GetValueAsName(EnumType Value) {
        return FName(GetValueAsString(Value));
    }
};

class FObjectInitializer {
public:
    std::unordered_map<std::string, UClass*> SubobjectClassOverrides;

    static const FObjectInitializer& Get() {
        static const FObjectInitializer DefaultInstance;
        return DefaultInstance;
    }

    inline UObject* CreateDefaultSubobject(UObject* Outer, FName SubobjectName, UClass* ReturnType,
                                           UClass* ClassToCreateByDefault, bool bIsRequired = true,
                                           bool bIsTransient = false) const;

    template <typename T>
    T* CreateDefaultSubobject(UObject* Outer, FName SubobjectName, bool bTransient = false) const;

    template <typename T>
    FObjectInitializer SetDefaultSubobjectClass(FName SubobjectName) const {
        FObjectInitializer Copy = *this;
        Copy.SubobjectClassOverrides[SubobjectName.ToString().Std()] = T::StaticClass();
        return Copy;
    }

    FObjectInitializer DoNotCreateDefaultSubobject(FName SubobjectName) const {
        (void)SubobjectName;
        return *this;
    }
};

class UObject {
public:
    ooo::Uuid7 ObjectId;
    UClass* ObjectClass = nullptr;
    UObject* OuterPrivate = nullptr;
    FName NamePrivate;
    uint32 ObjectFlags = RF_NoFlags;

    UObject();
    virtual ~UObject();

    static UClass* StaticClass();
    virtual UClass* GetClass() const { return ObjectClass ? ObjectClass : StaticClass(); }
    ooo::Uuid7 GetObjectId() const { return ObjectId; }
    UObject* GetOuter() const { return OuterPrivate; }
    UWorld* GetWorld() const { return GetWorldInternal(); }
    virtual UWorld* GetWorldInternal() const { return OuterPrivate ? OuterPrivate->GetWorldInternal() : nullptr; }
    virtual bool ImplementsGetWorld() const { return false; }
    FName GetFName() const { return NamePrivate; }
    FString GetName() const { return NamePrivate.ToString(); }
    FString GetPathName() const { return GetName(); }
    FString GetFullName() const { return GetClass()->ClassName + TEXT(" ") + GetName(); }

    void SetFlags(uint32 NewFlags) { ObjectFlags |= NewFlags; }
    void ClearFlags(uint32 FlagsToClear) { ObjectFlags &= ~FlagsToClear; }
    bool HasAnyFlags(uint32 FlagsToCheck) const { return (ObjectFlags & FlagsToCheck) != 0; }
    bool HasAllFlags(uint32 FlagsToCheck) const { return (ObjectFlags & FlagsToCheck) == FlagsToCheck; }
    bool IsTemplate(uint32 TemplateTypes = 0) const {
        (void)TemplateTypes;
        return HasAnyFlags(RF_ClassDefaultObject | RF_ArchetypeObject);
    }
    void AddToRoot() { ObjectFlags |= RF_RootSet; }
    void RemoveFromRoot() { ObjectFlags &= ~RF_RootSet; }
    bool IsRooted() const { return (ObjectFlags & RF_RootSet) != 0; }
    void MarkAsGarbage() { ObjectFlags |= (RF_Garbage | RF_PendingKill); }
    bool IsGarbage() const { return (ObjectFlags & (RF_Garbage | RF_PendingKill)) != 0; }

    virtual void PostInitProperties() {}
    virtual void PostLoad() {}
    virtual bool IsSupportedForNetworking() const { return false; }
    virtual void PreDestroyFromReplication() {}
    virtual void GetLifetimeReplicatedProps(TArray<FLifetimeProperty>& OutLifetimeProps) const { (void)OutLifetimeProps; }
    virtual void RegisterReplicationFragments(UE::Net::FFragmentRegistrationContext& Context,
                                              UE::Net::EFragmentRegistrationFlags RegistrationFlags) {
        (void)Context; (void)RegistrationFlags;
    }
    virtual FPrimaryAssetId GetPrimaryAssetId() const { return FPrimaryAssetId(); }

    virtual void Serialize(FArchive& Ar) {
        UClass* Cls = GetClass();
        if (!Cls) return;
        for (const UClass* C = Cls; C != nullptr; C = C->SuperClass) {
            for (int32 i = 0; i < C->Properties.Num(); ++i) {
                const FProperty& Prop = C->Properties[i];
                void* Ptr = Prop.ContainerPtrToValuePtr(this);
                switch (Prop.Type) {
                    case EPropertyType::Bool:       Ar << *static_cast<bool*>(Ptr); break;
                    case EPropertyType::Int32:      Ar << *static_cast<int32*>(Ptr); break;
                    case EPropertyType::Int64:      Ar << *static_cast<int64*>(Ptr); break;
                    case EPropertyType::Float:      Ar << *static_cast<float*>(Ptr); break;
                    case EPropertyType::Double:     Ar << *static_cast<double*>(Ptr); break;
                    case EPropertyType::FString:    Ar << *static_cast<FString*>(Ptr); break;
                    case EPropertyType::FName:      Ar << *static_cast<FName*>(Ptr); break;
                    case EPropertyType::FVector:    Ar << *static_cast<FVector*>(Ptr); break;
                    case EPropertyType::FRotator:   Ar << *static_cast<FRotator*>(Ptr); break;
                    case EPropertyType::FQuat:      Ar << *static_cast<FQuat*>(Ptr); break;
                    case EPropertyType::FTransform: Ar << *static_cast<FTransform*>(Ptr); break;
                    default: break;
                }
            }
        }
    }

    virtual void AddReferencedObjects(FReferenceCollector& Collector) {
        if (OuterPrivate) Collector.AddReferencedObject(OuterPrivate);
    }

    bool IsA(const UClass* SomeBase) const { return GetClass()->IsChildOf(SomeBase); }
    template <typename T> bool IsA() const { return IsA(T::StaticClass()); }
    template <typename TInterface> bool Implements() const {
        return GetClass() && GetClass()->ImplementsInterface(TInterface::StaticClass());
    }
    template <typename T>
    T* GetTypedOuter() const {
        for (UObject* Cur = OuterPrivate; Cur != nullptr; Cur = Cur->OuterPrivate) {
            if (T* Casted = dynamic_cast<T*>(Cur)) return Casted;
        }
        return nullptr;
    }
    template <typename T>
    T* CreateDefaultSubobject(FName SubobjectName, bool bTransient = false);
};

inline bool IsValid(const UObject* Object) {
    return Object != nullptr && !Object->IsGarbage();
}

inline FString GetNameSafe(const UObject* Object) {
    return Object ? Object->GetName() : FString(TEXT("None"));
}

inline FString GetNameSafe(const UClass* Class) {
    return Class ? Class->ClassName : FString(TEXT("None"));
}

#ifndef check
#define check(expr) do { if (!(expr)) { std::fprintf(stderr, "Assertion failed: %s (%s:%d)\n", #expr, __FILE__, __LINE__); std::abort(); } } while (0)
#endif
#ifndef checkf
#define checkf(expr, ...) do { if (!(expr)) { std::fprintf(stderr, "Assertion failed: %s (%s:%d)\n", #expr, __FILE__, __LINE__); std::abort(); } } while (0)
#endif
#ifndef checkSlow
#define checkSlow(expr) ((void)0)
#endif
#ifndef checkNoEntry
#define checkNoEntry() do { std::fprintf(stderr, "checkNoEntry hit (%s:%d)\n", __FILE__, __LINE__); std::abort(); } while (0)
#endif
#ifndef checkNoRecursion
#define checkNoRecursion() ((void)0)
#endif
#ifndef unimplemented
#define unimplemented() do { std::fprintf(stderr, "unimplemented() hit (%s:%d)\n", __FILE__, __LINE__); std::abort(); } while (0)
#endif
#ifndef ensure
#define ensure(expr) (!!(expr))
#endif
#ifndef ensureMsgf
#define ensureMsgf(expr, ...) (!!(expr))
#endif
#ifndef ensureAlways
#define ensureAlways(expr) (!!(expr))
#endif
#ifndef ensureAlwaysMsgf
#define ensureAlwaysMsgf(expr, ...) (!!(expr))
#endif
#ifndef verify
#define verify(expr) check(expr)
#endif
#ifndef verifyf
#define verifyf(expr, ...) checkf(expr, ##__VA_ARGS__)
#endif

template <typename T>
T* Cast(UObject* Src) {
    return dynamic_cast<T*>(Src);
}
template <typename T>
const T* Cast(const UObject* Src) {
    return dynamic_cast<const T*>(Src);
}
template <typename T, typename U>
T* Cast(const TObjectPtr<U>& Src) {
    return dynamic_cast<T*>(Src.Get());
}
template <typename T, typename U>
T* Cast(const TWeakObjectPtr<U>& Src) {
    return dynamic_cast<T*>(Src.Get());
}
template <typename T>
T* CastChecked(UObject* Src) {
    T* Result = dynamic_cast<T*>(Src);
    check(Result != nullptr);
    return Result;
}
template <typename T>
const T* CastChecked(const UObject* Src) {
    const T* Result = dynamic_cast<const T*>(Src);
    check(Result != nullptr);
    return Result;
}
template <typename T, typename U>
T* CastChecked(const TObjectPtr<U>& Src) {
    T* Result = dynamic_cast<T*>(Src.Get());
    check(Result != nullptr);
    return Result;
}
template <typename T, typename U>
T* CastChecked(const TWeakObjectPtr<U>& Src) {
    T* Result = dynamic_cast<T*>(Src.Get());
    check(Result != nullptr);
    return Result;
}

inline uint32 GetTypeHash(const FVector& V) {
    uint32 h1 = static_cast<uint32>(std::hash<double>{}(V.X));
    uint32 h2 = static_cast<uint32>(std::hash<double>{}(V.Y));
    uint32 h3 = static_cast<uint32>(std::hash<double>{}(V.Z));
    return HashCombine(HashCombine(h1, h2), h3);
}

namespace Algo {
template <typename RangeT>
void Sort(RangeT& Range) {
    std::sort(Range.begin(), Range.end());
}
template <typename RangeT, typename PredT>
void Sort(RangeT& Range, PredT Pred) {
    std::sort(Range.begin(), Range.end(), Pred);
}
} // namespace Algo

inline void ParallelFor(int32 Num, TFunctionRef<void(int32)> Body) {
    for (int32 i = 0; i < Num; ++i) Body(i);
}
inline void ParallelFor(const TCHAR* DebugName, int32 Num, int32 MinBatchSize, TFunctionRef<void(int32)> Body) {
    (void)DebugName; (void)MinBatchSize;
    for (int32 i = 0; i < Num; ++i) Body(i);
}
template <typename T>
T* StaticCast(UObject* Src) {
    return static_cast<T*>(Src);
}

namespace ooo {

template <typename T> struct IsTObjectPtrTrait : std::false_type {};
template <typename T> struct IsTObjectPtrTrait<TObjectPtr<T>> : std::true_type { using Elem = T; };

template <typename T> struct IsTSubclassOfTrait : std::false_type {};
template <typename T> struct IsTSubclassOfTrait<TSubclassOf<T>> : std::true_type { using Elem = T; };

template <typename T> struct IsTArrayTrait : std::false_type {};
template <typename T> struct IsTArrayTrait<TArray<T>> : std::true_type { using Elem = T; };

template <typename T> struct IsTMapTrait : std::false_type {};
template <typename K, typename V> struct IsTMapTrait<TMap<K, V>> : std::true_type {
    using Key = K;
    using Val = V;
};

template <typename T>
inline UObject* ResolveObjectFromPropVal(const FReflectedPropValue& v) {
    if (v.kind == EReflectedValueKind::ObjectPtr && v.obj_val) return v.obj_val;
    if ((v.kind == EReflectedValueKind::ObjectPath || v.kind == EReflectedValueKind::String ||
         v.kind == EReflectedValueKind::Name) && !v.str_val.empty()) {
        UClass* expected = nullptr;
        if constexpr (requires { sizeof(T); T::StaticClass(); }) {
            expected = T::StaticClass();
        }
        return ResolveAssetObject(expected, v.str_val);
    }
    return nullptr;
}

inline UClass* ResolveClassFromPropVal(const FReflectedPropValue& v) {
    if (v.kind == EReflectedValueKind::ClassPtr && v.class_val) return v.class_val;
    if ((v.kind == EReflectedValueKind::ClassPath || v.kind == EReflectedValueKind::ObjectPath ||
         v.kind == EReflectedValueKind::String || v.kind == EReflectedValueKind::Name) && !v.str_val.empty()) {
        return ResolveAssetClass(v.str_val);
    }
    return nullptr;
}

template <typename TargetT>
inline TargetT* SafeCastResolvedObject(UObject* obj) {
    if (!obj) return nullptr;
    if constexpr (requires { sizeof(TargetT); }) {
        if constexpr (std::is_base_of_v<UObject, TargetT>) {
            return dynamic_cast<TargetT*>(obj);
        } else {
            return nullptr;
        }
    } else {
        // Forward-declared UObject subclass in .gen.cpp; primary virtual base UObject sits at offset 0.
        return reinterpret_cast<TargetT*>(obj);
    }
}

template <typename MemberT>
inline bool AssignReflectedField(MemberT& Field, const FReflectedPropValue& v) {
    using Decayed = std::remove_cv_t<std::remove_reference_t<MemberT>>;
    if constexpr (std::is_same_v<Decayed, bool>) {
        Field = v.bool_val;
        return true;
    } else if constexpr (std::is_same_v<Decayed, float>) {
        Field = static_cast<float>(v.double_val);
        return true;
    } else if constexpr (std::is_same_v<Decayed, double>) {
        Field = v.double_val;
        return true;
    } else if constexpr (std::is_integral_v<Decayed>) {
        Field = static_cast<Decayed>(v.int_val);
        return true;
    } else if constexpr (std::is_enum_v<Decayed>) {
        Field = static_cast<Decayed>(v.int_val);
        return true;
    } else if constexpr (std::is_same_v<Decayed, FString>) {
        Field = FString(v.str_val.c_str());
        return true;
    } else if constexpr (std::is_same_v<Decayed, FName>) {
        Field = FName(v.str_val.c_str());
        return true;
    } else if constexpr (std::is_same_v<Decayed, FVector>) {
        Field = v.vec_val;
        return true;
    } else if constexpr (std::is_same_v<Decayed, FRotator>) {
        Field = v.rot_val;
        return true;
    } else if constexpr (std::is_same_v<Decayed, FLinearColor>) {
        Field = v.color_val;
        return true;
    } else if constexpr (std::is_same_v<Decayed, FPrimaryAssetId>) {
        if (v.kind == EReflectedValueKind::Map) {
            std::string type_s, name_s;
            if (auto it = v.map_val.find("PrimaryAssetType"); it != v.map_val.end()) {
                if (it->second.kind == EReflectedValueKind::Map) {
                    if (auto nit = it->second.map_val.find("Name"); nit != it->second.map_val.end()) {
                        type_s = nit->second.str_val;
                    }
                } else {
                    type_s = it->second.str_val;
                }
            }
            if (auto it = v.map_val.find("PrimaryAssetName"); it != v.map_val.end()) {
                name_s = it->second.str_val;
            }
            if (!name_s.empty()) {
                Field = FPrimaryAssetId(
                    FPrimaryAssetType(FName(type_s.empty() ? TEXT("Monsters") : type_s.c_str())),
                    FName(name_s.c_str()));
                return true;
            }
            return false;
        }
        const std::string& s = v.str_val;
        if (!s.empty()) {
            const size_t colon = s.find(':');
            if (colon != std::string::npos) {
                Field = FPrimaryAssetId(FPrimaryAssetType(FName(s.substr(0, colon).c_str())),
                                        FName(s.substr(colon + 1).c_str()));
            } else {
                // Extract asset stem from /Game/.../Stem or plain Stem
                size_t sl = s.rfind('/');
                std::string tail = (sl != std::string::npos) ? s.substr(sl + 1) : s;
                size_t dot = tail.find('.');
                if (dot != std::string::npos) tail = tail.substr(0, dot);
                Field = FPrimaryAssetId(FPrimaryAssetType(FName(TEXT("Monsters"))), FName(tail.c_str()));
            }
            return true;
        }
        return false;
    } else if constexpr (requires(const char* s) { Decayed::RequestTag(s); }) {
        if (!v.str_val.empty()) {
            Field = Decayed::RequestTag(v.str_val.c_str());
            return true;
        }
        return false;
    } else if constexpr (IsTSubclassOfTrait<Decayed>::value) {
        UClass* cls = ResolveClassFromPropVal(v);
        if (cls) { Field = cls; return true; }
        return false;
    } else if constexpr (IsTObjectPtrTrait<Decayed>::value) {
        using ElemT = typename IsTObjectPtrTrait<Decayed>::Elem;
        if (UObject* resolved = ResolveObjectFromPropVal<ElemT>(v)) {
            if (ElemT* casted = SafeCastResolvedObject<ElemT>(resolved)) { Field = casted; return true; }
        }
        return false;
    } else if constexpr (std::is_pointer_v<Decayed> && !std::is_same_v<Decayed, const char*> && !std::is_same_v<Decayed, char*>) {
        using PointeeT = std::remove_pointer_t<Decayed>;
        if constexpr (std::is_same_v<PointeeT, UClass>) {
            UClass* cls = ResolveClassFromPropVal(v);
            if (cls) { Field = cls; return true; }
            return false;
        } else {
            if (UObject* resolved = ResolveObjectFromPropVal<PointeeT>(v)) {
                if (PointeeT* casted = SafeCastResolvedObject<PointeeT>(resolved)) { Field = casted; return true; }
            }
            return false;
        }
    } else if constexpr (requires(Decayed& d, const std::unordered_map<std::string, FReflectedPropValue>& m) {
                             Decayed::_ooo_apply_struct_props(d, m);
                         }) {
        if (v.kind == EReflectedValueKind::Map) {
            Decayed::_ooo_apply_struct_props(Field, v.map_val);
            return true;
        }
        return false;
    } else {
        (void)Field;
        (void)v;
        return false;
    }
}

template <typename Cls, typename MemberT>
inline void RegisterReflectedProperty(UClass* C, const char* PropName, MemberT Cls::* MemberPtr, bool bReplicated = false) {
    if (!C || !PropName || !*PropName) return;
    FName fn(PropName);
    FProperty* existing_prop = nullptr;
    for (auto& p : C->Properties) {
        if (p.Name == fn) { existing_prop = &p; break; }
    }

    EPropertyType ptype = EPropertyType::Unknown;
    std::function<bool(UObject*, const FReflectedPropValue&)> setter;
    std::function<bool(const UObject*, FReflectedPropValue&)> getter;

    if constexpr (std::is_same_v<MemberT, bool>) {
        ptype = EPropertyType::Bool;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) { self->*MemberPtr = v.bool_val || (v.int_val != 0); return true; }
            return false;
        };
        getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
            if (auto* self = dynamic_cast<const Cls*>(obj)) { out = FReflectedPropValue::MakeBool(self->*MemberPtr); return true; }
            return false;
        };
    } else if constexpr (std::is_same_v<MemberT, int32> || std::is_same_v<MemberT, uint32> || std::is_same_v<MemberT, uint8>) {
        ptype = EPropertyType::Int32;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) { self->*MemberPtr = static_cast<MemberT>(v.int_val); return true; }
            return false;
        };
        getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
            if (auto* self = dynamic_cast<const Cls*>(obj)) { out = FReflectedPropValue::MakeInt(static_cast<int64_t>(self->*MemberPtr)); return true; }
            return false;
        };
    } else if constexpr (std::is_same_v<MemberT, int64> || std::is_same_v<MemberT, uint64>) {
        ptype = EPropertyType::Int64;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) { self->*MemberPtr = static_cast<MemberT>(v.int_val); return true; }
            return false;
        };
        getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
            if (auto* self = dynamic_cast<const Cls*>(obj)) { out = FReflectedPropValue::MakeInt(static_cast<int64_t>(self->*MemberPtr)); return true; }
            return false;
        };
    } else if constexpr (std::is_same_v<MemberT, float>) {
        ptype = EPropertyType::Float;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) { self->*MemberPtr = static_cast<float>(v.double_val); return true; }
            return false;
        };
        getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
            if (auto* self = dynamic_cast<const Cls*>(obj)) { out = FReflectedPropValue::MakeFloat(self->*MemberPtr); return true; }
            return false;
        };
    } else if constexpr (std::is_same_v<MemberT, double>) {
        ptype = EPropertyType::Double;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) { self->*MemberPtr = v.double_val; return true; }
            return false;
        };
        getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
            if (auto* self = dynamic_cast<const Cls*>(obj)) { out = FReflectedPropValue::MakeDouble(self->*MemberPtr); return true; }
            return false;
        };
    } else if constexpr (std::is_same_v<MemberT, FName>) {
        ptype = EPropertyType::FName;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) { self->*MemberPtr = FName(v.str_val.c_str()); return true; }
            return false;
        };
        getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
            if (auto* self = dynamic_cast<const Cls*>(obj)) { out = FReflectedPropValue::MakeName((self->*MemberPtr).ToString().Std()); return true; }
            return false;
        };
    } else if constexpr (std::is_same_v<MemberT, FString>) {
        ptype = EPropertyType::FString;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) { self->*MemberPtr = FString(v.str_val); return true; }
            return false;
        };
        getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
            if (auto* self = dynamic_cast<const Cls*>(obj)) { out = FReflectedPropValue::MakeString((self->*MemberPtr).Std()); return true; }
            return false;
        };
    } else if constexpr (std::is_same_v<MemberT, FVector>) {
        ptype = EPropertyType::FVector;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) { self->*MemberPtr = v.vec_val; return true; }
            return false;
        };
        getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
            if (auto* self = dynamic_cast<const Cls*>(obj)) { out = FReflectedPropValue::MakeVector(self->*MemberPtr); return true; }
            return false;
        };
    } else if constexpr (std::is_same_v<MemberT, FRotator>) {
        ptype = EPropertyType::FRotator;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) { self->*MemberPtr = v.rot_val; return true; }
            return false;
        };
        getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
            if (auto* self = dynamic_cast<const Cls*>(obj)) { out = FReflectedPropValue::MakeRotator(self->*MemberPtr); return true; }
            return false;
        };
    } else if constexpr (std::is_same_v<MemberT, FLinearColor>) {
        ptype = EPropertyType::LinearColor;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) { self->*MemberPtr = v.color_val; return true; }
            return false;
        };
        getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
            if (auto* self = dynamic_cast<const Cls*>(obj)) { out = FReflectedPropValue::MakeColor(self->*MemberPtr); return true; }
            return false;
        };
    } else if constexpr (requires(const char* s) { MemberT::RequestTag(s); }) {
        ptype = EPropertyType::GameplayTag;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) {
                if (!v.str_val.empty()) {
                    self->*MemberPtr = MemberT::RequestTag(v.str_val.c_str());
                    return true;
                }
            }
            return false;
        };
        getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
            if (auto* self = dynamic_cast<const Cls*>(obj)) {
                out = FReflectedPropValue::MakeGameplayTag((self->*MemberPtr).ToString().Std());
                return true;
            }
            return false;
        };
    } else if constexpr (requires(MemberT& m) { m.Reset(); m.ToStringSimple(); }) {
        ptype = EPropertyType::GameplayTagContainer;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) {
                auto& cont = self->*MemberPtr;
                cont.Reset();
                for (const auto& elem : v.array_val) {
                    if (!elem.str_val.empty()) {
                        cont.AddTag(std::decay_t<decltype(cont.First())>::RequestTag(elem.str_val.c_str()));
                    }
                }
                return true;
            }
            return false;
        };
    } else if constexpr (IsTObjectPtrTrait<MemberT>::value) {
        using Elem = typename IsTObjectPtrTrait<MemberT>::Elem;
        ptype = EPropertyType::ObjectPtr;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) {
                if (UObject* res = ResolveObjectFromPropVal<Elem>(v)) {
                    if (Elem* typed = SafeCastResolvedObject<Elem>(res)) {
                        self->*MemberPtr = typed;
                        return true;
                    }
                }
            }
            return false;
        };
        if constexpr (requires(Elem* p) { static_cast<UObject*>(p); }) {
            getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
                if (auto* self = dynamic_cast<const Cls*>(obj)) {
                    out = FReflectedPropValue::MakeObjectPtr(static_cast<UObject*>((self->*MemberPtr).Get()));
                    return true;
                }
                return false;
            };
        }
    } else if constexpr (IsTSubclassOfTrait<MemberT>::value) {
        ptype = EPropertyType::ClassPtr;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) {
                if (UClass* cls = ResolveClassFromPropVal(v)) {
                    self->*MemberPtr = cls;
                    return true;
                }
            }
            return false;
        };
    } else if constexpr (std::is_pointer_v<MemberT> && !std::is_fundamental_v<std::remove_pointer_t<MemberT>> &&
                         !std::is_void_v<std::remove_pointer_t<MemberT>> && !std::is_const_v<std::remove_pointer_t<MemberT>>) {
        using Elem = std::remove_pointer_t<MemberT>;
        ptype = EPropertyType::ObjectPtr;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (auto* self = dynamic_cast<Cls*>(obj)) {
                if (UObject* res = ResolveObjectFromPropVal<Elem>(v)) {
                    if (Elem* typed = SafeCastResolvedObject<Elem>(res)) {
                        self->*MemberPtr = typed;
                        return true;
                    }
                }
            }
            return false;
        };
        if constexpr (requires(Elem* p) { static_cast<UObject*>(p); }) {
            getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
                if (auto* self = dynamic_cast<const Cls*>(obj)) {
                    out = FReflectedPropValue::MakeObjectPtr(static_cast<UObject*>(self->*MemberPtr));
                    return true;
                }
                return false;
            };
        }
    } else if constexpr (IsTArrayTrait<MemberT>::value) {
        using Elem = typename IsTArrayTrait<MemberT>::Elem;
        ptype = EPropertyType::Array;
        if constexpr (IsTSubclassOfTrait<Elem>::value) {
            setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
                if (auto* self = dynamic_cast<Cls*>(obj)) {
                    auto& arr = self->*MemberPtr;
                    arr.Empty();
                    for (const auto& item : v.array_val) {
                        if (UClass* cls = ResolveClassFromPropVal(item)) {
                            arr.Add(Elem(cls));
                        }
                    }
                    return true;
                }
                return false;
            };
        } else if constexpr (IsTObjectPtrTrait<Elem>::value) {
            using PtrElem = typename IsTObjectPtrTrait<Elem>::Elem;
            setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
                if (auto* self = dynamic_cast<Cls*>(obj)) {
                    auto& arr = self->*MemberPtr;
                    arr.Empty();
                    for (const auto& item : v.array_val) {
                        if (UObject* res = ResolveObjectFromPropVal<PtrElem>(item)) {
                            if (PtrElem* typed = SafeCastResolvedObject<PtrElem>(res)) {
                                arr.Add(Elem(typed));
                            }
                        }
                    }
                    return true;
                }
                return false;
            };
        } else if constexpr (std::is_pointer_v<Elem> && !std::is_fundamental_v<std::remove_pointer_t<Elem>> &&
                             !std::is_void_v<std::remove_pointer_t<Elem>>) {
            using PtrElem = std::remove_pointer_t<Elem>;
            setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
                if (auto* self = dynamic_cast<Cls*>(obj)) {
                    auto& arr = self->*MemberPtr;
                    arr.Empty();
                    for (const auto& item : v.array_val) {
                        if (UObject* res = ResolveObjectFromPropVal<PtrElem>(item)) {
                            if (PtrElem* typed = SafeCastResolvedObject<PtrElem>(res)) {
                                arr.Add(typed);
                            }
                        }
                    }
                    return true;
                }
                return false;
            };
        } else if constexpr (std::is_same_v<Elem, FName>) {
            setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
                if (auto* self = dynamic_cast<Cls*>(obj)) {
                    auto& arr = self->*MemberPtr;
                    arr.Empty();
                    for (const auto& item : v.array_val) arr.Add(FName(item.str_val.c_str()));
                    return true;
                }
                return false;
            };
        } else if constexpr (requires(Elem& d, const std::unordered_map<std::string, FReflectedPropValue>& m) {
                                 Elem::_ooo_apply_struct_props(d, m);
                             }) {
            setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
                if (auto* self = dynamic_cast<Cls*>(obj)) {
                    auto& arr = self->*MemberPtr;
                    arr.Empty();
                    for (const auto& item : v.array_val) {
                        if (item.kind == EReflectedValueKind::Map) {
                            Elem elem{};
                            Elem::_ooo_apply_struct_props(elem, item.map_val);
                            arr.Add(std::move(elem));
                        }
                    }
                    return true;
                }
                return false;
            };
        }
    } else if constexpr (IsTMapTrait<MemberT>::value) {
        using KeyT = typename IsTMapTrait<MemberT>::Key;
        using ValT = typename IsTMapTrait<MemberT>::Val;
        ptype = EPropertyType::Map;
        setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
            if (v.kind != EReflectedValueKind::Map) return false;
            if (auto* self = dynamic_cast<Cls*>(obj)) {
                auto& mp = self->*MemberPtr;
                mp.Empty();
                for (const auto& kv : v.map_val) {
                    KeyT key_obj{};
                    bool key_ok = false;
                    if constexpr (std::is_same_v<KeyT, FName>) {
                        key_obj = FName(kv.first.c_str());
                        key_ok = true;
                    } else if constexpr (std::is_same_v<KeyT, FString>) {
                        key_obj = FString(kv.first.c_str());
                        key_ok = true;
                    } else if constexpr (IsTSubclassOfTrait<KeyT>::value) {
                        if (UClass* cls = ResolveAssetClass(kv.first)) {
                            key_obj = KeyT(cls);
                            key_ok = true;
                        }
                    } else if constexpr (std::is_same_v<KeyT, UClass*>) {
                        if (UClass* cls = ResolveAssetClass(kv.first)) {
                            key_obj = cls;
                            key_ok = true;
                        }
                    } else if constexpr (IsTObjectPtrTrait<KeyT>::value) {
                        using PtrElem = typename IsTObjectPtrTrait<KeyT>::Elem;
                        if (UObject* res = ResolveObjectFromPropVal<PtrElem>(FReflectedPropValue::MakeObjectPath(kv.first))) {
                            if (PtrElem* typed = SafeCastResolvedObject<PtrElem>(res)) {
                                key_obj = KeyT(typed);
                                key_ok = true;
                            }
                        }
                    }
                    if (!key_ok) continue;
                    ValT val_obj{};
                    if (AssignReflectedField(val_obj, kv.second)) {
                        mp.Add(std::move(key_obj), std::move(val_obj));
                    }
                }
                return true;
            }
            return false;
        };
    } else if constexpr (std::is_class_v<MemberT>) {
        ptype = EPropertyType::Struct;
        if constexpr (requires(MemberT& d, const std::unordered_map<std::string, FReflectedPropValue>& m) {
                          MemberT::_ooo_apply_struct_props(d, m);
                      }) {
            setter = [MemberPtr](UObject* obj, const FReflectedPropValue& v) -> bool {
                if (v.kind != EReflectedValueKind::Map) return false;
                if (auto* self = dynamic_cast<Cls*>(obj)) {
                    MemberT::_ooo_apply_struct_props(self->*MemberPtr, v.map_val);
                    return true;
                }
                return false;
            };
        }
        if constexpr (requires(const MemberT& m) { static_cast<double>(m.GetValue()); }) {
            getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
                if (auto* self = dynamic_cast<const Cls*>(obj)) {
                    out = FReflectedPropValue::MakeFloat(static_cast<float>((self->*MemberPtr).GetValue()));
                    return true;
                }
                return false;
            };
        } else if constexpr (requires(const MemberT& m) { m.Base; m.Modifier; }) {
            getter = [MemberPtr](const UObject* obj, FReflectedPropValue& out) -> bool {
                if (auto* self = dynamic_cast<const Cls*>(obj)) {
                    const auto& s = self->*MemberPtr;
                    out = FReflectedPropValue::MakeFloat(static_cast<float>(s.Base) + static_cast<float>(s.Modifier));
                    return true;
                }
                return false;
            };
        }
    }

    FProperty& prop = existing_prop ? *existing_prop : C->AddProperty(fn, ptype, 0u, sizeof(MemberT));
    prop.Type = ptype;
    prop.ElementSize = sizeof(MemberT);
    prop.bReplicated = bReplicated;
    prop.Setter = std::move(setter);
    prop.Getter = std::move(getter);
    prop.ValuePtrFn = [MemberPtr](void* Container) -> void* {
        if (!Container) return nullptr;
        if (auto* self = dynamic_cast<Cls*>(static_cast<UObject*>(Container))) {
            return static_cast<void*>(&(self->*MemberPtr));
        }
        return nullptr;
    };
}

} // namespace ooo

inline UObject* UClass::GetDefaultObject(bool bCreateIfNeeded) const {
    if (!ClassDefaultObject && bCreateIfNeeded) {
        ClassDefaultObject = CreateInstance();
        if (ClassDefaultObject) {
            ClassDefaultObject->ObjectClass = const_cast<UClass*>(this);
            ClassDefaultObject->SetFlags(RF_ClassDefaultObject | RF_RootSet);
            ClassDefaultObject->PostInitProperties();
        }
    }
    return ClassDefaultObject;
}

template <typename T>
T* UClass::GetDefaultObject(bool bCreateIfNeeded) const {
    return Cast<T>(GetDefaultObject(bCreateIfNeeded));
}

template <typename T>
const T* GetDefault() {
    return T::StaticClass()->template GetDefaultObject<T>();
}

template <typename T>
T* GetMutableDefault() {
    return T::StaticClass()->template GetDefaultObject<T>();
}

template <typename T>
T* NewObject(UObject* Outer = nullptr, FName Name = NAME_None, uint32 Flags = RF_NoFlags) {
    T* Obj = new T();
    Obj->ObjectClass = T::StaticClass();
    Obj->OuterPrivate = Outer;
    Obj->ObjectFlags |= Flags;
    Obj->NamePrivate = Name.IsNone()
        ? FName(*FString::Printf(TEXT("%s_%s"), *T::StaticClass()->ClassName, Obj->ObjectId.ToString().substr(0, 8).c_str()))
        : Name;
    Obj->PostInitProperties();
    return Obj;
}

template <typename T>
T* NewObject(UObject* Outer, UClass* Class, FName Name = NAME_None, uint32 Flags = RF_NoFlags) {
    UObject* Raw = Class ? Class->CreateInstance() : new T();
    T* Obj = Cast<T>(Raw);
    if (!Obj) { delete Raw; return nullptr; }
    Obj->ObjectClass = Class ? Class : T::StaticClass();
    Obj->OuterPrivate = Outer;
    Obj->ObjectFlags |= Flags;
    Obj->NamePrivate = Name.IsNone()
        ? FName(*FString::Printf(TEXT("%s_%s"), *Obj->ObjectClass->ClassName, Obj->ObjectId.ToString().substr(0, 8).c_str()))
        : Name;
    Obj->PostInitProperties();
    return Obj;
}

inline UObject* FObjectInitializer::CreateDefaultSubobject(UObject* Outer, FName SubobjectName, UClass* ReturnType,
                                                           UClass* ClassToCreateByDefault, bool bIsRequired,
                                                           bool bIsTransient) const {
    (void)bIsRequired;
    UClass* SpawnClass = ClassToCreateByDefault ? ClassToCreateByDefault : ReturnType;
    UObject* Obj = SpawnClass ? SpawnClass->CreateInstance() : nullptr;
    if (Obj) {
        Obj->ObjectClass = SpawnClass;
        Obj->OuterPrivate = Outer;
        Obj->NamePrivate = SubobjectName;
        Obj->SetFlags(RF_DefaultSubObject | (bIsTransient ? RF_Transient : RF_NoFlags));
        Obj->PostInitProperties();
    }
    return Obj;
}

template <typename T>
T* FObjectInitializer::CreateDefaultSubobject(UObject* Outer, FName SubobjectName, bool bTransient) const {
    auto it = SubobjectClassOverrides.find(SubobjectName.ToString().Std());
    if (it != SubobjectClassOverrides.end() && it->second) {
        UObject* Raw = CreateDefaultSubobject(Outer, SubobjectName, T::StaticClass(), it->second, true, bTransient);
        if (T* Casted = Cast<T>(Raw)) {
            return Casted;
        }
        delete Raw;
    }
    return NewObject<T>(Outer, SubobjectName, RF_DefaultSubObject | (bTransient ? RF_Transient : RF_NoFlags));
}

template <typename T>
T* UObject::CreateDefaultSubobject(FName SubobjectName, bool bTransient) {
    return NewObject<T>(this, SubobjectName, RF_DefaultSubObject | (bTransient ? RF_Transient : RF_NoFlags));
}

// Asset loader hook (implemented in src/assets/asset_registry.cpp)
namespace ooo {
UObject* LoadAssetObject(UClass* ExpectedClass, UObject* Outer, const TCHAR* Name);
} // namespace ooo

template <typename T>
T* LoadObject(UObject* Outer, const TCHAR* Name) {
    UObject* Obj = ooo::LoadAssetObject(T::StaticClass(), Outer, Name);
    return Cast<T>(Obj);
}

#ifndef OOO_TSOFTOBJECTPTR_DEFINED
#define OOO_TSOFTOBJECTPTR_DEFINED 1
template <typename T>
class TSoftObjectPtr {
public:
    TSoftObjectPtr() = default;
    TSoftObjectPtr(std::nullptr_t) {}
    explicit TSoftObjectPtr(const FString& InPath) : ObjectPath(InPath) {}
    explicit TSoftObjectPtr(const TCHAR* InPath) : ObjectPath(InPath ? InPath : "") {}
    explicit TSoftObjectPtr(const FSoftObjectPath& InPath) : ObjectPath(InPath) {}
    TSoftObjectPtr(T* InObject) : Cached(InObject) {
        if (InObject) ObjectPath = FSoftObjectPath(InObject->GetPathName());
    }

    const FSoftObjectPath& ToSoftObjectPath() const { return ObjectPath; }
    FString ToString() const { return ObjectPath.ToString(); }
    bool IsNull() const { return ObjectPath.IsNull() && Cached == nullptr; }
    bool IsValid() const { return Cached != nullptr && ::IsValid(Cached); }
    bool IsPending() const { return !IsNull() && !IsValid(); }

    T* Get() const { return IsValid() ? Cached : nullptr; }
    T* operator->() const { return Get(); }
    T& operator*() const { return *Get(); }

    T* LoadSynchronous() const {
        if (Cached && ::IsValid(Cached)) return Cached;
        if (ObjectPath.IsNull()) return nullptr;
        Cached = LoadObject<T>(nullptr, *ObjectPath.ToString());
        return Cached;
    }

    template <typename DelegateType>
    int32 LoadAsync(DelegateType&& InDelegate) const {
        T* Loaded = LoadSynchronous();
        InDelegate.ExecuteIfBound(ObjectPath, static_cast<UObject*>(Loaded));
        return Loaded ? 1 : 0;
    }

    void Reset() { ObjectPath.Reset(); Cached = nullptr; }

    bool operator==(const TSoftObjectPtr& O) const { return ObjectPath == O.ObjectPath; }
    bool operator!=(const TSoftObjectPtr& O) const { return ObjectPath != O.ObjectPath; }

private:
    FSoftObjectPath ObjectPath;
    mutable T* Cached = nullptr;
};

template <typename T>
inline uint32 GetTypeHash(const TSoftObjectPtr<T>& P) { return GetTypeHash(P.ToSoftObjectPath()); }
#endif

template <typename T>
class TSoftClassPtr {
public:
    TSoftClassPtr() = default;
    TSoftClassPtr(std::nullptr_t) {}
    explicit TSoftClassPtr(const FString& InPath) : ObjectPath(InPath) {}
    explicit TSoftClassPtr(const TCHAR* InPath) : ObjectPath(InPath ? InPath : "") {}
    explicit TSoftClassPtr(const FSoftObjectPath& InPath) : ObjectPath(InPath) {}
    TSoftClassPtr(UClass* InClass) : CachedClass(InClass) {
        if (InClass) ObjectPath = FSoftObjectPath(InClass->ScriptPath);
    }

    const FSoftObjectPath& ToSoftObjectPath() const { return ObjectPath; }
    FString ToString() const { return ObjectPath.ToString(); }
    bool IsNull() const { return ObjectPath.IsNull() && CachedClass == nullptr; }
    bool IsValid() const { return CachedClass != nullptr; }
    bool IsPending() const { return !IsNull() && !IsValid(); }

    UClass* Get() const { return CachedClass; }
    UClass* LoadSynchronous() const {
        if (CachedClass) return CachedClass;
        if (ObjectPath.IsNull()) return nullptr;
        CachedClass = ooo::ClassRegistry::Get().FindClassByPath(ObjectPath.ToString().Std());
        if (!CachedClass) {
            CachedClass = ooo::ClassRegistry::Get().FindClassByName(ObjectPath.GetAssetName().Std());
        }
        return CachedClass;
    }

    template <typename DelegateType>
    int32 LoadAsync(DelegateType&& InDelegate) const {
        UClass* Cls = LoadSynchronous();
        InDelegate.ExecuteIfBound(ObjectPath, static_cast<UObject*>(nullptr));
        return Cls ? 1 : 0;
    }

    void Reset() { ObjectPath.Reset(); CachedClass = nullptr; }

    bool operator==(const TSoftClassPtr& O) const { return ObjectPath == O.ObjectPath; }
    bool operator!=(const TSoftClassPtr& O) const { return ObjectPath != O.ObjectPath; }

private:
    FSoftObjectPath ObjectPath;
    mutable UClass* CachedClass = nullptr;
};

#define OOO_DECLARE_CLASS(ClassName, SuperClassName, ModuleName) \
    public: \
        using Super = SuperClassName; \
        using ThisClass = ClassName; \
        static UClass* StaticClass() { \
            static UClass* Cls = ::ooo::ClassRegistry::Get().RegisterClass( \
                "/Script/" #ModuleName "." #ClassName, #ClassName, SuperClassName::StaticClass(), \
                []() -> UObject* { return new ClassName(); }); \
            return Cls; \
        } \
        virtual UClass* GetClass() const override { return StaticClass(); }

// Transitively expose UE delegates and SPSC queue (standard in CoreMinimal.h in UE5)
#include "Delegates/Delegate.h"
#include "Containers/SpscQueue.h"
