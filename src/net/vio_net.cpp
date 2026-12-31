#include "ooo/vio_net.h"
#include "ooo/vio_net_advanced.h"
#include "../third_party/monocypher/monocypher.h"
#include "Components/StaticMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using vio_socklen_t = int;
using vio_ssize_t = int;
static inline void VioCloseSocket(int fd) { ::closesocket(static_cast<SOCKET>(fd)); }
static inline bool VioSetNonBlocking(int fd) {
    u_long mode = 1;
    return ::ioctlsocket(static_cast<SOCKET>(fd), FIONBIO, &mode) == 0;
}
static inline void VioEnsureSocketsInit() {
    static bool s_inited = []() { WSADATA d{}; return ::WSAStartup(MAKEWORD(2, 2), &d) == 0; }();
    (void)s_inited;
}
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using vio_socklen_t = socklen_t;
using vio_ssize_t = ssize_t;
static inline void VioCloseSocket(int fd) { ::close(fd); }
static inline bool VioSetNonBlocking(int fd) {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    return flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) >= 0;
}
static inline void VioEnsureSocketsInit() {}
#endif

namespace {

constexpr uint16_t kPacketMagic = 0x564Eu;      // 'VN' plaintext wire frame
constexpr uint16_t kEncryptedMagicV3 = 0xEE03u; // v3 authenticated directional wire frame (128-bit salt)
constexpr uint8_t kDriverProtocolVersion = 3u;
constexpr size_t kDriverEncryptedHeaderBytes = 4u + UVioNetDriver::kDriverSaltBytes; // [2B magic][1B ver][1B dir][16B salt]

inline bool IsAllZeroSalt(const std::array<uint8_t, UVioNetDriver::kDriverSaltBytes>& salt) {
    uint8_t acc = 0;
    for (uint8_t b : salt) acc |= b;
    return acc == 0;
}

inline bool GenerateDriverSalt(std::array<uint8_t, UVioNetDriver::kDriverSaltBytes>& out_salt) {
    out_salt.fill(0);
    if (!ooo::FillCryptoRandomBytes(out_salt.data(), out_salt.size())) {
        return false;
    }
    return !IsAllZeroSalt(out_salt);
}

inline bool IsAllZeroKey32(const uint8_t key[32]) {
    uint8_t acc = 0;
    for (size_t i = 0; i < 32u; ++i) acc |= key[i];
    return acc == 0;
}

inline std::string SaltToKey(const std::array<uint8_t, UVioNetDriver::kDriverSaltBytes>& salt) {
    return std::string(reinterpret_cast<const char*>(salt.data()), salt.size());
}

inline bool TryRetireSalt(const std::array<uint8_t, UVioNetDriver::kDriverSaltBytes>& salt,
                          std::unordered_set<std::string>& set_out) {
    const std::string k = SaltToKey(salt);
    if (set_out.find(k) != set_out.end()) {
        return true;
    }
    // Non-evicting hard lifetime cap: never evict a retired salt!
    if (set_out.size() >= UVioNetDriver::kMaxRetiredSalts) {
        return false;
    }
    set_out.insert(k);
    return true;
}

inline EVioNetCryptoDirection EffectiveSendDirForRole(EVioNetDriverRole role, bool is_multi_server) {
    if (is_multi_server || role == EVioNetDriverRole::Responder) {
        return EVioNetCryptoDirection::ServerToClient;
    }
    return EVioNetCryptoDirection::ClientToServer;
}

inline EVioNetCryptoDirection EffectiveRecvDirForRole(EVioNetDriverRole role, bool is_multi_server) {
    return (EffectiveSendDirForRole(role, is_multi_server) == EVioNetCryptoDirection::ClientToServer)
        ? EVioNetCryptoDirection::ServerToClient
        : EVioNetCryptoDirection::ClientToServer;
}

inline std::unique_ptr<VioNetCrypto> CreateDirectionalDriverCrypto(
    const uint8_t master_key[32],
    EVioNetCryptoDirection dir,
    const std::array<uint8_t, UVioNetDriver::kDriverSaltBytes>& salt) {
    const char* domain = (dir == EVioNetCryptoDirection::ClientToServer)
        ? "ooo-drv-c2s-v3"
        : "ooo-drv-s2c-v3";
    uint8_t subkey[VioNetCrypto::kKeyBytes]{};
    (void)VioNetCrypto::DeriveSubkey(master_key, domain, salt.data(), salt.size(), subkey);
    auto ctx = std::make_unique<VioNetCrypto>(subkey, dir, 1u);
    VioNetCrypto::WipeMemory(subkey, sizeof(subkey));
    return ctx;
}
constexpr uint8_t kPacketTypeAckOnly = 0u;
constexpr uint8_t kPacketTypeRpc = 1u;
constexpr uint8_t kPacketTypeActorDelta = 2u;
constexpr uint8_t kPacketTypeActorSpawn = 3u;
constexpr uint8_t kPacketTypeActorDestroy = 4u;
constexpr uint32_t kMaxStringBytes = 16u * 1024u * 1024u;
constexpr uint32_t kMaxPayloadBytes = 16u * 1024u * 1024u;
constexpr double kRetransmitIntervalSeconds = 0.05; // 50 ms reliable retransmit cadence

bool ResolveIpv4Host(const std::string& host, uint32_t& out_ipv4_nbo) {
    if (host.empty()) return false;
    in_addr parsed{};
    if (::inet_pton(AF_INET, host.c_str(), &parsed) == 1) {
        out_ipv4_nbo = parsed.s_addr;
        return true;
    }
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_DGRAM;
    addrinfo* res = nullptr;
    if (::getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) {
        return false;
    }
    const auto* sin = reinterpret_cast<const sockaddr_in*>(res->ai_addr);
    out_ipv4_nbo = sin->sin_addr.s_addr;
    ::freeaddrinfo(res);
    return true;
}

void RecordReceivedSequence(uint32_t seq, uint32_t& remote_ack, uint64_t& remote_ack_bits) {
    if (seq == 0u) return;
    if (seq > remote_ack) {
        const uint32_t shift = seq - remote_ack;
        if (shift >= 64u) {
            remote_ack_bits = 1ULL;
        } else {
            remote_ack_bits = (remote_ack_bits << shift) | 1ULL;
        }
        remote_ack = seq;
    } else {
        const uint32_t diff = remote_ack - seq;
        if (diff < 64u) {
            remote_ack_bits |= (1ULL << diff);
        }
    }
}

bool IsSequenceAcked(uint32_t seq, uint32_t ack, uint64_t ack_bits) {
    if (ack == 0u || seq == 0u || seq > ack) return false;
    if (ack_bits == 0ULL) {
        return true; // Backwards-compatible fallback when ack_bits is unset
    }
    const uint32_t diff = ack - seq;
    if (diff < 64u) {
        return ((ack_bits >> diff) & 1ULL) != 0ULL;
    }
    return false;
}

inline uint64_t ZigZagEncode64(int64_t v) {
    return (static_cast<uint64_t>(v) << 1) ^ static_cast<uint64_t>(v >> 63);
}

inline int64_t ZigZagDecode64(uint64_t u) {
    return static_cast<int64_t>((u >> 1) ^ (~(u & 1ull) + 1ull));
}

inline uint32_t RequiredBits64(uint64_t v) {
    uint32_t bits = 0;
    while (v != 0) {
        v >>= 1;
        ++bits;
    }
    return bits;
}

inline void WriteBits64(FNetBitWriter& w, uint64_t value, uint32_t num_bits) {
    if (num_bits == 0) return;
    if (num_bits <= 32) {
        w.WriteBits(static_cast<uint32_t>(value), num_bits);
    } else {
        w.WriteBits(static_cast<uint32_t>(value & 0xFFFFFFFFull), 32);
        w.WriteBits(static_cast<uint32_t>(value >> 32), num_bits - 32);
    }
}

inline uint64_t ReadBits64(FNetBitReader& r, uint32_t num_bits) {
    if (num_bits == 0) return 0;
    if (num_bits <= 32) {
        return static_cast<uint64_t>(r.ReadBits(num_bits));
    }
    const uint64_t lo = static_cast<uint64_t>(r.ReadBits(32));
    const uint64_t hi = static_cast<uint64_t>(r.ReadBits(num_bits - 32));
    return lo | (hi << 32);
}

// Collect all reflected properties along the UClass hierarchy from base to derived.
std::vector<const FProperty*> CollectReflectedProperties(const UClass* cls) {
    std::vector<const UClass*> chain;
    for (const UClass* c = cls; c != nullptr; c = c->SuperClass) {
        chain.push_back(c);
    }
    std::vector<const FProperty*> out;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        const UClass* c = *it;
        for (int32 i = 0; i < c->Properties.Num(); ++i) {
            out.push_back(&c->Properties[i]);
        }
    }
    return out;
}

bool IsPropertyReplicable(const FProperty& prop) {
    // UHT lambda-reflected properties replicate only when explicitly marked UPROPERTY(Replicated)
    if (prop.Getter && prop.Setter) {
        return prop.bReplicated;
    }
    switch (prop.Type) {
        case EPropertyType::Bool:
        case EPropertyType::Int32:
        case EPropertyType::Int64:
        case EPropertyType::Float:
        case EPropertyType::Double:
        case EPropertyType::FString:
        case EPropertyType::FName:
        case EPropertyType::FVector:
        case EPropertyType::FRotator:
        case EPropertyType::FQuat:
        case EPropertyType::FTransform:
        case EPropertyType::ObjectPtr:
            return true;
        case EPropertyType::Struct:
            return prop.ElementSize > 0;
        case EPropertyType::Unknown:
        case EPropertyType::Array:
        default:
            return false;
    }
}

void WritePropertyValue(const void* container, const FProperty& prop,
                        FNetBitWriter& w, double vector_precision) {
    using ooo::EReflectedValueKind;
    using ooo::FReflectedPropValue;
    if (prop.Getter && prop.Setter) {
        FReflectedPropValue val;
        if (!prop.Getter(static_cast<const UObject*>(container), val)) {
            w.WriteBits(0u, 8);
            return;
        }
        w.WriteBits(static_cast<uint32_t>(val.kind), 8);
        switch (val.kind) {
            case EReflectedValueKind::Bool:
                w.WriteBool(val.bool_val);
                break;
            case EReflectedValueKind::Int:
                w.WriteInt64(val.int_val);
                break;
            case EReflectedValueKind::Float:
                w.WriteFloat(static_cast<float>(val.double_val));
                break;
            case EReflectedValueKind::Double:
                w.WriteDouble(val.double_val);
                break;
            case EReflectedValueKind::Name:
            case EReflectedValueKind::String:
            case EReflectedValueKind::GameplayTag:
            case EReflectedValueKind::ObjectPath:
            case EReflectedValueKind::ClassPath:
                w.WriteString(val.str_val);
                break;
            case EReflectedValueKind::Vector:
                w.WriteVector(val.vec_val, vector_precision);
                break;
            case EReflectedValueKind::Rotator:
                w.WriteRotator(val.rot_val);
                break;
            case EReflectedValueKind::Color:
                w.WriteFloat(val.color_val.R);
                w.WriteFloat(val.color_val.G);
                w.WriteFloat(val.color_val.B);
                w.WriteFloat(val.color_val.A);
                break;
            case EReflectedValueKind::ObjectPtr:
                w.WriteUuid(val.obj_val ? val.obj_val->ObjectId : ooo::Uuid7::Nil());
                break;
            default:
                break;
        }
        return;
    }
    const void* ptr = prop.ContainerPtrToValuePtr(container);
    switch (prop.Type) {
        case EPropertyType::Bool:
            w.WriteBool(*static_cast<const bool*>(ptr));
            break;
        case EPropertyType::Int32:
            w.WriteInt32(*static_cast<const int32*>(ptr));
            break;
        case EPropertyType::Int64:
            w.WriteInt64(*static_cast<const int64*>(ptr));
            break;
        case EPropertyType::Float:
            w.WriteFloat(*static_cast<const float*>(ptr));
            break;
        case EPropertyType::Double:
            w.WriteDouble(*static_cast<const double*>(ptr));
            break;
        case EPropertyType::FString:
            w.WriteString(static_cast<const FString*>(ptr)->Std());
            break;
        case EPropertyType::FName:
            w.WriteString(static_cast<const FName*>(ptr)->ToString().Std());
            break;
        case EPropertyType::FVector:
            w.WriteVector(*static_cast<const FVector*>(ptr), vector_precision);
            break;
        case EPropertyType::FRotator:
            w.WriteRotator(*static_cast<const FRotator*>(ptr));
            break;
        case EPropertyType::FQuat:
            w.WriteQuat(*static_cast<const FQuat*>(ptr));
            break;
        case EPropertyType::FTransform: {
            const auto& xf = *static_cast<const FTransform*>(ptr);
            w.WriteVector(xf.Translation, vector_precision);
            w.WriteQuat(xf.Rotation);
            w.WriteVector(xf.Scale3D, vector_precision);
            break;
        }
        case EPropertyType::ObjectPtr: {
            const UObject* obj = *static_cast<UObject* const*>(ptr);
            w.WriteUuid(obj ? obj->ObjectId : ooo::Uuid7::Nil());
            break;
        }
        case EPropertyType::Struct: {
            w.WriteUInt32(static_cast<uint32_t>(prop.ElementSize));
            if (prop.ElementSize > 0) {
                w.WriteBytes(static_cast<const uint8_t*>(ptr), prop.ElementSize);
            }
            break;
        }
        default:
            break;
    }
}

void ReadPropertyValue(void* container, const FProperty& prop,
                       FNetBitReader& r, double vector_precision,
                       const std::unordered_map<ooo::Uuid7, ooo::Uuid7>* remote_to_local = nullptr) {
    auto resolveObjId = [&](const ooo::Uuid7& id) -> UObject* {
        if (id.IsNil()) return nullptr;
        ooo::Uuid7 lookup = id;
        if (remote_to_local) {
            if (auto it = remote_to_local->find(id); it != remote_to_local->end()) {
                lookup = it->second;
            }
        }
        return ooo::ObjectRegistry::Get().FindObjectById(lookup);
    };
    using ooo::EReflectedValueKind;
    using ooo::FReflectedPropValue;
    if (prop.Getter && prop.Setter) {
        const auto kind = static_cast<EReflectedValueKind>(r.ReadBits(8));
        if (r.HasError() || kind == EReflectedValueKind::None) return;
        FReflectedPropValue val;
        val.kind = kind;
        switch (kind) {
            case EReflectedValueKind::Bool:
                val = FReflectedPropValue::MakeBool(r.ReadBool());
                break;
            case EReflectedValueKind::Int:
                val = FReflectedPropValue::MakeInt(r.ReadInt64());
                break;
            case EReflectedValueKind::Float:
                val = FReflectedPropValue::MakeFloat(r.ReadFloat());
                break;
            case EReflectedValueKind::Double:
                val = FReflectedPropValue::MakeDouble(r.ReadDouble());
                break;
            case EReflectedValueKind::Name:
                val = FReflectedPropValue::MakeName(r.ReadString());
                break;
            case EReflectedValueKind::String:
                val = FReflectedPropValue::MakeString(r.ReadString());
                break;
            case EReflectedValueKind::GameplayTag:
                val = FReflectedPropValue::MakeGameplayTag(r.ReadString());
                break;
            case EReflectedValueKind::ObjectPath:
                val = FReflectedPropValue::MakeObjectPath(r.ReadString());
                break;
            case EReflectedValueKind::ClassPath:
                val = FReflectedPropValue::MakeClassPath(r.ReadString());
                break;
            case EReflectedValueKind::Vector:
                val = FReflectedPropValue::MakeVector(r.ReadVector(vector_precision));
                break;
            case EReflectedValueKind::Rotator:
                val = FReflectedPropValue::MakeRotator(r.ReadRotator());
                break;
            case EReflectedValueKind::Color: {
                float cr = r.ReadFloat(), cg = r.ReadFloat(), cb = r.ReadFloat(), ca = r.ReadFloat();
                val = FReflectedPropValue::MakeColor(FLinearColor(cr, cg, cb, ca));
                break;
            }
            case EReflectedValueKind::ObjectPtr: {
                const ooo::Uuid7 id = r.ReadUuid();
                if (id.IsNil()) {
                    val = FReflectedPropValue::MakeObjectPtr(nullptr);
                } else {
                    UObject* obj = resolveObjId(id);
                    if (!obj) {
                        // Remote non-nil subobject/actor UUIDv7 unmapped in this process:
                        // preserve existing local object reference instead of clobbering with nullptr.
                        return;
                    }
                    val = FReflectedPropValue::MakeObjectPtr(obj);
                }
                break;
            }
            default:
                return;
        }
        if (!r.HasError()) {
            prop.Setter(static_cast<UObject*>(container), val);
        }
        return;
    }
    void* ptr = prop.ContainerPtrToValuePtr(container);
    switch (prop.Type) {
        case EPropertyType::Bool: {
            const bool v = r.ReadBool();
            if (!r.HasError()) *static_cast<bool*>(ptr) = v;
            break;
        }
        case EPropertyType::Int32: {
            const int32 v = r.ReadInt32();
            if (!r.HasError()) *static_cast<int32*>(ptr) = v;
            break;
        }
        case EPropertyType::Int64: {
            const int64 v = r.ReadInt64();
            if (!r.HasError()) *static_cast<int64*>(ptr) = v;
            break;
        }
        case EPropertyType::Float: {
            const float v = r.ReadFloat();
            if (!r.HasError()) *static_cast<float*>(ptr) = v;
            break;
        }
        case EPropertyType::Double: {
            const double v = r.ReadDouble();
            if (!r.HasError()) *static_cast<double*>(ptr) = v;
            break;
        }
        case EPropertyType::FString: {
            std::string s = r.ReadString();
            if (!r.HasError()) *static_cast<FString*>(ptr) = FString(std::move(s));
            break;
        }
        case EPropertyType::FName: {
            std::string s = r.ReadString();
            if (!r.HasError()) *static_cast<FName*>(ptr) = FName(s.c_str());
            break;
        }
        case EPropertyType::FVector: {
            const FVector v = r.ReadVector(vector_precision);
            if (!r.HasError()) *static_cast<FVector*>(ptr) = v;
            break;
        }
        case EPropertyType::FRotator: {
            const FRotator rot = r.ReadRotator();
            if (!r.HasError()) *static_cast<FRotator*>(ptr) = rot;
            break;
        }
        case EPropertyType::FQuat: {
            const FQuat q = r.ReadQuat();
            if (!r.HasError()) *static_cast<FQuat*>(ptr) = q;
            break;
        }
        case EPropertyType::FTransform: {
            const FVector loc = r.ReadVector(vector_precision);
            const FQuat rot = r.ReadQuat();
            const FVector scl = r.ReadVector(vector_precision);
            if (!r.HasError()) {
                *static_cast<FTransform*>(ptr) = FTransform(rot, loc, scl);
            }
            break;
        }
        case EPropertyType::ObjectPtr: {
            const ooo::Uuid7 id = r.ReadUuid();
            if (!r.HasError()) {
                if (id.IsNil()) {
                    *static_cast<UObject**>(ptr) = nullptr;
                } else if (UObject* obj = resolveObjId(id)) {
                    *static_cast<UObject**>(ptr) = obj;
                }
            }
            break;
        }
        case EPropertyType::Struct: {
            const uint32_t sz = r.ReadUInt32();
            if (!r.HasError() && sz == prop.ElementSize && sz > 0) {
                r.ReadBytes(static_cast<uint8_t*>(ptr), sz);
            }
            break;
        }
        default:
            break;
    }
}

bool RotatorsDiffer(const FRotator& a, const FRotator& b, double tol_deg = 0.01) {
    return std::fabs(FMath::FindDeltaAngleDegrees(a.Pitch, b.Pitch)) > tol_deg ||
           std::fabs(FMath::FindDeltaAngleDegrees(a.Yaw, b.Yaw)) > tol_deg ||
           std::fabs(FMath::FindDeltaAngleDegrees(a.Roll, b.Roll)) > tol_deg;
}

} // namespace

// ============================================================================
// FNetBitWriter
// ============================================================================

void FNetBitWriter::Reset() {
    Buffer_.clear();
    NumBits_ = 0;
}

void FNetBitWriter::WriteBit(bool value) {
    const size_t byte_idx = NumBits_ >> 3;
    const uint32_t bit_idx = static_cast<uint32_t>(NumBits_ & 7u);
    if (byte_idx >= Buffer_.size()) {
        Buffer_.push_back(0u);
    }
    if (value) {
        Buffer_[byte_idx] |= static_cast<uint8_t>(1u << bit_idx);
    }
    ++NumBits_;
}

void FNetBitWriter::WriteBits(uint32_t value, uint32_t num_bits) {
    if (num_bits == 0) return;
    if (num_bits > 32) num_bits = 32;
    for (uint32_t i = 0; i < num_bits; ++i) {
        WriteBit(((value >> i) & 1u) != 0u);
    }
}

void FNetBitWriter::WriteUInt64(uint64_t value) {
    WriteBits(static_cast<uint32_t>(value & 0xFFFFFFFFull), 32);
    WriteBits(static_cast<uint32_t>(value >> 32), 32);
}

void FNetBitWriter::WriteInt32(int32_t value) {
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    WriteBits(u, 32);
}

void FNetBitWriter::WriteInt64(int64_t value) {
    uint64_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    WriteUInt64(u);
}

void FNetBitWriter::WriteFloat(float value) {
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    WriteBits(u, 32);
}

void FNetBitWriter::WriteDouble(double value) {
    uint64_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    WriteUInt64(u);
}

void FNetBitWriter::WriteBytes(const uint8_t* data, size_t count) {
    if (!data || count == 0) return;
    for (size_t i = 0; i < count; ++i) {
        WriteBits(static_cast<uint32_t>(data[i]), 8);
    }
}

void FNetBitWriter::WriteVector(const FVector& v, double precision) {
    if (precision <= 0.0 || !std::isfinite(precision)) {
        WriteDouble(v.X);
        WriteDouble(v.Y);
        WriteDouble(v.Z);
        return;
    }

    const int64_t qx = static_cast<int64_t>(std::llround(v.X / precision));
    const int64_t qy = static_cast<int64_t>(std::llround(v.Y / precision));
    const int64_t qz = static_cast<int64_t>(std::llround(v.Z / precision));

    const uint64_t ux = ZigZagEncode64(qx);
    const uint64_t uy = ZigZagEncode64(qy);
    const uint64_t uz = ZigZagEncode64(qz);

    const uint64_t max_u = std::max(ux, std::max(uy, uz));
    const uint32_t bit_width = RequiredBits64(max_u); // 0..64

    WriteBits(bit_width, 7);
    if (bit_width > 0) {
        WriteBits64(*this, ux, bit_width);
        WriteBits64(*this, uy, bit_width);
        WriteBits64(*this, uz, bit_width);
    }
}

void FNetBitWriter::WriteRotator(const FRotator& r, uint32_t bits_per_axis) {
    if (bits_per_axis == 0) {
        WriteDouble(r.Pitch);
        WriteDouble(r.Yaw);
        WriteDouble(r.Roll);
        return;
    }
    if (bits_per_axis > 24) bits_per_axis = 24;

    const double scale = static_cast<double>(1u << bits_per_axis) / 360.0;
    const uint32_t mask = (1u << bits_per_axis) - 1u;

    auto pack_axis = [scale, mask](double deg) -> uint32_t {
        const double m = deg - std::floor(deg / 360.0) * 360.0;
        const long long q = std::llround(m * scale);
        return static_cast<uint32_t>(q) & mask;
    };

    WriteBits(pack_axis(r.Pitch), bits_per_axis);
    WriteBits(pack_axis(r.Yaw), bits_per_axis);
    WriteBits(pack_axis(r.Roll), bits_per_axis);
}

void FNetBitWriter::WriteQuat(const FQuat& q) {
    WriteDouble(q.X);
    WriteDouble(q.Y);
    WriteDouble(q.Z);
    WriteDouble(q.W);
}

void FNetBitWriter::WriteString(const std::string& s) {
    const uint32_t len = static_cast<uint32_t>(std::min<size_t>(s.size(), kMaxStringBytes));
    WriteUInt32(len);
    if (len > 0) {
        WriteBytes(reinterpret_cast<const uint8_t*>(s.data()), len);
    }
}

void FNetBitWriter::WriteUuid(const ooo::Uuid7& id) {
    WriteBytes(id.raw.bytes, 16);
}

std::vector<uint8_t> FNetBitWriter::TakeBuffer() {
    NumBits_ = 0;
    return std::move(Buffer_);
}

// ============================================================================
// FNetBitReader
// ============================================================================

FNetBitReader::FNetBitReader(const uint8_t* data, size_t num_bytes, size_t num_bits)
    : Data_(data),
      TotalBits_(num_bits > 0 ? std::min(num_bits, num_bytes * 8u) : num_bytes * 8u),
      BitPos_(0),
      bError_(false) {}

FNetBitReader::FNetBitReader(const std::vector<uint8_t>& buffer, size_t num_bits)
    : FNetBitReader(buffer.data(), buffer.size(), num_bits) {}

bool FNetBitReader::ReadBit() {
    if (!Data_ || BitPos_ >= TotalBits_) {
        bError_ = true;
        return false;
    }
    const size_t byte_idx = BitPos_ >> 3;
    const uint32_t bit_idx = static_cast<uint32_t>(BitPos_ & 7u);
    ++BitPos_;
    return ((Data_[byte_idx] >> bit_idx) & 1u) != 0u;
}

uint32_t FNetBitReader::ReadBits(uint32_t num_bits) {
    if (num_bits == 0) return 0u;
    if (num_bits > 32) num_bits = 32;
    if (GetBitsLeft() < num_bits) {
        bError_ = true;
        return 0u;
    }
    uint32_t out = 0u;
    for (uint32_t i = 0; i < num_bits; ++i) {
        if (ReadBit()) {
            out |= (1u << i);
        }
    }
    return out;
}

uint64_t FNetBitReader::ReadUInt64() {
    const uint64_t lo = static_cast<uint64_t>(ReadBits(32));
    const uint64_t hi = static_cast<uint64_t>(ReadBits(32));
    return lo | (hi << 32);
}

int32_t FNetBitReader::ReadInt32() {
    const uint32_t u = ReadBits(32);
    int32_t out = 0;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

int64_t FNetBitReader::ReadInt64() {
    const uint64_t u = ReadUInt64();
    int64_t out = 0;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

float FNetBitReader::ReadFloat() {
    const uint32_t u = ReadBits(32);
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

double FNetBitReader::ReadDouble() {
    const uint64_t u = ReadUInt64();
    double out = 0.0;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

void FNetBitReader::ReadBytes(uint8_t* out_data, size_t count) {
    if (count == 0) return;
    if (!out_data || GetBitsLeft() < count * 8u) {
        bError_ = true;
        return;
    }
    for (size_t i = 0; i < count; ++i) {
        out_data[i] = static_cast<uint8_t>(ReadBits(8));
    }
}

FVector FNetBitReader::ReadVector(double precision) {
    if (precision <= 0.0 || !std::isfinite(precision)) {
        const double x = ReadDouble();
        const double y = ReadDouble();
        const double z = ReadDouble();
        return FVector(x, y, z);
    }

    const uint32_t bit_width = ReadBits(7);
    if (bError_ || bit_width > 64) {
        bError_ = true;
        return FVector::ZeroVector;
    }
    if (bit_width == 0) {
        return FVector::ZeroVector;
    }

    const uint64_t ux = ReadBits64(*this, bit_width);
    const uint64_t uy = ReadBits64(*this, bit_width);
    const uint64_t uz = ReadBits64(*this, bit_width);
    if (bError_) return FVector::ZeroVector;

    const double x = static_cast<double>(ZigZagDecode64(ux)) * precision;
    const double y = static_cast<double>(ZigZagDecode64(uy)) * precision;
    const double z = static_cast<double>(ZigZagDecode64(uz)) * precision;
    return FVector(x, y, z);
}

FRotator FNetBitReader::ReadRotator(uint32_t bits_per_axis) {
    if (bits_per_axis == 0) {
        const double p = ReadDouble();
        const double y = ReadDouble();
        const double r = ReadDouble();
        return FRotator(p, y, r);
    }
    if (bits_per_axis > 24) bits_per_axis = 24;

    const double inv_scale = 360.0 / static_cast<double>(1u << bits_per_axis);
    const uint32_t qp = ReadBits(bits_per_axis);
    const uint32_t qy = ReadBits(bits_per_axis);
    const uint32_t qr = ReadBits(bits_per_axis);
    if (bError_) return FRotator::ZeroRotator;

    return FRotator(
        FMath::UnwindDegrees(static_cast<double>(qp) * inv_scale),
        FMath::UnwindDegrees(static_cast<double>(qy) * inv_scale),
        FMath::UnwindDegrees(static_cast<double>(qr) * inv_scale)
    );
}

FQuat FNetBitReader::ReadQuat() {
    const double x = ReadDouble();
    const double y = ReadDouble();
    const double z = ReadDouble();
    const double w = ReadDouble();
    return FQuat(x, y, z, w);
}

std::string FNetBitReader::ReadString() {
    const uint32_t len = ReadUInt32();
    if (bError_ || len > kMaxStringBytes || GetBitsLeft() < static_cast<size_t>(len) * 8u) {
        bError_ = true;
        return {};
    }
    std::string out(len, '\0');
    if (len > 0) {
        ReadBytes(reinterpret_cast<uint8_t*>(out.data()), len);
    }
    return out;
}

ooo::Uuid7 FNetBitReader::ReadUuid() {
    ooo::Uuid7 id = ooo::Uuid7::Nil();
    ReadBytes(id.raw.bytes, 16);
    return id;
}

// ============================================================================
// UVioNetDriver
// ============================================================================

UVioNetDriver::UVioNetDriver() : DriverId(ooo::Uuid7::New()) {}

UVioNetDriver::~UVioNetDriver() {
    DisconnectLoopback();
    CloseUdp();
    ClearEncryptionKey();
}

void UVioNetDriver::ConnectLoopback(UVioNetDriver* peer) {
    if (peer == this) return;
    DisconnectLoopback();
    if (!peer) return;
    if (peer->LoopbackPeer_ && peer->LoopbackPeer_ != this) {
        peer->DisconnectLoopback();
    }
    LoopbackPeer_ = peer;
    peer->LoopbackPeer_ = this;
    const EVioNetDriverRole prev_self_role = TransportRole_;
    const EVioNetDriverRole prev_peer_role = peer->TransportRole_;
    if (TransportRole_ == EVioNetDriverRole::Auto && peer->TransportRole_ == EVioNetDriverRole::Auto) {
        TransportRole_ = EVioNetDriverRole::Initiator;
        peer->TransportRole_ = EVioNetDriverRole::Responder;
    } else if (TransportRole_ == EVioNetDriverRole::Auto) {
        TransportRole_ = (peer->TransportRole_ == EVioNetDriverRole::Initiator)
            ? EVioNetDriverRole::Responder
            : EVioNetDriverRole::Initiator;
    } else if (peer->TransportRole_ == EVioNetDriverRole::Auto) {
        peer->TransportRole_ = (TransportRole_ == EVioNetDriverRole::Initiator)
            ? EVioNetDriverRole::Responder
            : EVioNetDriverRole::Initiator;
    }
    if (bEncryptionEnabled_ && (TransportRole_ != prev_self_role || !bHasTxSalt_)) {
        if (!RebuildDriverCryptoContexts()) {
            TransportRole_ = prev_self_role;
        }
    }
    if (peer->bEncryptionEnabled_ && (peer->TransportRole_ != prev_peer_role || !peer->bHasTxSalt_)) {
        if (!peer->RebuildDriverCryptoContexts()) {
            peer->TransportRole_ = prev_peer_role;
        }
    }
}

void UVioNetDriver::DisconnectLoopback() {
    if (LoopbackPeer_) {
        UVioNetDriver* other = LoopbackPeer_;
        LoopbackPeer_ = nullptr;
        if (other->LoopbackPeer_ == this) {
            other->LoopbackPeer_ = nullptr;
        }
    }
}

bool UVioNetDriver::BindUdp(uint16_t port) {
    if (bRequireProductionApprovedTransport_ && !VioNetCrypto::IsProductionTransportApproved()) {
        return false;
    }
    if (!bEncryptionEnabled_ && !bAllowInsecurePlaintextForDevelopment_) {
        return false;
    }
    if (bEncryptionEnabled_ && bMasterKeyLifetimeExhausted_) {
        return false;
    }
    VioEnsureSocketsInit();
    CloseUdp();
    if (bEncryptionEnabled_ && bMasterKeyLifetimeExhausted_) {
        return false;
    }

    const int fd = static_cast<int>(::socket(AF_INET, SOCK_DGRAM, 0));
    if (fd < 0) return false;

    const int reuse = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

    if (!VioSetNonBlocking(fd)) {
        VioCloseSocket(fd);
        return false;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(port);

    if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0) {
        VioCloseSocket(fd);
        return false;
    }

    sockaddr_in bound_addr{};
    vio_socklen_t bound_len = sizeof(bound_addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&bound_addr), &bound_len) == 0) {
        BoundUdpPort_ = ntohs(bound_addr.sin_port);
    } else {
        BoundUdpPort_ = port;
    }

    UdpFd_ = fd;
    return true;
}

bool UVioNetDriver::SetRemoteUdp(const std::string& host, uint16_t port) {
    if (host.empty() || port == 0) {
        bHasRemoteUdp_ = false;
        return false;
    }

    uint32_t resolved = 0;
    if (!ResolveIpv4Host(host, resolved)) {
        bHasRemoteUdp_ = false;
        return false;
    }
    RemoteIpv4Addr_ = resolved;
    RemoteUdpPort_ = port;
    bHasRemoteUdp_ = true;
    if (!bMultiClientServer_ && TransportRole_ == EVioNetDriverRole::Auto) {
        TransportRole_ = EVioNetDriverRole::Initiator;
        if (bEncryptionEnabled_ && !RebuildDriverCryptoContexts()) {
            TransportRole_ = EVioNetDriverRole::Auto;
            bHasRemoteUdp_ = false;
            RemoteIpv4Addr_ = 0;
            RemoteUdpPort_ = 0;
            return false;
        }
    }
    return true;
}

std::string UVioNetDriver::GetRemoteUdpHost() const {
    if (!bHasRemoteUdp_) return {};
    char buf[INET_ADDRSTRLEN]{};
    in_addr addr{};
    addr.s_addr = RemoteIpv4Addr_;
    if (::inet_ntop(AF_INET, &addr, buf, sizeof(buf)) != nullptr) {
        return std::string(buf);
    }
    return {};
}

void UVioNetDriver::RetireActiveSaltsForKeyLifetime(bool retire_single, bool retire_peers) {
    if (!bEncryptionEnabled_) return;
    if (retire_single && bHasRecvSalt_) {
        if (!TryRetireSalt(RecvSalt_, RetiredRecvSalts_)) {
            bMasterKeyLifetimeExhausted_ = true;
        }
        RecvCrypto_.reset();
        RecvSalt_.fill(0);
        bHasRecvSalt_ = false;
    }
    if (retire_peers) {
        for (auto& kv : Clients_) {
            if (kv.second.has_recv_salt) {
                if (!TryRetireSalt(kv.second.recv_salt, RetiredRecvSalts_)) {
                    bMasterKeyLifetimeExhausted_ = true;
                }
                kv.second.recv_crypto.reset();
                kv.second.recv_salt.fill(0);
                kv.second.has_recv_salt = false;
            }
        }
    }
}

bool UVioNetDriver::IsSaltActiveOnOtherEndpoint(const std::array<uint8_t, kDriverSaltBytes>& salt,
                                                const ooo::Uuid7* self_peer_id) const {
    if (bHasRecvSalt_ && (!self_peer_id || self_peer_id->IsValid())) {
        if (self_peer_id != nullptr && RecvSalt_ == salt) {
            return true;
        }
    }
    for (const auto& kv : Clients_) {
        if (self_peer_id && kv.first == *self_peer_id) continue;
        if (kv.second.has_recv_salt && kv.second.recv_salt == salt) {
            return true;
        }
    }
    return false;
}

void UVioNetDriver::CloseUdp() {
    // Preserve full master-key receive history across UDP close/rebind by retiring
    // every active single-socket and multi-client peer salt before clearing Clients_.
    RetireActiveSaltsForKeyLifetime(/*retire_single=*/true, /*retire_peers=*/true);
    if (UdpFd_ >= 0) {
        VioCloseSocket(UdpFd_);
        UdpFd_ = -1;
    }
    BoundUdpPort_ = 0;
    bHasRemoteUdp_ = false;
    RemoteIpv4Addr_ = 0;
    RemoteUdpPort_ = 0;
    bMultiClientServer_ = false;
    Clients_.clear();
    EndpointToClientId_.clear();
    DelayedOutbound_.clear();
}

bool UVioNetDriver::SetTransportRole(EVioNetDriverRole role) {
    if (role == TransportRole_) return true;
    const EVioNetDriverRole prev_role = TransportRole_;
    TransportRole_ = role;
    if (bEncryptionEnabled_ && !RebuildDriverCryptoContexts()) {
        TransportRole_ = prev_role;
        return false;
    }
    return true;
}

bool UVioNetDriver::RebuildDriverCryptoContexts() {
    if (!bEncryptionEnabled_) {
        SendCrypto_.reset();
        RecvCrypto_.reset();
        TxSalt_.fill(0);
        bHasTxSalt_ = false;
        TxSaltRotationCount_ = 0;
        bMasterKeyLifetimeExhausted_ = false;
        RecvSalt_.fill(0);
        bHasRecvSalt_ = false;
        RetiredRecvSalts_.clear();
        for (auto& kv : Clients_) {
            kv.second.send_crypto.reset();
            kv.second.recv_crypto.reset();
            kv.second.tx_salt.fill(0);
            kv.second.has_tx_salt = false;
            kv.second.recv_salt.fill(0);
            kv.second.has_recv_salt = false;
        }
        return true;
    }

    if (bMasterKeyLifetimeExhausted_) {
        return false;
    }

    // 1. Atomically verify both retired-salt and tx-salt rotation budgets BEFORE mutating any state.
    std::unordered_set<std::string> pending_retire;
    if (bHasRecvSalt_) {
        const std::string k = SaltToKey(RecvSalt_);
        if (RetiredRecvSalts_.find(k) == RetiredRecvSalts_.end()) {
            pending_retire.insert(k);
        }
    }
    for (const auto& kv : Clients_) {
        if (kv.second.has_recv_salt) {
            const std::string k = SaltToKey(kv.second.recv_salt);
            if (RetiredRecvSalts_.find(k) == RetiredRecvSalts_.end()) {
                pending_retire.insert(k);
            }
        }
    }
    if (RetiredRecvSalts_.size() + pending_retire.size() > kMaxRetiredSalts) {
        return false;
    }

    const bool is_initial_key_install = (!bHasTxSalt_ && Clients_.empty());
    const size_t tx_rotations_needed = is_initial_key_install
        ? 0u
        : ((bHasTxSalt_ ? 1u : 0u) + Clients_.size());
    if (TxSaltRotationCount_ + tx_rotations_needed > kMaxRetiredSalts) {
        return false;
    }

    // 2. Pre-generate all required CSPRNG salts before touching live crypto contexts.
    std::array<uint8_t, kDriverSaltBytes> next_tx_salt{};
    if (!GenerateDriverSalt(next_tx_salt)) {
        return false;
    }
    std::vector<std::pair<ooo::Uuid7, std::array<uint8_t, kDriverSaltBytes>>> next_peer_salts;
    next_peer_salts.reserve(Clients_.size());
    for (const auto& kv : Clients_) {
        std::array<uint8_t, kDriverSaltBytes> ps{};
        if (!GenerateDriverSalt(ps)) {
            return false;
        }
        next_peer_salts.emplace_back(kv.first, ps);
    }

    // 3. Commit atomically: retire all active receive salts and install fresh directional contexts.
    for (const std::string& k : pending_retire) {
        RetiredRecvSalts_.insert(k);
    }
    const EVioNetCryptoDirection send_dir = EffectiveSendDirForRole(TransportRole_, bMultiClientServer_);
    TxSalt_ = next_tx_salt;
    bHasTxSalt_ = true;
    TxSaltRotationCount_ += tx_rotations_needed;
    SendCrypto_ = CreateDirectionalDriverCrypto(EncryptionKey_, send_dir, TxSalt_);
    RecvCrypto_.reset();
    RecvSalt_.fill(0);
    bHasRecvSalt_ = false;

    for (const auto& ps : next_peer_salts) {
        auto it = Clients_.find(ps.first);
        if (it == Clients_.end()) continue;
        it->second.tx_salt = ps.second;
        it->second.has_tx_salt = true;
        it->second.send_crypto = CreateDirectionalDriverCrypto(EncryptionKey_, send_dir, it->second.tx_salt);
        it->second.recv_crypto.reset();
        it->second.recv_salt.fill(0);
        it->second.has_recv_salt = false;
    }
    return true;
}

bool UVioNetDriver::Rekey() {
    if (!bEncryptionEnabled_ || bMasterKeyLifetimeExhausted_) return false;
    const size_t tx_rotations_needed = 1u + Clients_.size();
    if (TxSaltRotationCount_ + tx_rotations_needed > kMaxRetiredSalts) return false;
    const EVioNetCryptoDirection send_dir = EffectiveSendDirForRole(TransportRole_, bMultiClientServer_);
    std::array<uint8_t, kDriverSaltBytes> fresh_salt{};
    if (!GenerateDriverSalt(fresh_salt)) return false;
    std::vector<std::pair<ooo::Uuid7, std::array<uint8_t, kDriverSaltBytes>>> peer_salts;
    peer_salts.reserve(Clients_.size());
    for (const auto& kv : Clients_) {
        std::array<uint8_t, kDriverSaltBytes> peer_salt{};
        if (!GenerateDriverSalt(peer_salt)) return false;
        peer_salts.emplace_back(kv.first, peer_salt);
    }
    TxSalt_ = fresh_salt;
    bHasTxSalt_ = true;
    TxSaltRotationCount_ += tx_rotations_needed;
    SendCrypto_ = CreateDirectionalDriverCrypto(EncryptionKey_, send_dir, TxSalt_);
    for (const auto& ps : peer_salts) {
        auto it = Clients_.find(ps.first);
        if (it == Clients_.end()) continue;
        it->second.tx_salt = ps.second;
        it->second.has_tx_salt = true;
        it->second.send_crypto = CreateDirectionalDriverCrypto(EncryptionKey_, send_dir, it->second.tx_salt);
    }
    return true;
}

bool UVioNetDriver::SetEncryptionKey(const uint8_t key[32]) {
    if (!key || IsAllZeroKey32(key)) {
        ClearEncryptionKey();
        return false;
    }
    // Reinstalling the exact same master key MUST NOT reset retired-salt history or rotation budgets!
    if (bEncryptionEnabled_ && crypto_verify32(EncryptionKey_, key) == 0) {
        return RebuildDriverCryptoContexts();
    }
    // Brand-new distinct master key establishes a fresh cryptographic domain and salt budget.
    std::memcpy(EncryptionKey_, key, 32);
    bEncryptionEnabled_ = true;
    bMasterKeyLifetimeExhausted_ = false;
    TxSaltRotationCount_ = 0;
    RetiredRecvSalts_.clear();
    TxSalt_.fill(0);
    bHasTxSalt_ = false;
    RecvSalt_.fill(0);
    bHasRecvSalt_ = false;
    RecvCrypto_.reset();
    for (auto& kv : Clients_) {
        kv.second.tx_salt.fill(0);
        kv.second.has_tx_salt = false;
        kv.second.recv_salt.fill(0);
        kv.second.has_recv_salt = false;
        kv.second.recv_crypto.reset();
    }
    return RebuildDriverCryptoContexts();
}

void UVioNetDriver::ClearEncryptionKey() {
    VioNetCrypto::WipeMemory(EncryptionKey_, sizeof(EncryptionKey_));
    bEncryptionEnabled_ = false;
    RebuildDriverCryptoContexts();
}

void UVioNetDriver::SetImpairmentConfig(const FVioNetImpairmentConfig& cfg) {
    ImpairmentConfig_ = cfg;
    ImpairmentConfig_.packet_loss_rate = std::clamp(cfg.packet_loss_rate, 0.0f, 1.0f);
    ImpairmentConfig_.reorder_rate = std::clamp(cfg.reorder_rate, 0.0f, 1.0f);
    ImpairmentConfig_.base_latency_ms = std::max(0.0f, cfg.base_latency_ms);
    ImpairmentConfig_.jitter_ms = std::max(0.0f, cfg.jitter_ms);
    RngState_ = (cfg.rng_seed != 0ULL) ? cfg.rng_seed : 0x564E4554ULL;
}

bool UVioNetDriver::EnableMultiClientServer(uint16_t port) {
    if (!BindUdp(port)) {
        return false;
    }
    bMultiClientServer_ = true;
    const EVioNetDriverRole prev_role = TransportRole_;
    TransportRole_ = EVioNetDriverRole::Responder;
    Clients_.clear();
    EndpointToClientId_.clear();
    if (bEncryptionEnabled_ && (prev_role != EVioNetDriverRole::Responder || !bHasTxSalt_)) {
        if (!RebuildDriverCryptoContexts()) {
            TransportRole_ = prev_role;
            CloseUdp();
            return false;
        }
    }
    return true;
}

ooo::Uuid7 UVioNetDriver::RegisterClientPeer(const std::string& host, uint16_t port) {
    if (host.empty() || port == 0) return ooo::Uuid7::Nil();
    uint32_t ipv4 = 0;
    if (!ResolveIpv4Host(host, ipv4)) return ooo::Uuid7::Nil();

    const FEndpointKey key{ipv4, port};
    auto existing = EndpointToClientId_.find(key);
    if (existing != EndpointToClientId_.end()) {
        return existing->second;
    }

    FClientPeer peer;
    peer.client_id = ooo::Uuid7::New();
    peer.ipv4_addr = ipv4;
    peer.udp_port = port;
    if (bEncryptionEnabled_) {
        if (bMasterKeyLifetimeExhausted_ || TxSaltRotationCount_ >= kMaxRetiredSalts) {
            return ooo::Uuid7::Nil();
        }
        const EVioNetCryptoDirection send_dir = EffectiveSendDirForRole(TransportRole_, bMultiClientServer_);
        if (!GenerateDriverSalt(peer.tx_salt)) {
            return ooo::Uuid7::Nil();
        }
        peer.has_tx_salt = true;
        ++TxSaltRotationCount_;
        peer.send_crypto = CreateDirectionalDriverCrypto(EncryptionKey_, send_dir, peer.tx_salt);
    }

    const ooo::Uuid7 cid = peer.client_id;
    Clients_.emplace(cid, std::move(peer));
    EndpointToClientId_.emplace(key, cid);
    return cid;
}

bool UVioNetDriver::RemoveClientPeer(const ooo::Uuid7& client_id) {
    auto it = Clients_.find(client_id);
    if (it == Clients_.end()) return false;
    // Retire the peer's active receive salt into driver-scoped history before erasing
    // so reconnecting peers cannot replay salts used prior to removal.
    if (bEncryptionEnabled_ && it->second.has_recv_salt) {
        if (!TryRetireSalt(it->second.recv_salt, RetiredRecvSalts_)) {
            bMasterKeyLifetimeExhausted_ = true;
        }
    }
    const FEndpointKey key{it->second.ipv4_addr, it->second.udp_port};
    EndpointToClientId_.erase(key);
    Clients_.erase(it);
    return true;
}

std::vector<ooo::Uuid7> UVioNetDriver::GetConnectedClientIds() const {
    std::vector<ooo::Uuid7> ids;
    ids.reserve(Clients_.size());
    for (const auto& kv : Clients_) {
        ids.push_back(kv.first);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

size_t UVioNetDriver::GetConnectedClientCount() const {
    return Clients_.size();
}

void UVioNetDriver::ClearBaseline(const ooo::Uuid7& actor_id) {
    Baselines_.erase(actor_id);
    for (auto& kv : Clients_) {
        kv.second.baselines.erase(actor_id);
    }
}

void UVioNetDriver::ClearAllBaselines() {
    Baselines_.clear();
    for (auto& kv : Clients_) {
        kv.second.baselines.clear();
    }
}

bool UVioNetDriver::SetActorReplicationId(AActor* actor, const ooo::Uuid7& net_id) {
    if (!actor || !net_id.IsValid()) return false;
    return ooo::ObjectRegistry::Get().RebindObjectId(actor, net_id);
}

bool UVioNetDriver::ReplicateActorDelta(const AActor* actor, FNetBitWriter& out, double vector_precision) {
    return ReplicateActorDeltaInto(actor, out, vector_precision, Baselines_);
}

bool UVioNetDriver::ReplicateActorDeltaInto(const AActor* actor,
                                            FNetBitWriter& out,
                                            double vector_precision,
                                            std::unordered_map<ooo::Uuid7, FActorBaseline>& baselines) {
    LastReplicatedPropCount_ = 0;
    if (!actor) return false;

    const UClass* cls = actor->GetClass();
    const std::vector<const FProperty*> all_props = CollectReflectedProperties(cls);
    std::vector<const FProperty*> rep_props;
    rep_props.reserve(all_props.size());
    for (const FProperty* p : all_props) {
        if (p && IsPropertyReplicable(*p)) {
            rep_props.push_back(p);
        }
    }

    FActorBaseline& baseline = baselines[actor->ObjectId];
    if (baseline.property_snapshots.size() != rep_props.size()) {
        baseline.property_snapshots.resize(rep_props.size());
        baseline.has_baseline = false;
    }

    // Check transform changes
    const bool has_root = (actor->GetRootComponent() != nullptr);
    const FTransform cur_xf = actor->GetActorTransform();
    const FVector cur_loc = cur_xf.GetLocation();
    const FRotator cur_rot = cur_xf.Rotator();
    const FVector cur_scale = cur_xf.GetScale3D();

    const double vec_tol = (vector_precision > 0.0) ? (vector_precision * 0.5) : SMALL_NUMBER;
    bool loc_dirty = false;
    bool rot_dirty = false;
    bool scale_dirty = false;
    if (has_root) {
        if (!baseline.has_baseline || !baseline.has_transform) {
            loc_dirty = true;
            rot_dirty = true;
            scale_dirty = true;
        } else {
            loc_dirty = !cur_loc.Equals(baseline.last_location, vec_tol);
            rot_dirty = RotatorsDiffer(cur_rot, baseline.last_rotation);
            scale_dirty = !cur_scale.Equals(baseline.last_scale, vec_tol);
        }
    }
    const bool transform_dirty = loc_dirty || rot_dirty || scale_dirty;

    // Check reflected properties against baseline snapshots
    std::vector<bool> prop_dirty(rep_props.size(), false);
    std::vector<std::vector<uint8_t>> current_snaps(rep_props.size());
    size_t dirty_prop_count = 0;

    for (size_t i = 0; i < rep_props.size(); ++i) {
        FNetBitWriter snap_writer;
        WritePropertyValue(actor, *rep_props[i], snap_writer, vector_precision);
        current_snaps[i] = snap_writer.TakeBuffer();

        if (!baseline.has_baseline || current_snaps[i] != baseline.property_snapshots[i]) {
            prop_dirty[i] = true;
            ++dirty_prop_count;
        }
    }

    if (!transform_dirty && dirty_prop_count == 0) {
        baseline.has_baseline = true;
        return false;
    }

    // Emit compact delta header + ONLY changed fields
    out.WriteUuid(actor->ObjectId);
    out.WriteBit(transform_dirty);
    if (transform_dirty) {
        out.WriteBit(loc_dirty);
        out.WriteBit(rot_dirty);
        out.WriteBit(scale_dirty);
        if (loc_dirty) out.WriteVector(cur_loc, vector_precision);
        if (rot_dirty) out.WriteRotator(cur_rot);
        if (scale_dirty) out.WriteVector(cur_scale, vector_precision);

        baseline.has_transform = true;
        baseline.last_location = cur_loc;
        baseline.last_rotation = cur_rot;
        baseline.last_scale = cur_scale;
    }

    const uint32_t prop_count = static_cast<uint32_t>(std::min<size_t>(rep_props.size(), 65535u));
    out.WriteBits(prop_count, 16);
    for (uint32_t i = 0; i < prop_count; ++i) {
        out.WriteBit(prop_dirty[i]);
    }
    for (uint32_t i = 0; i < prop_count; ++i) {
        if (prop_dirty[i]) {
            WritePropertyValue(actor, *rep_props[i], out, vector_precision);
            baseline.property_snapshots[i] = std::move(current_snaps[i]);
        }
    }

    baseline.has_baseline = true;
    LastReplicatedPropCount_ = dirty_prop_count;
    return true;
}

bool UVioNetDriver::ApplyActorDelta(AActor* actor, FNetBitReader& in, double vector_precision) {
    const ooo::Uuid7 actor_id = in.ReadUuid();
    if (in.HasError()) return false;

    if (!actor) {
        actor = Cast<AActor>(ooo::ObjectRegistry::Get().FindObjectById(actor_id));
    }
    if (!actor || actor->IsGarbage()) return false;

    const bool transform_dirty = in.ReadBit();
    if (in.HasError()) return false;

    if (transform_dirty) {
        const bool loc_dirty = in.ReadBit();
        const bool rot_dirty = in.ReadBit();
        const bool scale_dirty = in.ReadBit();
        if (in.HasError()) return false;

        if (loc_dirty) {
            const FVector loc = in.ReadVector(vector_precision);
            if (!in.HasError()) actor->SetActorLocation(loc);
        }
        if (rot_dirty) {
            const FRotator rot = in.ReadRotator();
            if (!in.HasError()) actor->SetActorRotation(rot);
        }
        if (scale_dirty) {
            const FVector scl = in.ReadVector(vector_precision);
            if (!in.HasError()) actor->SetActorScale3D(scl);
        }
        if (in.HasError()) return false;
    }

    const uint32_t prop_count = in.ReadBits(16);
    if (in.HasError()) return false;

    std::vector<bool> prop_dirty(prop_count, false);
    for (uint32_t i = 0; i < prop_count; ++i) {
        prop_dirty[i] = in.ReadBit();
    }
    if (in.HasError()) return false;

    const std::vector<const FProperty*> all_props = CollectReflectedProperties(actor->GetClass());
    std::vector<const FProperty*> rep_props;
    rep_props.reserve(all_props.size());
    for (const FProperty* p : all_props) {
        if (p && IsPropertyReplicable(*p)) {
            rep_props.push_back(p);
        }
    }

    if (prop_count > rep_props.size()) {
        return false;
    }

    for (uint32_t i = 0; i < prop_count; ++i) {
        if (prop_dirty[i]) {
            ReadPropertyValue(actor, *rep_props[i], in, vector_precision, &RemoteToLocalActorMap_);
            if (in.HasError()) return false;
        }
    }

    return !in.HasError();
}

bool UVioNetDriver::SendActorDelta(const AActor* actor, double vector_precision) {
    FNetBitWriter delta_writer;
    if (!ReplicateActorDelta(actor, delta_writer, vector_precision)) {
        return false;
    }

    FNetBitWriter pkt_writer;
    pkt_writer.WriteBits(kPacketTypeActorDelta, 8);
    pkt_writer.WriteDouble(vector_precision);
    const size_t delta_bits = delta_writer.GetNumBits();
    const std::vector<uint8_t> delta_bytes = delta_writer.TakeBuffer();
    pkt_writer.WriteUInt32(static_cast<uint32_t>(delta_bits));
    pkt_writer.WriteUInt32(static_cast<uint32_t>(delta_bytes.size()));
    if (!delta_bytes.empty()) {
        pkt_writer.WriteBytes(delta_bytes.data(), delta_bytes.size());
    }

    FVioNetPacket pkt;
    pkt.sequence = ++LocalSequence_;
    pkt.ack = RemoteAck_;
    pkt.ack_bits = RemoteAckBits_;
    pkt.data = pkt_writer.TakeBuffer();
    TransmitPacket(pkt);
    return true;
}

bool UVioNetDriver::BroadcastActorDelta(const AActor* actor, double vector_precision) {
    if (!actor) return false;
    if (!bMultiClientServer_) {
        return SendActorDelta(actor, vector_precision);
    }

    bool any_sent = false;
    const std::vector<ooo::Uuid7> client_ids = GetConnectedClientIds();
    for (const ooo::Uuid7& cid : client_ids) {
        auto it = Clients_.find(cid);
        if (it == Clients_.end()) continue;
        FClientPeer& peer = it->second;

        FNetBitWriter delta_writer;
        if (!ReplicateActorDeltaInto(actor, delta_writer, vector_precision, peer.baselines)) {
            continue;
        }

        FNetBitWriter pkt_writer;
        pkt_writer.WriteBits(kPacketTypeActorDelta, 8);
        pkt_writer.WriteDouble(vector_precision);
        const size_t delta_bits = delta_writer.GetNumBits();
        const std::vector<uint8_t> delta_bytes = delta_writer.TakeBuffer();
        pkt_writer.WriteUInt32(static_cast<uint32_t>(delta_bits));
        pkt_writer.WriteUInt32(static_cast<uint32_t>(delta_bytes.size()));
        if (!delta_bytes.empty()) {
            pkt_writer.WriteBytes(delta_bytes.data(), delta_bytes.size());
        }

        FVioNetPacket pkt;
        pkt.sequence = ++peer.local_sequence;
        pkt.ack = peer.remote_ack;
        pkt.ack_bits = peer.remote_ack_bits;
        pkt.data = pkt_writer.TakeBuffer();
        TransmitPacketToClient(cid, pkt);
        any_sent = true;
    }
    return any_sent;
}

static UStaticMesh* BuildNetReplicatedBoxMesh(const FVector& half_ext) {
    UStaticMesh* mesh = NewObject<UStaticMesh>();
    FStaticMeshLODResources lod;
    const float hx = static_cast<float>(std::max(1.0, half_ext.X));
    const float hy = static_cast<float>(std::max(1.0, half_ext.Y));
    const float hz = static_cast<float>(std::max(1.0, half_ext.Z));
    struct Face { float n[3]; float p[4][3]; };
    const Face faces[6] = {
        {{0,0,1},  {{-hx,-hy,hz},{hx,-hy,hz},{hx,hy,hz},{-hx,hy,hz}}},
        {{0,0,-1}, {{-hx,hy,-hz},{hx,hy,-hz},{hx,-hy,-hz},{-hx,-hy,-hz}}},
        {{1,0,0},  {{hx,-hy,-hz},{hx,hy,-hz},{hx,hy,hz},{hx,-hy,hz}}},
        {{-1,0,0}, {{-hx,hy,-hz},{-hx,-hy,-hz},{-hx,-hy,hz},{-hx,hy,hz}}},
        {{0,1,0},  {{hx,hy,-hz},{-hx,hy,-hz},{-hx,hy,hz},{hx,hy,hz}}},
        {{0,-1,0}, {{-hx,-hy,-hz},{hx,-hy,-hz},{hx,-hy,hz},{-hx,-hy,hz}}}
    };
    const FVector2f uvs[4] = {{0.f,0.f},{1.f,0.f},{1.f,1.f},{0.f,1.f}};
    for (int f = 0; f < 6; ++f) {
        uint32 base = static_cast<uint32>(lod.Positions.Num());
        for (int c = 0; c < 4; ++c) {
            lod.Positions.Add(FVector3f(faces[f].p[c][0], faces[f].p[c][1], faces[f].p[c][2]));
            lod.Normals.Add(FVector3f(faces[f].n[0], faces[f].n[1], faces[f].n[2]));
            lod.UVs.Add(uvs[c]);
        }
        lod.Indices.Add(base + 0); lod.Indices.Add(base + 1); lod.Indices.Add(base + 2);
        lod.Indices.Add(base + 0); lod.Indices.Add(base + 2); lod.Indices.Add(base + 3);
    }
    lod.CachedVertexCount = static_cast<uint32>(lod.Positions.Num());
    lod.CachedIndexCount = static_cast<uint32>(lod.Indices.Num());
    mesh->RenderData->LODResources.Add(std::move(lod));
    mesh->RenderData->Bounds = FBox(FVector(-hx, -hy, -hz), FVector(hx, hy, hz));
    return mesh;
}

static std::vector<uint8_t> BuildActorSpawnPacketData(const AActor* actor,
                                                      double vector_precision,
                                                      const std::vector<uint8_t>& init_delta_bytes,
                                                      size_t init_delta_bits) {
    FNetBitWriter w;
    w.WriteBits(kPacketTypeActorSpawn, 8);
    w.WriteUuid(ooo::Uuid7::New()); // packet dedup ID
    w.WriteUuid(actor->ObjectId);
    const std::string cls_path = (actor->GetClass() && !actor->GetClass()->ScriptPath.IsEmpty())
        ? actor->GetClass()->ScriptPath.Std()
        : std::string("/Script/Engine.Actor");
    w.WriteString(cls_path);
    w.WriteDouble(vector_precision);
    w.WriteVector(actor->GetActorLocation(), vector_precision);
    w.WriteRotator(actor->GetActorRotation());
    w.WriteVector(actor->GetActorTransform().GetScale3D(), vector_precision);
    w.WriteUuid(actor->Owner ? actor->Owner->ObjectId : ooo::Uuid7::Nil());

    // Subobject (OwnedComponents) NetGUID mapping table
    std::vector<std::pair<std::string, ooo::Uuid7>> subobjs;
    subobjs.reserve(static_cast<size_t>(actor->OwnedComponents.Num()));
    const UStaticMeshComponent* vis_smc = nullptr;
    for (UActorComponent* c : actor->OwnedComponents) {
        if (c && !c->IsGarbage() && c->ObjectId.IsValid()) {
            subobjs.emplace_back(c->GetName().Std(), c->ObjectId);
            if (!vis_smc) {
                if (auto* smc = Cast<UStaticMeshComponent>(c)) {
                    if (smc->IsVisible() && smc->GetStaticMesh()) vis_smc = smc;
                }
            }
        }
    }
    const uint32_t sub_cnt = static_cast<uint32_t>(std::min<size_t>(subobjs.size(), 255u));
    w.WriteBits(sub_cnt, 16);
    for (uint32_t i = 0; i < sub_cnt; ++i) {
        w.WriteString(subobjs[i].first);
        w.WriteUuid(subobjs[i].second);
    }

    // Visual static-mesh descriptor so dynamically spawned props render visibly on clients
    w.WriteBit(vis_smc != nullptr);
    if (vis_smc) {
        UStaticMesh* sm = vis_smc->GetStaticMesh();
        std::string mesh_path;
        if (sm && !sm->GetName().IsEmpty()) {
            std::string nm = sm->GetName().Std();
            if (!nm.empty() && nm[0] == '/') mesh_path = nm;
        }
        FVector half_ext(50.0, 50.0, 50.0);
        if (sm && sm->GetRenderData() && sm->GetRenderData()->Bounds.IsValid) {
            FVector ext = sm->GetRenderData()->Bounds.GetExtent();
            if (ext.SizeSquared() > 1.0) half_ext = ext;
        }
        FLinearColor base_col(0.8f, 0.8f, 0.8f, 1.0f);
        if (UMaterialInterface* m0 = vis_smc->GetMaterial(0)) {
            base_col = m0->GetEffectiveBaseColorTint();
        }
        w.WriteString(mesh_path);
        w.WriteVector(half_ext, vector_precision);
        w.WriteFloat(base_col.R);
        w.WriteFloat(base_col.G);
        w.WriteFloat(base_col.B);
        w.WriteFloat(base_col.A);
        w.WriteVector(vis_smc->GetRelativeScale3D(), vector_precision);
    }

    w.WriteUInt32(static_cast<uint32_t>(init_delta_bits));
    w.WriteUInt32(static_cast<uint32_t>(init_delta_bytes.size()));
    if (!init_delta_bytes.empty()) {
        w.WriteBytes(init_delta_bytes.data(), init_delta_bytes.size());
    }
    return w.TakeBuffer();
}

bool UVioNetDriver::SendActorSpawn(const AActor* actor, double vector_precision) {
    if (!actor || actor->IsGarbage()) return false;
    FNetBitWriter delta_w;
    ClearBaseline(actor->ObjectId);
    ReplicateActorDelta(actor, delta_w, vector_precision);
    const size_t dbits = delta_w.GetNumBits();
    const std::vector<uint8_t> dbytes = delta_w.TakeBuffer();

    FVioNetPacket pkt;
    pkt.sequence = ++LocalSequence_;
    pkt.ack = RemoteAck_;
    pkt.ack_bits = RemoteAckBits_;
    pkt.data = BuildActorSpawnPacketData(actor, vector_precision, dbytes, dbits);
    PendingReliable_[pkt.sequence] = FPendingReliable{pkt, SimTimeSeconds_};
    TransmitPacket(pkt);
    SyncedReplicatedActorIds_.insert(actor->ObjectId);
    return true;
}

bool UVioNetDriver::BroadcastActorSpawn(const AActor* actor, double vector_precision) {
    if (!actor || actor->IsGarbage()) return false;
    if (!bMultiClientServer_) return SendActorSpawn(actor, vector_precision);
    bool any = false;
    const std::vector<ooo::Uuid7> client_ids = GetConnectedClientIds();
    for (const ooo::Uuid7& cid : client_ids) {
        auto it = Clients_.find(cid);
        if (it == Clients_.end()) continue;
        FClientPeer& peer = it->second;
        peer.baselines.erase(actor->ObjectId);
        FNetBitWriter delta_w;
        ReplicateActorDeltaInto(actor, delta_w, vector_precision, peer.baselines);
        const size_t dbits = delta_w.GetNumBits();
        const std::vector<uint8_t> dbytes = delta_w.TakeBuffer();

        FVioNetPacket pkt;
        pkt.sequence = ++peer.local_sequence;
        pkt.ack = peer.remote_ack;
        pkt.ack_bits = peer.remote_ack_bits;
        pkt.data = BuildActorSpawnPacketData(actor, vector_precision, dbytes, dbits);
        peer.pending_reliable[pkt.sequence] = FPendingReliable{pkt, SimTimeSeconds_};
        TransmitPacketToClient(cid, pkt);
        any = true;
    }
    if (any) SyncedReplicatedActorIds_.insert(actor->ObjectId);
    return any;
}

bool UVioNetDriver::SendActorDestroy(const ooo::Uuid7& net_actor_id) {
    if (!net_actor_id.IsValid()) return false;
    FNetBitWriter w;
    w.WriteBits(kPacketTypeActorDestroy, 8);
    w.WriteUuid(ooo::Uuid7::New());
    w.WriteUuid(net_actor_id);

    FVioNetPacket pkt;
    pkt.sequence = ++LocalSequence_;
    pkt.ack = RemoteAck_;
    pkt.ack_bits = RemoteAckBits_;
    pkt.data = w.TakeBuffer();
    PendingReliable_[pkt.sequence] = FPendingReliable{pkt, SimTimeSeconds_};
    TransmitPacket(pkt);
    ClearBaseline(net_actor_id);
    SyncedReplicatedActorIds_.erase(net_actor_id);
    return true;
}

bool UVioNetDriver::BroadcastActorDestroy(const ooo::Uuid7& net_actor_id) {
    if (!net_actor_id.IsValid()) return false;
    if (!bMultiClientServer_) return SendActorDestroy(net_actor_id);
    bool any = false;
    const std::vector<ooo::Uuid7> client_ids = GetConnectedClientIds();
    for (const ooo::Uuid7& cid : client_ids) {
        auto it = Clients_.find(cid);
        if (it == Clients_.end()) continue;
        FClientPeer& peer = it->second;
        FNetBitWriter w;
        w.WriteBits(kPacketTypeActorDestroy, 8);
        w.WriteUuid(ooo::Uuid7::New());
        w.WriteUuid(net_actor_id);

        FVioNetPacket pkt;
        pkt.sequence = ++peer.local_sequence;
        pkt.ack = peer.remote_ack;
        pkt.ack_bits = peer.remote_ack_bits;
        pkt.data = w.TakeBuffer();
        peer.pending_reliable[pkt.sequence] = FPendingReliable{pkt, SimTimeSeconds_};
        TransmitPacketToClient(cid, pkt);
        peer.baselines.erase(net_actor_id);
        any = true;
    }
    SyncedReplicatedActorIds_.erase(net_actor_id);
    return any;
}

void UVioNetDriver::SetActorNetDormancy(const ooo::Uuid7& actor_id, bool dormant) {
    if (!actor_id.IsValid()) return;
    if (dormant) {
        DormantActorIds_.insert(actor_id);
        FlushDormancyActorIds_.erase(actor_id);
    } else {
        DormantActorIds_.erase(actor_id);
        FlushDormancyActorIds_.erase(actor_id);
    }
}

bool UVioNetDriver::IsActorNetDormant(const ooo::Uuid7& actor_id) const {
    return DormantActorIds_.find(actor_id) != DormantActorIds_.end();
}

void UVioNetDriver::FlushActorDormancy(const ooo::Uuid7& actor_id) {
    if (!actor_id.IsValid()) return;
    FlushDormancyActorIds_.insert(actor_id);
}

void UVioNetDriver::SetActorNetUpdateFrequency(const ooo::Uuid7& actor_id, float hz) {
    if (!actor_id.IsValid()) return;
    if (hz <= 0.0f) ActorUpdateFreqHz_.erase(actor_id);
    else ActorUpdateFreqHz_[actor_id] = hz;
}

float UVioNetDriver::GetActorNetUpdateFrequency(const ooo::Uuid7& actor_id) const {
    auto it = ActorUpdateFreqHz_.find(actor_id);
    return (it != ActorUpdateFreqHz_.end()) ? it->second : 0.0f;
}

size_t UVioNetDriver::SyncWorldReplicatedActors(UWorld* world, double vector_precision) {
    if (!world) return 0u;
    size_t ops = 0u;
    std::unordered_set<ooo::Uuid7> current_rep;
    for (AActor* a : world->Actors) {
        if (!a || a->IsGarbage() || a->bActorBeingDestroyed || !a->bReplicates) continue;
        current_rep.insert(a->ObjectId);
        if (SyncedReplicatedActorIds_.find(a->ObjectId) == SyncedReplicatedActorIds_.end()) {
            if (bMultiClientServer_ ? BroadcastActorSpawn(a, vector_precision) : SendActorSpawn(a, vector_precision)) {
                ActorLastSyncTime_[a->ObjectId] = SimTimeSeconds_;
                ++ops;
            }
        } else {
            const bool is_dormant = (DormantActorIds_.find(a->ObjectId) != DormantActorIds_.end());
            const bool is_flushed = (FlushDormancyActorIds_.erase(a->ObjectId) > 0u);
            if (is_dormant && !is_flushed) continue;
            if (auto fit = ActorUpdateFreqHz_.find(a->ObjectId); fit != ActorUpdateFreqHz_.end() && fit->second > 0.0f && !is_flushed) {
                const double min_interval = 1.0 / static_cast<double>(fit->second);
                auto lit = ActorLastSyncTime_.find(a->ObjectId);
                if (lit != ActorLastSyncTime_.end() && (SimTimeSeconds_ - lit->second) + 1e-6 < min_interval) {
                    continue;
                }
            }
            if (bMultiClientServer_ ? BroadcastActorDelta(a, vector_precision) : SendActorDelta(a, vector_precision)) {
                ActorLastSyncTime_[a->ObjectId] = SimTimeSeconds_;
                ++ops;
            }
        }
    }
    std::vector<ooo::Uuid7> removed;
    for (const auto& prev_id : SyncedReplicatedActorIds_) {
        if (current_rep.find(prev_id) == current_rep.end()) {
            removed.push_back(prev_id);
        }
    }
    for (const auto& rid : removed) {
        if (bMultiClientServer_ ? BroadcastActorDestroy(rid) : SendActorDestroy(rid)) {
            ++ops;
        }
    }
    return ops;
}

ooo::Uuid7 UVioNetDriver::SendRpc(const ooo::Uuid7& target_id,
                                     const std::string& fn_name,
                                     const std::vector<uint8_t>& payload,
                                     bool reliable) {
    const ooo::Uuid7 rpc_id = ooo::Uuid7::New();
    const uint32_t rpc_seq = ++RpcSequence_;

    FNetBitWriter w;
    w.WriteBits(kPacketTypeRpc, 8);
    w.WriteUuid(rpc_id);
    w.WriteUuid(target_id);
    w.WriteString(fn_name);
    w.WriteBit(reliable);
    w.WriteUInt32(rpc_seq);
    const uint32_t plen = static_cast<uint32_t>(std::min<size_t>(payload.size(), kMaxPayloadBytes));
    w.WriteUInt32(plen);
    if (plen > 0) {
        w.WriteBytes(payload.data(), plen);
    }

    FVioNetPacket pkt;
    pkt.sequence = ++LocalSequence_;
    pkt.ack = RemoteAck_;
    pkt.ack_bits = RemoteAckBits_;
    pkt.data = w.TakeBuffer();

    if (reliable) {
        PendingReliable_[pkt.sequence] = FPendingReliable{pkt, SimTimeSeconds_};
    }

    TransmitPacket(pkt);
    return rpc_id;
}

ooo::Uuid7 UVioNetDriver::SendRpcToClient(const ooo::Uuid7& client_id,
                                             const ooo::Uuid7& target_id,
                                             const std::string& fn_name,
                                             const std::vector<uint8_t>& payload,
                                             bool reliable) {
    auto it = Clients_.find(client_id);
    if (it == Clients_.end()) {
        return ooo::Uuid7::Nil();
    }
    FClientPeer& peer = it->second;

    const ooo::Uuid7 rpc_id = ooo::Uuid7::New();
    const uint32_t rpc_seq = ++peer.rpc_sequence;

    FNetBitWriter w;
    w.WriteBits(kPacketTypeRpc, 8);
    w.WriteUuid(rpc_id);
    w.WriteUuid(target_id);
    w.WriteString(fn_name);
    w.WriteBit(reliable);
    w.WriteUInt32(rpc_seq);
    const uint32_t plen = static_cast<uint32_t>(std::min<size_t>(payload.size(), kMaxPayloadBytes));
    w.WriteUInt32(plen);
    if (plen > 0) {
        w.WriteBytes(payload.data(), plen);
    }

    FVioNetPacket pkt;
    pkt.sequence = ++peer.local_sequence;
    pkt.ack = peer.remote_ack;
    pkt.ack_bits = peer.remote_ack_bits;
    pkt.data = w.TakeBuffer();

    if (reliable) {
        peer.pending_reliable[pkt.sequence] = FPendingReliable{pkt, SimTimeSeconds_};
    }

    TransmitPacketToClient(client_id, pkt);
    return rpc_id;
}

size_t UVioNetDriver::GetPendingReliableCount() const {
    size_t total = PendingReliable_.size();
    for (const auto& kv : Clients_) {
        total += kv.second.pending_reliable.size();
    }
    return total;
}

size_t UVioNetDriver::PollIncoming(std::vector<FVioRpcMessage>& out_rpcs, UWorld* apply_world) {
    DrainUdpSocket();

    size_t received_rpcs = 0;
    bool need_ack = false;
    std::unordered_set<ooo::Uuid7> clients_needing_ack;

    while (!IncomingQueue_.empty()) {
        FVioNetPacket pkt = std::move(IncomingQueue_.front());
        IncomingQueue_.pop_front();
        ++RxPacketCount_;

        FClientPeer* peer = nullptr;
        if (bMultiClientServer_ && pkt.source_client_id.IsValid()) {
            auto pit = Clients_.find(pkt.source_client_id);
            if (pit != Clients_.end()) {
                peer = &pit->second;
            }
        }

        if (peer) {
            RecordReceivedSequence(pkt.sequence, peer->remote_ack, peer->remote_ack_bits);
            if (pkt.ack > 0 && !peer->pending_reliable.empty()) {
                for (auto it = peer->pending_reliable.begin(); it != peer->pending_reliable.end(); ) {
                    if (IsSequenceAcked(it->first, pkt.ack, pkt.ack_bits)) {
                        it = peer->pending_reliable.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
        } else {
            RecordReceivedSequence(pkt.sequence, RemoteAck_, RemoteAckBits_);
            if (pkt.ack > 0 && !PendingReliable_.empty()) {
                for (auto it = PendingReliable_.begin(); it != PendingReliable_.end(); ) {
                    if (IsSequenceAcked(it->first, pkt.ack, pkt.ack_bits)) {
                        it = PendingReliable_.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
        }

        if (pkt.data.empty()) continue;

        FNetBitReader r(pkt.data);
        const uint32_t pkt_type = r.ReadBits(8);
        if (r.HasError()) continue;

        if (pkt_type == kPacketTypeAckOnly) {
            continue;
        }

        if (pkt_type == kPacketTypeRpc) {
            FVioRpcMessage msg;
            msg.rpc_id = r.ReadUuid();
            msg.target_object_id = r.ReadUuid();
            msg.function_name = r.ReadString();
            msg.reliable = r.ReadBit();
            msg.seq = r.ReadUInt32();
            msg.sender_client_id = peer ? peer->client_id : ooo::Uuid7::Nil();
            msg.source_host = pkt.source_host;
            msg.source_port = pkt.source_port;
            const uint32_t plen = r.ReadUInt32();
            if (r.HasError() || plen > kMaxPayloadBytes || r.GetBitsLeft() < static_cast<size_t>(plen) * 8u) {
                continue;
            }
            msg.payload.resize(plen);
            if (plen > 0) {
                r.ReadBytes(msg.payload.data(), plen);
            }
            if (r.HasError()) continue;

            if (msg.reliable) {
                if (peer) {
                    clients_needing_ack.insert(peer->client_id);
                    if (!peer->received_reliable_rpc_ids.insert(msg.rpc_id).second) {
                        continue;
                    }
                } else {
                    need_ack = true;
                    if (!ReceivedReliableRpcIds_.insert(msg.rpc_id).second) {
                        continue;
                    }
                }
            }

            if (apply_world) {
                UObject* target = ooo::ObjectRegistry::Get().FindObjectById(msg.target_object_id);
                if (target && !target->IsGarbage()) {
                    if (UFunction* fn = target->GetClass()->FindFunctionByName(FName(msg.function_name.c_str()))) {
                        if (fn->NativeFunc) {
                            fn->NativeFunc(target, msg.payload.empty() ? nullptr : msg.payload.data());
                        }
                    }
                }
            }

            out_rpcs.push_back(std::move(msg));
            ++received_rpcs;
        } else if (pkt_type == kPacketTypeActorDelta) {
            const double vec_prec = r.ReadDouble();
            const uint32_t delta_bits = r.ReadUInt32();
            const uint32_t delta_len = r.ReadUInt32();
            if (r.HasError() || delta_len > kMaxPayloadBytes || r.GetBitsLeft() < static_cast<size_t>(delta_len) * 8u) {
                continue;
            }
            std::vector<uint8_t> delta_buf(delta_len);
            if (delta_len > 0) {
                r.ReadBytes(delta_buf.data(), delta_len);
            }
            if (r.HasError() || !apply_world) continue;

            FNetBitReader peek_reader(delta_buf, delta_bits);
            const ooo::Uuid7 target_actor_id = peek_reader.ReadUuid();
            ooo::Uuid7 lookup_actor_id = target_actor_id;
            if (auto mit = RemoteToLocalActorMap_.find(target_actor_id); mit != RemoteToLocalActorMap_.end()) {
                lookup_actor_id = mit->second;
            }
            AActor* target_actor = nullptr;
            if (!peek_reader.HasError()) {
                for (AActor* candidate : apply_world->Actors) {
                    if (candidate && !candidate->IsGarbage() && candidate->ObjectId == lookup_actor_id) {
                        target_actor = candidate;
                        break;
                    }
                }
                if (!target_actor && target_actor_id.IsValid()) {
                    // Auto-spawn a replicated proxy actor with the server's exact UUIDv7
                    target_actor = apply_world->SpawnActor<AActor>(FVector::ZeroVector, FRotator::ZeroRotator);
                    if (target_actor) {
                        if (!target_actor->RootComponent) {
                            auto* root_sc = NewObject<USceneComponent>(target_actor, TEXT("NetProxyRoot"));
                            target_actor->SetRootComponent(root_sc);
                            root_sc->RegisterComponent();
                        }
                        SetActorReplicationId(target_actor, target_actor_id);
                    }
                }
            }

            FNetBitReader delta_reader(delta_buf, delta_bits);
            ApplyActorDelta(target_actor, delta_reader, vec_prec);
        } else if (pkt_type == kPacketTypeActorSpawn) {
            const ooo::Uuid7 pkt_id = r.ReadUuid();
            const ooo::Uuid7 remote_actor_id = r.ReadUuid();
            const std::string cls_path = r.ReadString();
            const double vec_prec = r.ReadDouble();
            const FVector loc = r.ReadVector(vec_prec);
            const FRotator rot = r.ReadRotator();
            const FVector scl = r.ReadVector(vec_prec);
            const ooo::Uuid7 owner_remote_id = r.ReadUuid();
            const uint32_t sub_cnt = r.ReadBits(16);
            std::vector<std::pair<std::string, ooo::Uuid7>> subobjs;
            if (!r.HasError() && sub_cnt <= 256u) {
                subobjs.reserve(sub_cnt);
                for (uint32_t si = 0; si < sub_cnt; ++si) {
                    std::string sname = r.ReadString();
                    ooo::Uuid7 sid = r.ReadUuid();
                    subobjs.emplace_back(std::move(sname), sid);
                }
            }
            const bool has_vis_mesh = r.ReadBit();
            std::string vis_mesh_path;
            FVector vis_half_ext(50.0, 50.0, 50.0);
            FLinearColor vis_color(0.8f, 0.8f, 0.8f, 1.0f);
            FVector vis_rel_scale = FVector::OneVector;
            if (has_vis_mesh && !r.HasError()) {
                vis_mesh_path = r.ReadString();
                vis_half_ext = r.ReadVector(vec_prec);
                vis_color.R = r.ReadFloat();
                vis_color.G = r.ReadFloat();
                vis_color.B = r.ReadFloat();
                vis_color.A = r.ReadFloat();
                vis_rel_scale = r.ReadVector(vec_prec);
            }
            const uint32_t delta_bits = r.ReadUInt32();
            const uint32_t delta_len = r.ReadUInt32();
            if (r.HasError() || delta_len > kMaxPayloadBytes || r.GetBitsLeft() < static_cast<size_t>(delta_len) * 8u) {
                continue;
            }
            std::vector<uint8_t> delta_buf(delta_len);
            if (delta_len > 0) r.ReadBytes(delta_buf.data(), delta_len);
            if (r.HasError()) continue;

            if (peer) clients_needing_ack.insert(peer->client_id);
            else need_ack = true;
            if (!ReceivedSpawnPacketIds_.insert(pkt_id).second) continue;
            if (!apply_world || !remote_actor_id.IsValid()) continue;

            AActor* local_actor = nullptr;
            if (auto mit = RemoteToLocalActorMap_.find(remote_actor_id); mit != RemoteToLocalActorMap_.end()) {
                local_actor = Cast<AActor>(ooo::ObjectRegistry::Get().FindObjectById(mit->second));
            }
            if (!local_actor) {
                UClass* cls = ooo::ClassRegistry::Get().FindClassByPath(cls_path);
                if (!cls) cls = ooo::ResolveAssetClass(cls_path);
                if (!cls) cls = AActor::StaticClass();
                local_actor = apply_world->SpawnActorByClass(cls);
                if (!local_actor) local_actor = apply_world->SpawnActor<AActor>(loc, rot);
                if (local_actor) {
                    if (!local_actor->RootComponent) {
                        auto* root_sc = NewObject<USceneComponent>(local_actor, TEXT("NetSpawnRoot"));
                        local_actor->SetRootComponent(root_sc);
                        root_sc->RegisterComponent();
                    }
                    if (has_vis_mesh) {
                        bool already_has_mesh = false;
                        for (UActorComponent* c : local_actor->OwnedComponents) {
                            if (auto* smc = Cast<UStaticMeshComponent>(c)) {
                                if (smc->GetStaticMesh()) { already_has_mesh = true; break; }
                            }
                        }
                        if (!already_has_mesh) {
                            auto* smc = NewObject<UStaticMeshComponent>(local_actor, TEXT("NetReplicatedMesh"));
                            UStaticMesh* loaded_sm = nullptr;
                            if (!vis_mesh_path.empty()) {
                                loaded_sm = LoadObject<UStaticMesh>(nullptr, vis_mesh_path.c_str());
                            }
                            if (!loaded_sm) loaded_sm = BuildNetReplicatedBoxMesh(vis_half_ext);
                            smc->SetStaticMesh(loaded_sm);
                            auto* mid = UMaterialInstanceDynamic::Create(nullptr, smc);
                            mid->SetVectorParameterValue(FName(TEXT("BaseColor")), vis_color);
                            mid->SetScalarParameterValue(FName(TEXT("Roughness")), 0.35f);
                            smc->SetMaterial(0, mid);
                            smc->SetupAttachment(local_actor->RootComponent);
                            smc->SetRelativeScale3D(vis_rel_scale);
                            local_actor->OwnedComponents.Add(smc);
                            smc->OwnerPrivate = local_actor;
                            smc->RegisterComponent();
                        }
                    }
                    local_actor->LocalRole = ROLE_SimulatedProxy;
                    local_actor->RemoteRole = ROLE_Authority;
                    local_actor->SetActorLocationAndRotation(loc, rot);
                    local_actor->SetActorScale3D(scl);
                    if (owner_remote_id.IsValid()) {
                        ooo::Uuid7 local_owner_id = ResolveLocalActorId(owner_remote_id);
                        if (auto* owner_act = Cast<AActor>(ooo::ObjectRegistry::Get().FindObjectById(local_owner_id))) {
                            local_actor->SetOwner(owner_act);
                        }
                    }
                    RemoteToLocalActorMap_[remote_actor_id] = local_actor->ObjectId;
                    for (const auto& [sname, sid] : subobjs) {
                        for (UActorComponent* c : local_actor->OwnedComponents) {
                            if (c && c->GetName().Std() == sname) {
                                RemoteToLocalActorMap_[sid] = c->ObjectId;
                                break;
                            }
                        }
                    }
                    ++DynamicSpawnedActorCount_;
                }
            }
            if (local_actor && !delta_buf.empty()) {
                FNetBitReader dr(delta_buf, delta_bits);
                ApplyActorDelta(local_actor, dr, vec_prec);
            }
        } else if (pkt_type == kPacketTypeActorDestroy) {
            const ooo::Uuid7 pkt_id = r.ReadUuid();
            const ooo::Uuid7 remote_actor_id = r.ReadUuid();
            if (r.HasError()) continue;

            if (peer) clients_needing_ack.insert(peer->client_id);
            else need_ack = true;
            if (!ReceivedDestroyPacketIds_.insert(pkt_id).second) continue;
            if (!apply_world || !remote_actor_id.IsValid()) continue;

            ooo::Uuid7 local_id = ResolveLocalActorId(remote_actor_id);
            if (AActor* target = Cast<AActor>(ooo::ObjectRegistry::Get().FindObjectById(local_id))) {
                for (UActorComponent* c : target->OwnedComponents) {
                    if (!c) continue;
                    for (auto it = RemoteToLocalActorMap_.begin(); it != RemoteToLocalActorMap_.end();) {
                        if (it->second == c->ObjectId) it = RemoteToLocalActorMap_.erase(it);
                        else ++it;
                    }
                }
                target->Destroy();
                ++DynamicDestroyedActorCount_;
            }
            RemoteToLocalActorMap_.erase(remote_actor_id);
            ClearBaseline(remote_actor_id);
        }
    }

    if (need_ack) {
        SendAckPacket();
    }
    for (const ooo::Uuid7& cid : clients_needing_ack) {
        SendAckPacketToClient(cid);
    }

    return received_rpcs;
}

void UVioNetDriver::RetransmitUnackedReliable() {
    for (auto& kv : PendingReliable_) {
        kv.second.packet.ack = RemoteAck_;
        kv.second.packet.ack_bits = RemoteAckBits_;
        kv.second.last_sent_time = SimTimeSeconds_;
        TransmitPacket(kv.second.packet);
    }
    for (auto& ckv : Clients_) {
        FClientPeer& peer = ckv.second;
        for (auto& pkv : peer.pending_reliable) {
            pkv.second.packet.ack = peer.remote_ack;
            pkv.second.packet.ack_bits = peer.remote_ack_bits;
            pkv.second.last_sent_time = SimTimeSeconds_;
            TransmitPacketToClient(peer.client_id, pkv.second.packet);
        }
    }
}

void UVioNetDriver::TickNetwork(float dt_seconds) {
    if (dt_seconds > 0.0f) {
        SimTimeSeconds_ += static_cast<double>(dt_seconds);
    }

    // 1. Flush any delayed/jittered/reordered outbound packets whose delivery time has arrived
    if (!DelayedOutbound_.empty()) {
        std::vector<FDelayedOutbound> due;
        std::vector<FDelayedOutbound> remaining;
        remaining.reserve(DelayedOutbound_.size());
        for (auto& item : DelayedOutbound_) {
            if (item.deliver_at <= SimTimeSeconds_) {
                due.push_back(std::move(item));
            } else {
                remaining.push_back(std::move(item));
            }
        }
        DelayedOutbound_ = std::move(remaining);

        std::sort(due.begin(), due.end(), [](const FDelayedOutbound& a, const FDelayedOutbound& b) {
            return a.deliver_at < b.deliver_at;
        });
        for (const auto& item : due) {
            if (item.to_client) {
                TransmitPacketToClientImmediate(item.target_client_id, item.packet);
            } else {
                TransmitPacketImmediate(item.packet);
            }
        }
    }

    // 2. Retransmit unacked reliable packets that have exceeded the retransmit interval
    for (auto& kv : PendingReliable_) {
        if (SimTimeSeconds_ - kv.second.last_sent_time >= kRetransmitIntervalSeconds) {
            kv.second.packet.ack = RemoteAck_;
            kv.second.packet.ack_bits = RemoteAckBits_;
            kv.second.last_sent_time = SimTimeSeconds_;
            TransmitPacket(kv.second.packet);
        }
    }
    for (auto& ckv : Clients_) {
        FClientPeer& peer = ckv.second;
        for (auto& pkv : peer.pending_reliable) {
            if (SimTimeSeconds_ - pkv.second.last_sent_time >= kRetransmitIntervalSeconds) {
                pkv.second.packet.ack = peer.remote_ack;
                pkv.second.packet.ack_bits = peer.remote_ack_bits;
                pkv.second.last_sent_time = SimTimeSeconds_;
                TransmitPacketToClient(peer.client_id, pkv.second.packet);
            }
        }
    }
}

uint64_t UVioNetDriver::NextRngU64() {
    uint64_t x = RngState_;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    RngState_ = x;
    return x * 0x2545F4914F6CDD1DULL;
}

float UVioNetDriver::NextRngUnitFloat() {
    const uint64_t r = NextRngU64() >> 40; // 24 bits of mantissa
    return static_cast<float>(r) / static_cast<float>(1u << 24);
}

bool UVioNetDriver::ShouldDropOrDelay(double& out_delay_seconds) {
    out_delay_seconds = 0.0;
    if (ImpairmentConfig_.packet_loss_rate > 0.0f) {
        if (NextRngUnitFloat() < ImpairmentConfig_.packet_loss_rate) {
            ++DroppedPacketCount_;
            return true; // drop
        }
    }
    if (ImpairmentConfig_.base_latency_ms > 0.0f) {
        out_delay_seconds += static_cast<double>(ImpairmentConfig_.base_latency_ms) * 0.001;
    }
    if (ImpairmentConfig_.jitter_ms > 0.0f) {
        out_delay_seconds += static_cast<double>(NextRngUnitFloat() * ImpairmentConfig_.jitter_ms) * 0.001;
    }
    if (ImpairmentConfig_.reorder_rate > 0.0f) {
        if (NextRngUnitFloat() < ImpairmentConfig_.reorder_rate) {
            const double extra_ms = std::max(15.0, static_cast<double>(ImpairmentConfig_.jitter_ms) * 1.5);
            out_delay_seconds += (extra_ms + static_cast<double>(NextRngUnitFloat()) * 20.0) * 0.001;
        }
    }
    return false;
}

bool UVioNetDriver::EncodeWireBytes(const FVioNetPacket& packet,
                                    VioNetCrypto* send_crypto,
                                    const std::array<uint8_t, kDriverSaltBytes>& tx_salt,
                                    bool has_tx_salt,
                                    std::vector<uint8_t>& out_wire) {
    FNetBitWriter plain;
    plain.WriteBits(kPacketMagic, 16);
    plain.WriteUInt32(packet.sequence);
    plain.WriteUInt32(packet.ack);
    plain.WriteUInt64(packet.ack_bits);
    plain.WriteUInt32(static_cast<uint32_t>(packet.data.size()));
    if (!packet.data.empty()) {
        plain.WriteBytes(packet.data.data(), packet.data.size());
    }

    if (!bEncryptionEnabled_) {
        if (UdpFd_ >= 0 && !bAllowInsecurePlaintextForDevelopment_) {
            return false;
        }
        out_wire = plain.TakeBuffer();
        return true;
    }

    if (!send_crypto || !has_tx_salt || IsAllZeroSalt(tx_salt)) return false;
    uint8_t outer_hdr[kDriverEncryptedHeaderBytes]{};
    outer_hdr[0] = static_cast<uint8_t>(kEncryptedMagicV3 & 0xFFu);
    outer_hdr[1] = static_cast<uint8_t>((kEncryptedMagicV3 >> 8u) & 0xFFu);
    outer_hdr[2] = kDriverProtocolVersion;
    outer_hdr[3] = static_cast<uint8_t>(send_crypto->GetDirection());
    std::memcpy(outer_hdr + 4, tx_salt.data(), kDriverSaltBytes);

    std::vector<uint8_t> encrypted;
    if (!send_crypto->EncryptPacket(plain.GetBuffer().data(),
                                    plain.GetBuffer().size(),
                                    encrypted,
                                    outer_hdr,
                                    sizeof(outer_hdr))) {
        return false;
    }

    out_wire.clear();
    out_wire.reserve(sizeof(outer_hdr) + encrypted.size());
    out_wire.insert(out_wire.end(), outer_hdr, outer_hdr + sizeof(outer_hdr));
    out_wire.insert(out_wire.end(), encrypted.begin(), encrypted.end());
    return true;
}

bool UVioNetDriver::DecodeWireBytes(const uint8_t* wire,
                                    size_t len,
                                    std::unique_ptr<VioNetCrypto>& io_recv_crypto,
                                    std::array<uint8_t, kDriverSaltBytes>& io_recv_salt,
                                    bool& io_has_recv_salt,
                                    FVioNetPacket& out_pkt,
                                    const ooo::Uuid7* self_peer_id) {
    if (!wire || len < 2u) return false;

    std::vector<uint8_t> decrypted;
    const uint8_t* plain_ptr = wire;
    size_t plain_len = len;

    if (!bEncryptionEnabled_ && UdpFd_ >= 0 && !bAllowInsecurePlaintextForDevelopment_) {
        ++DecryptionFailureCount_;
        return false;
    }

    if (bEncryptionEnabled_) {
        if (bMasterKeyLifetimeExhausted_ || len < kDriverEncryptedHeaderBytes + VioNetCrypto::kOverheadBytes) {
            ++DecryptionFailureCount_;
            return false;
        }
        const uint16_t magic = static_cast<uint16_t>(wire[0]) | (static_cast<uint16_t>(wire[1]) << 8u);
        const uint8_t proto_ver = wire[2];
        const uint8_t sender_dir = wire[3];
        std::array<uint8_t, kDriverSaltBytes> pkt_salt{};
        std::memcpy(pkt_salt.data(), wire + 4, kDriverSaltBytes);
        const EVioNetCryptoDirection expected_dir = EffectiveRecvDirForRole(TransportRole_, bMultiClientServer_);
        if (magic != kEncryptedMagicV3 ||
            proto_ver != kDriverProtocolVersion ||
            sender_dir != static_cast<uint8_t>(expected_dir) ||
            IsAllZeroSalt(pkt_salt)) {
            ++DecryptionFailureCount_;
            return false;
        }

        const uint8_t* cipher_ptr = wire + kDriverEncryptedHeaderBytes;
        const size_t cipher_len = len - kDriverEncryptedHeaderBytes;
        if (io_has_recv_salt && io_recv_crypto && pkt_salt == io_recv_salt) {
            if (!io_recv_crypto->DecryptAndVerifyPacket(cipher_ptr, cipher_len, decrypted, nullptr,
                                                        wire, kDriverEncryptedHeaderBytes)) {
                ++DecryptionFailureCount_;
                return false;
            }
        } else {
            // Permanently reject any previously retired salt across the full master-key lifetime
            // as well as any salt currently active on another peer (blocks cross-peer & post-removal replay).
            if (RetiredRecvSalts_.find(SaltToKey(pkt_salt)) != RetiredRecvSalts_.end() ||
                IsSaltActiveOnOtherEndpoint(pkt_salt, self_peer_id)) {
                ++DecryptionFailureCount_;
                return false;
            }
            auto candidate = CreateDirectionalDriverCrypto(EncryptionKey_, expected_dir, pkt_salt);
            if (!candidate->DecryptAndVerifyPacket(cipher_ptr, cipher_len, decrypted, nullptr,
                                                   wire, kDriverEncryptedHeaderBytes)) {
                ++DecryptionFailureCount_;
                return false;
            }
            // Commit newly authenticated peer salt only after AEAD verification succeeds,
            // and permanently retire the previous salt into unified driver-level history without eviction.
            if (io_has_recv_salt) {
                if (!TryRetireSalt(io_recv_salt, RetiredRecvSalts_)) {
                    ++DecryptionFailureCount_;
                    return false;
                }
            }
            io_recv_crypto = std::move(candidate);
            io_recv_salt = pkt_salt;
            io_has_recv_salt = true;
        }
        plain_ptr = decrypted.data();
        plain_len = decrypted.size();
    }

    FNetBitReader r(plain_ptr, plain_len);
    const uint32_t magic = r.ReadBits(16);
    if (r.HasError() || magic != kPacketMagic) return false;

    out_pkt.sequence = r.ReadUInt32();
    out_pkt.ack = r.ReadUInt32();
    out_pkt.ack_bits = r.ReadUInt64();
    const uint32_t dlen = r.ReadUInt32();
    if (r.HasError() || dlen > kMaxPayloadBytes || r.GetBitsLeft() < static_cast<size_t>(dlen) * 8u) {
        return false;
    }
    out_pkt.data.resize(dlen);
    if (dlen > 0) {
        r.ReadBytes(out_pkt.data.data(), dlen);
    }
    return !r.HasError();
}

void UVioNetDriver::EnqueueIncoming(FVioNetPacket&& packet) {
    IncomingQueue_.push_back(std::move(packet));
}

void UVioNetDriver::EnqueueIncomingWire(const uint8_t* wire, size_t len) {
    FVioNetPacket pkt;
    if (DecodeWireBytes(wire, len, RecvCrypto_, RecvSalt_, bHasRecvSalt_, pkt)) {
        IncomingQueue_.push_back(std::move(pkt));
    }
}

void UVioNetDriver::SendAckPacket() {
    FNetBitWriter w;
    w.WriteBits(kPacketTypeAckOnly, 8);

    FVioNetPacket pkt;
    pkt.sequence = 0; // Ack-only control packets do not consume sequence numbers
    pkt.ack = RemoteAck_;
    pkt.ack_bits = RemoteAckBits_;
    pkt.data = w.TakeBuffer();
    TransmitPacket(pkt);
}

void UVioNetDriver::SendAckPacketToClient(const ooo::Uuid7& client_id) {
    auto it = Clients_.find(client_id);
    if (it == Clients_.end()) return;

    FNetBitWriter w;
    w.WriteBits(kPacketTypeAckOnly, 8);

    FVioNetPacket pkt;
    pkt.sequence = 0;
    pkt.ack = it->second.remote_ack;
    pkt.ack_bits = it->second.remote_ack_bits;
    pkt.data = w.TakeBuffer();
    TransmitPacketToClient(client_id, pkt);
}

void UVioNetDriver::TransmitPacket(const FVioNetPacket& packet) {
    double delay_sec = 0.0;
    if (ShouldDropOrDelay(delay_sec)) {
        return;
    }
    if (delay_sec > 0.0) {
        FDelayedOutbound entry;
        entry.deliver_at = SimTimeSeconds_ + delay_sec;
        entry.to_client = false;
        entry.packet = packet;
        DelayedOutbound_.push_back(std::move(entry));
        return;
    }
    TransmitPacketImmediate(packet);
}

void UVioNetDriver::TransmitPacketToClient(const ooo::Uuid7& client_id, const FVioNetPacket& packet) {
    double delay_sec = 0.0;
    if (ShouldDropOrDelay(delay_sec)) {
        return;
    }
    if (delay_sec > 0.0) {
        FDelayedOutbound entry;
        entry.deliver_at = SimTimeSeconds_ + delay_sec;
        entry.to_client = true;
        entry.target_client_id = client_id;
        entry.packet = packet;
        DelayedOutbound_.push_back(std::move(entry));
        return;
    }
    TransmitPacketToClientImmediate(client_id, packet);
}

void UVioNetDriver::TransmitPacketImmediate(const FVioNetPacket& packet) {
    ++TxPacketCount_;
    if (LoopbackPeer_) {
        if (bEncryptionEnabled_ || LoopbackPeer_->bEncryptionEnabled_) {
            std::vector<uint8_t> wire;
            if (EncodeWireBytes(packet, SendCrypto_.get(), TxSalt_, bHasTxSalt_, wire)) {
                LoopbackPeer_->EnqueueIncomingWire(wire.data(), wire.size());
            }
        } else {
            FVioNetPacket copy = packet;
            LoopbackPeer_->EnqueueIncoming(std::move(copy));
        }
    }

    if (UdpFd_ >= 0 && bHasRemoteUdp_) {
        std::vector<uint8_t> wire;
        if (!EncodeWireBytes(packet, SendCrypto_.get(), TxSalt_, bHasTxSalt_, wire)) return;

        sockaddr_in dst{};
        dst.sin_family = AF_INET;
        dst.sin_addr.s_addr = RemoteIpv4Addr_;
        dst.sin_port = htons(RemoteUdpPort_);

        (void)::sendto(UdpFd_, reinterpret_cast<const char*>(wire.data()), static_cast<int>(wire.size()), 0,
                       reinterpret_cast<const sockaddr*>(&dst), sizeof(dst));
    }
}

void UVioNetDriver::TransmitPacketToClientImmediate(const ooo::Uuid7& client_id, const FVioNetPacket& packet) {
    if (UdpFd_ < 0) return;
    ++TxPacketCount_;
    auto it = Clients_.find(client_id);
    if (it == Clients_.end()) return;
    FClientPeer& peer = it->second;

    std::vector<uint8_t> wire;
    if (!EncodeWireBytes(packet, peer.send_crypto.get(), peer.tx_salt, peer.has_tx_salt, wire)) return;

    sockaddr_in dst{};
    dst.sin_family = AF_INET;
    dst.sin_addr.s_addr = peer.ipv4_addr;
    dst.sin_port = htons(peer.udp_port);

    (void)::sendto(UdpFd_, reinterpret_cast<const char*>(wire.data()), static_cast<int>(wire.size()), 0,
                   reinterpret_cast<const sockaddr*>(&dst), sizeof(dst));
}

void UVioNetDriver::DrainUdpSocket() {
    if (UdpFd_ < 0) return;

    std::vector<uint8_t> rx_buf(65536u);
    while (true) {
        sockaddr_in src{};
        vio_socklen_t src_len = sizeof(src);
        const vio_ssize_t n = ::recvfrom(UdpFd_, reinterpret_cast<char*>(rx_buf.data()),
                                         static_cast<int>(rx_buf.size()), 0,
                                         reinterpret_cast<sockaddr*>(&src), &src_len);
        if (n <= 0) {
#ifndef _WIN32
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                break;
            }
#endif
            break;
        }

        char src_ip_buf[INET_ADDRSTRLEN]{};
        const std::string src_host =
            (::inet_ntop(AF_INET, &src.sin_addr, src_ip_buf, sizeof(src_ip_buf)) != nullptr)
                ? std::string(src_ip_buf)
                : std::string();
        const uint16_t src_port = ntohs(src.sin_port);

        if (!bMultiClientServer_) {
            FVioNetPacket pkt;
            if (DecodeWireBytes(rx_buf.data(), static_cast<size_t>(n),
                                RecvCrypto_, RecvSalt_, bHasRecvSalt_, pkt)) {
                pkt.source_host = src_host;
                pkt.source_port = src_port;
                IncomingQueue_.push_back(std::move(pkt));
            }
            continue;
        }

        const FEndpointKey ep_key{src.sin_addr.s_addr, src_port};
        auto ep_it = EndpointToClientId_.find(ep_key);
        if (ep_it != EndpointToClientId_.end()) {
            auto peer_it = Clients_.find(ep_it->second);
            if (peer_it != Clients_.end()) {
                FVioNetPacket pkt;
                if (DecodeWireBytes(rx_buf.data(), static_cast<size_t>(n),
                                    peer_it->second.recv_crypto,
                                    peer_it->second.recv_salt,
                                    peer_it->second.has_recv_salt,
                                    pkt,
                                    &peer_it->first)) {
                    pkt.source_client_id = peer_it->first;
                    pkt.source_host = src_host;
                    pkt.source_port = src_port;
                    IncomingQueue_.push_back(std::move(pkt));
                }
            }
            continue;
        }

        // First datagram from a new remote UDP endpoint: enforce master-key rotation budget,
        // verify authenticity, and reject any retired or already-active salt before registering!
        if (bEncryptionEnabled_ && (bMasterKeyLifetimeExhausted_ || TxSaltRotationCount_ >= kMaxRetiredSalts)) {
            ++DecryptionFailureCount_;
            continue;
        }
        std::unique_ptr<VioNetCrypto> candidate_recv_crypto;
        std::array<uint8_t, kDriverSaltBytes> candidate_recv_salt{};
        bool candidate_has_salt = false;
        const ooo::Uuid7 new_cid = ooo::Uuid7::New();
        FVioNetPacket pkt;
        if (!DecodeWireBytes(rx_buf.data(), static_cast<size_t>(n),
                             candidate_recv_crypto, candidate_recv_salt, candidate_has_salt,
                             pkt, &new_cid)) {
            continue;
        }

        FClientPeer peer;
        peer.client_id = new_cid;
        peer.ipv4_addr = ep_key.ipv4_addr;
        peer.udp_port = ep_key.udp_port;
        peer.recv_crypto = std::move(candidate_recv_crypto);
        peer.recv_salt = candidate_recv_salt;
        peer.has_recv_salt = candidate_has_salt;
        if (bEncryptionEnabled_) {
            const EVioNetCryptoDirection send_dir = EffectiveSendDirForRole(TransportRole_, bMultiClientServer_);
            if (!GenerateDriverSalt(peer.tx_salt)) {
                ++DecryptionFailureCount_;
                continue;
            }
            peer.has_tx_salt = true;
            ++TxSaltRotationCount_;
            peer.send_crypto = CreateDirectionalDriverCrypto(EncryptionKey_, send_dir, peer.tx_salt);
        }

        Clients_.emplace(new_cid, std::move(peer));
        EndpointToClientId_.emplace(ep_key, new_cid);

        pkt.source_client_id = new_cid;
        pkt.source_host = src_host;
        pkt.source_port = src_port;
        IncomingQueue_.push_back(std::move(pkt));
    }
}
