#pragma once

#include "CoreMinimal.h"
#include "Engine/World.h"

#include <functional>

namespace ETeamAttitude {
enum Type : uint8 {
    Friendly = 0,
    Neutral = 1,
    Hostile = 2
};
} // namespace ETeamAttitude

struct FGenericTeamId {
    static constexpr uint8 NoTeamId = 255;

    uint8 TeamID = NoTeamId;

    constexpr FGenericTeamId(uint8 InTeamID = NoTeamId) : TeamID(InTeamID) {}

    uint8 GetId() const { return TeamID; }
    operator uint8() const { return TeamID; }

    bool operator==(const FGenericTeamId& Other) const { return TeamID == Other.TeamID; }
    bool operator!=(const FGenericTeamId& Other) const { return TeamID != Other.TeamID; }

    using FAttitudeSolverFunction = std::function<ETeamAttitude::Type(FGenericTeamId, FGenericTeamId)>;

    static const FGenericTeamId NoTeam;

    static void SetAttitudeSolver(FAttitudeSolverFunction Solver) {
        AttitudeSolverStorage() = std::move(Solver);
    }

    static ETeamAttitude::Type DefaultAttitudeSolver(FGenericTeamId TeamA, FGenericTeamId TeamB) {
        if (TeamA == NoTeam || TeamB == NoTeam) {
            return ETeamAttitude::Neutral;
        }
        return (TeamA == TeamB) ? ETeamAttitude::Friendly : ETeamAttitude::Hostile;
    }

    static ETeamAttitude::Type GetAttitude(FGenericTeamId TeamA, FGenericTeamId TeamB) {
        const auto& Solver = AttitudeSolverStorage();
        return Solver ? Solver(TeamA, TeamB) : DefaultAttitudeSolver(TeamA, TeamB);
    }

    static inline FGenericTeamId GetTeamIdentifier(const AActor* TeamMember);

    static ETeamAttitude::Type GetAttitude(const AActor* A, const AActor* B) {
        return GetAttitude(GetTeamIdentifier(A), GetTeamIdentifier(B));
    }

private:
    static FAttitudeSolverFunction& AttitudeSolverStorage() {
        static FAttitudeSolverFunction Solver;
        return Solver;
    }
};

inline const FGenericTeamId FGenericTeamId::NoTeam{FGenericTeamId::NoTeamId};

class UGenericTeamAgentInterface : public UObject {
    OOOVIO_DECLARE_CLASS(UGenericTeamAgentInterface, UObject, AIModule)
public:
};

class IGenericTeamAgentInterface {
public:
    virtual ~IGenericTeamAgentInterface() = default;

    virtual void SetGenericTeamId(const FGenericTeamId& TeamID) { (void)TeamID; }

    virtual FGenericTeamId GetGenericTeamId() const {
        return FGenericTeamId::NoTeam;
    }

    virtual ETeamAttitude::Type GetTeamAttitudeTowards(const AActor& Other) const {
        const IGenericTeamAgentInterface* OtherTeamAgent = dynamic_cast<const IGenericTeamAgentInterface*>(&Other);
        if (!OtherTeamAgent) {
            return ETeamAttitude::Neutral;
        }
        return FGenericTeamId::GetAttitude(GetGenericTeamId(), OtherTeamAgent->GetGenericTeamId());
    }
};

inline FGenericTeamId FGenericTeamId::GetTeamIdentifier(const AActor* TeamMember) {
    const IGenericTeamAgentInterface* TeamAgent = dynamic_cast<const IGenericTeamAgentInterface*>(TeamMember);
    return TeamAgent ? TeamAgent->GetGenericTeamId() : FGenericTeamId::NoTeam;
}
