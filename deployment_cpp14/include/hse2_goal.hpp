#pragma once
#include <cmath>
namespace deployment {
// Terminal evidence only; no change to active corridor/speed/watchdog or STOP.
struct GoalEvidence {
    double progress=0, cte=0, distance=0;
    bool progress_ok=false, cte_ok=false, distance_ok=false;
    bool ok() const {return progress_ok && cte_ok && distance_ok;}
};
inline GoalEvidence goal_evidence(double end, double progress, double cte, double distance) {
    GoalEvidence g;
    g.progress=progress; g.cte=cte; g.distance=distance;
    g.progress_ok=progress>=end-.03-1e-8;
    g.cte_ok=cte<=.02;
    g.distance_ok=distance<=.05;
    return g;
}
struct FullGoalEvidence {
    bool checked=false, controller_reached=false, require_hse=false;
    GoalEvidence guard, hse;
    bool verified() const {
        return checked && controller_reached && guard.ok() && (!require_hse || hse.ok());
    }
};
}
