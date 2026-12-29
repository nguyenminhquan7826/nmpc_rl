#include "hse2_goal.hpp"
#include <cassert>
#include <iostream>
using namespace deployment;
int main() {
    const double end=9.6575;
    FullGoalEvidence a;
    a.checked=true; a.controller_reached=true; a.require_hse=true;
    a.hse=goal_evidence(end,9.63457,.0134,.02655);
    a.guard=goal_evidence(end,9.62493,.01037,.03418);
    assert(a.hse.ok() && !a.guard.progress_ok && !a.verified());
    a.guard=goal_evidence(end,9.63991,.0238,.02959);
    assert(!a.guard.cte_ok && !a.verified());
    a.guard=goal_evidence(end,end-.03,.02,.05);
    assert(a.verified());
    a.hse=goal_evidence(end,end,.02001,.01); assert(!a.verified());
    a.hse=goal_evidence(end,end,.01,.05001); assert(!a.verified());
    a.require_hse=false; assert(a.verified());
    a.controller_reached=false; assert(!a.verified());
    a.controller_reached=true; a.checked=false; assert(!a.verified());
    std::cout<<"PASS terminal evidence: guard progress, guard CTE, HSE CTE/distance, controller and unchecked\n";
}
