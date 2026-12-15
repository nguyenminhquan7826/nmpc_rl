#include "velocity_shadow.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

using namespace deployment;
using namespace deployment::velocity_shadow;

Telemetry sample(unsigned seq, unsigned ms, int count) {
    Telemetry t{};
    t.protocol_version = 2;
    t.sequence = seq;
    t.enc_sequence = ms / 10;
    t.enc_ms = ms;
    t.imu_ms = ms;
    t.tx_ms = ms;
    t.total_ticks = count;
    t.speed = 0.2;
    t.flags = 3;
    t.system_status = 5;
    t.system_error = 0;
    t.enc_interval_ms = 10;
    return t;
}

int main() {
    VelocityShadow e(true);

    // 1. Normal timing
    e.update(sample(1,1000,0));
    e.update(sample(2,1040,96));
    auto a = e.update(sample(3,1080,192));

    assert(a.valid && !a.reset);
    assert(std::abs(a.v80-192*distance/.08)<1e-12);
    std::cout << "Normal 40+40ms: PASS\n";

    // 2. Encoder timestamp jitter
    a = e.update(sample(4,1130,312));
    assert(a.valid && !a.reset);
    assert(std::abs(a.v80-216*distance/.09)<1e-12);
    std::cout << "Jitter 40+50ms: PASS\n";

    a = e.update(sample(5,1160,384));
    assert(a.valid && !a.reset);
    assert(std::abs(a.v80-192*distance/.08)<1e-12);
    std::cout << "Jitter 50+30ms: PASS\n";

    // 3. Missing packet
    a = e.update(sample(7,1200,480));
    assert(a.reset && !std::isfinite(a.v80));
    std::cout << "Missing packet rejected: PASS\n";

    // 4. Excessive timestamp gap
    a = e.update(sample(8,1260,624));
    assert(a.reset && !std::isfinite(a.v80));
    std::cout << "Excessive gap rejected: PASS\n";

    // 5. Sensor error
    auto bad = sample(9,1300,720);
    bad.system_error = 1;
    a = e.update(bad);
    assert(!a.valid && !std::isfinite(a.v80));
    std::cout << "Sensor error rejected: PASS\n";

    // 6. Stale encoder measurement
    bad = sample(10,1340,816);
    bad.tx_ms += 120;
    a = e.update(bad);
    assert(!a.valid && !std::isfinite(a.v80));
    std::cout << "Stale measurement rejected: PASS\n";

    // 7. Recovery requires fresh history
    e.clear();

    a = e.update(sample(11,2000,0));
    assert(!std::isfinite(a.v80));

    a = e.update(sample(12,2040,96));
    assert(!std::isfinite(a.v80));

    a = e.update(sample(13,2080,192));
    assert(std::isfinite(a.v80));
    std::cout << "Fresh history recovery: PASS\n";

    // 8. Overspeed must not be hidden
    e.clear();

    e.update(sample(14,3000,0));
    e.update(sample(15,3040,130));
    a = e.update(sample(16,3080,260));

    assert(a.v80 > .24);
    std::cout << "Overspeed preserved: PASS\n";

    VelocityShadow strict;
    strict.update(sample(1,1000,0));
    strict.update(sample(2,1040,96));
    auto legacy = strict.update(sample(3,1090,216));
    assert(legacy.reset && !std::isfinite(legacy.v80));
    std::cout << "Legacy strict mode: PASS\n";
    std::cout << "Velocity estimator: PASS\n";
}
