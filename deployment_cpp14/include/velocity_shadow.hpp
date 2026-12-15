#pragma once
// Diagnostic-only estimates; never a safety or actuator input.
#include "telemetry.hpp"
#include <cmath>
#include <deque>
#include <limits>
namespace deployment {
namespace velocity_shadow {
constexpr double distance = deployment::Config{}.metres_per_count;
inline double nan() { return std::numeric_limits<double>::quiet_NaN(); }
inline std::int64_t ticks(std::int32_t a, std::int32_t b) {
    const auto d = std::uint32_t(a) - std::uint32_t(b);
    return d <= 0x7fffffffU ? std::int64_t(d) : std::int64_t(d)-4294967296LL;
}
inline bool newer(std::uint32_t a, std::uint32_t b) {
    const auto d = a-b; return d != 0 && d < 0x80000000U;
}
struct Estimate {
    double v40 = nan(), v80 = nan();
    bool valid = false, reset = false;
};
class VelocityShadow {
    std::deque<Telemetry> history_;
    bool flexible_timing_;
public:
    explicit VelocityShadow(bool flexible_timing=false) : flexible_timing_(flexible_timing) {}
    void clear() { history_.clear(); }
    Estimate update(const Telemetry& t) {
        Estimate e;
        if (t.protocol_version != 2 || (t.flags & 3) != 3 ||
            t.system_status != 5 || t.system_error != 0 ||
            t.tx_ms-t.enc_ms > 100 || t.tx_ms-t.imu_ms > 100 ||
            !std::isfinite(t.speed) || !t.enc_interval_ms || t.enc_interval_ms > 100) {
            clear(); return e;
        }
        if (!history_.empty()) {
            const auto& last = history_.back();
            if (t.sequence-last.sequence != 1 || (flexible_timing_ ? (t.enc_ms-last.enc_ms < 30 || t.enc_ms-last.enc_ms > 50) : t.enc_ms-last.enc_ms != 40) ||
                !newer(t.enc_sequence,last.enc_sequence)) {
                clear(); e.reset = true;
            }
        }
        e.valid = true;
        for (const auto& old : history_) {
            const auto dt = t.enc_ms-old.enc_ms;
            if (flexible_timing_ ? (dt >= 30 && dt <= 50) : dt == 40) e.v40 = ticks(t.total_ticks,old.total_ticks)*distance/(flexible_timing_ ? dt*.001 : .04);
            if (flexible_timing_ ? (dt >= 70 && dt <= 90) : dt == 80) e.v80 = ticks(t.total_ticks,old.total_ticks)*distance/(flexible_timing_ ? dt*.001 : .08);
        }
        history_.push_back(t);
        if (history_.size() > 2) history_.pop_front();
        return e;
    }
};
} // namespace velocity_shadow
} // namespace deployment
