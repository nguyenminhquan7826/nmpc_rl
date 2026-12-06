// Offline C++ shadow estimator: reads TEL2 log only, no serial or control.
#include "velocity_shadow.hpp"
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using deployment::Telemetry;
using namespace deployment::velocity_shadow;
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
void self_test() {
    VelocityShadow est;
    Telemetry t{};
    t.protocol_version=2; t.flags=3; t.system_status=5;
    t.enc_interval_ms=10; t.speed=.117;
    t.sequence=10; t.enc_sequence=100; t.enc_ms=1000;
    t.tx_ms=t.imu_ms=t.enc_ms; t.total_ticks=12713;
    auto e=est.update(t);
    check(e.valid && std::isnan(e.v40) && std::isnan(e.v80),"warmup");
    auto advance=[&](int count) {
        ++t.sequence; t.enc_sequence+=4; t.enc_ms+=40;
        t.tx_ms=t.imu_ms=t.enc_ms; t.total_ticks=count;
        return est.update(t);
    };
    e=advance(12754);
    check(std::abs(e.v40-41*distance/.04)<1e-12 && std::isnan(e.v80),"40ms");
    e=advance(12804);
    check(std::abs(e.v80-91*distance/.08)<1e-12,"80ms");
    check(t.speed==.117,"raw unchanged");
    ++t.sequence; e=advance(12850);
    check(e.reset && std::isnan(e.v40) && std::isnan(e.v80),"gap reset");
    e=advance(12890); check(std::isfinite(e.v40),"recover");
    e=est.update(t); check(e.reset && std::isnan(e.v40),"duplicate reset");
    t.system_error=1; e=est.update(t); check(!e.valid,"invalid sample");
    t.system_error=0; e=advance(12930); check(std::isnan(e.v40),"invalid clears history");
    est.clear();
    t.sequence=0xffffffffU; t.enc_sequence=0xfffffffcU;
    t.enc_ms=0xffffffe0U; t.tx_ms=t.imu_ms=t.enc_ms;
    t.total_ticks=2147483640;
    est.update(t);
    e=advance(-2147483616);
    check(!e.reset && std::abs(e.v40-40*distance/.04)<1e-12,"wrap");
    est.clear();
    t.speed=.121; est.update(t);
    e=advance(-2147483576);
    check(t.speed>=.12 && e.v40<.12,"raw overspeed remains visible");
    std::cout<<"velocity_shadow_self_test=PASS\n";
}
void emit(double v) { if (std::isfinite(v)) std::cout<<v; }
}
int main(int argc,char** argv) {
    try {
        if (argc==2 && std::string(argv[1])=="--self-test") {
            self_test(); return 0;
        }
        if (argc!=2) {
            std::cerr<<"Usage: stage16_velocity_shadow RX_LOG | --self-test\n";
            return 1;
        }
        std::ifstream in(argv[1]);
        if (!in) throw std::runtime_error("cannot open input log");
        VelocityShadow est;
        unsigned valid=0, invalid=0, resets=0;
        std::cout<<std::setprecision(12)
            <<"packet_seq,enc_ms,total_ticks,raw_speed,v40,v80,raw_at_or_above_bench_limit\n";
        std::string line;
        while (std::getline(in,line)) {
            if (line.compare(0,4,"TEL,")!=0) continue;
            Telemetry t{}; std::string error;
            if (!deployment::parse(line,t,error)) {
                ++invalid; est.clear(); continue;
            }
            const auto e=est.update(t);
            if (!e.valid) { ++invalid; continue; }
            ++valid; if (e.reset) ++resets;
            std::cout<<t.sequence<<','<<t.enc_ms<<','<<t.total_ticks<<','<<t.speed<<',';
            emit(e.v40); std::cout<<','; emit(e.v80);
            std::cout<<','<<(std::abs(t.speed)>=.12)<<'\n';
        }
        std::cerr<<"valid_frames="<<valid<<" invalid_frames="<<invalid
                 <<" continuity_resets="<<resets<<"\n";
        return valid ? 0 : 2;
    } catch(const std::exception& ex) {
        std::cerr<<ex.what()<<'\n'; return 2;
    }
}
