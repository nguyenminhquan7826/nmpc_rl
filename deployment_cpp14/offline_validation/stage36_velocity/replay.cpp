
#include "velocity_shadow.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cassert>

int main(int argc, char** argv) {
    using namespace deployment;
    using namespace deployment::velocity_shadow;

    assert(argc == 2);

    std::ifstream in(argv[1]);
    assert(in);

    VelocityShadow estimator;
    std::string line, error;

    std::cout << std::setprecision(17);
    std::cout << "seq,enc_ms,raw,v80,valid,reset\n";

    while (std::getline(in,line)) {
        if (line.compare(0,4,"TEL,") != 0)
            continue;

        Telemetry t{};

        if (!parse(line,t,error)) {
            estimator.clear();
            continue;
        }

        auto e = estimator.update(t);

        std::cout << t.sequence << ','
                  << t.enc_ms << ','
                  << t.speed << ','
                  << e.v80 << ','
                  << e.valid << ','
                  << e.reset << '\n';
    }
}
