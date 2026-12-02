#include "numeric_io.hpp"
#include "reference_path.hpp"
#include <cstdio>
#include <iostream>
#include <limits>

int main(int argc, char **argv) {
  using namespace deployment;
  try {
    ensure(argc == 3, "Expected research B reference and roundtrip path");
    const double tiny = parse_number("1.01322407705e-312", "test");
    ensure(tiny > 0 && std::fpclassify(tiny) == FP_SUBNORMAL,
           "Representable subnormal was not preserved");
    ensure(parse_number("-1.70387200012e-311", "test") < 0,
           "Negative subnormal was not preserved");
    ensure(parse_number("4.9406564584124654e-324", "test") ==
               std::numeric_limits<double>::denorm_min(),
           "Smallest double did not survive parsing");
    ensure(parse_number("0", "test") == 0 && parse_number("0.1", "test") == .1,
           "Ordinary numeric parsing changed");
    ensure(std::isinf(parse_number("-inf", "test")), "Explicit bound inf rejected");
    for (const std::string token : {"garbage", "1.0x", "1e999", "1e-999", ""}) {
      bool rejected = false;
      try {
        parse_number(token, "bad test");
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      ensure(rejected, "Invalid token accepted: " + token);
    }
    const Numbers data{{"tiny", {tiny, -tiny}},
                       {"bounds", {-std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::infinity()}}};
    write_numbers(argv[2], "ROUNDTRIP_V1", data);
    ensure(read_numbers(argv[2], "ROUNDTRIP_V1") == data,
           "Numeric serialization changed a subnormal or bound");
    std::remove(argv[2]);
    auto path = ReferencePath::load_csv(argv[1]);
    ensure(path.rows().size() == 710, "Unexpected research B row count");
    path.validate_cad(.05, .1, .2515, .55);
    ensure(path.rows()[595].state[3] ==
               parse_number("2.5954851005e-310", "research yaw rate"),
           "Original research B yaw rate was altered");
    std::cout << "Numeric subnormal roundtrip and original research B validation PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
