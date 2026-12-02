#pragma once
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <fstream>
#include <iomanip>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
namespace deployment {
using Numbers = std::map<std::string, std::vector<double>>;
inline void ensure(bool ok, const std::string &why) {
  if (!ok)
    throw std::invalid_argument(why);
}
// std::stod throws on ERANGE, including representable subnormal doubles.
 // Preserve those values (some original CAD references contain ~1e-312).
 // Reject overflow and underflow-to-zero; explicit inf/nan are handled by
 // the caller's existing field/bounds validation, not silently changed here.
inline double parse_number(const std::string &token, const std::string &context) {
  const char *begin = token.c_str();
  char *end = nullptr;
  errno = 0;
  const double value = std::strtod(begin, &end);
  const int error = errno;
  ensure(end != begin && end == begin + token.size(),
         "Invalid number in " + context + ": " + token);
  const bool representable_underflow =
      error == ERANGE && std::isfinite(value) && value != 0.0 &&
      std::abs(value) <= std::numeric_limits<double>::min();
  ensure(error == 0 || representable_underflow,
         "Number out of range in " + context + ": " + token);
  return value;
}
inline const std::vector<double> &field(const Numbers &data, const std::string &key,
                                        std::size_t n) {
  auto it = data.find(key);
  ensure(it != data.end() && it->second.size() == n, "Invalid shape: " + key);
  for (double v : it->second)
    ensure(std::isfinite(v), "Nonfinite: " + key);
  return it->second;
}
inline double scalar(const Numbers &data, const std::string &key) { return field(data, key, 1)[0]; }
inline int integer(const Numbers &data, const std::string &key, int lo, int hi) {
  double x = scalar(data, key);
  ensure(x >= lo && x <= hi && std::floor(x) == x, "Invalid integer: " + key);
  return static_cast<int>(x);
}
inline Numbers read_numbers(const std::string &path, const std::string &version) {
  std::ifstream in(path);
  std::string tag, key;
  ensure(bool(in >> tag) && tag == version, "Invalid file/version: " + path);
  Numbers data;
  std::size_t total = 0;
  while (in >> key) {
    long count;
    ensure(bool(in >> count) && count >= 0 && count <= 1000000 && !data.count(key),
           "Invalid field: " + key);
    total += static_cast<std::size_t>(count);
    ensure(total <= 4000000, "Input too large");
    std::vector<double> values;
    values.reserve(static_cast<std::size_t>(count));
    for (long i = 0; i < count; ++i) {
      std::string t;
      ensure(bool(in >> t), "Truncated field: " + key);
      values.push_back(parse_number(t, path + " field " + key + "[" +
                                       std::to_string(i) + "]"));
    }
    data.emplace(key, std::move(values));
  }
  ensure(in.eof(), "Input read error");
  return data;
}

inline void write_numbers(const std::string &path, const std::string &version,
                          const Numbers &data) {
  std::ofstream out(path);
  ensure(bool(out), "Cannot open output: " + path);
  out << version << '\n' << std::setprecision(17);
  for (const auto &entry : data) {
    out << entry.first << ' ' << entry.second.size();
    for (double v : entry.second)
      out << ' ' << v;
    out << '\n';
  }
  out.flush();
  ensure(bool(out), "Output write failed");
}
inline std::vector<double> section(const std::vector<double> &v, std::size_t start, std::size_t n) {
  ensure(start <= v.size() && n <= v.size() - start, "Invalid vector slice");
  return {v.begin() + start, v.begin() + start + n};
}
inline void extend(std::vector<double> &out, const std::vector<double> &values) {
  out.insert(out.end(), values.begin(), values.end());
}
} // namespace deployment
