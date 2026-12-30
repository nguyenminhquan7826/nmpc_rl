// Exercise the actual native controller selection, independently of PTY timing.
#include "heading_trial.hpp"
#include "online_controller.hpp"
#include <iostream>

int main() {
  using namespace deployment;
  int index = 0;
  for (std::string mode : {"fixed", "actor_adapt", "critic_adapt", "full_adapt"}) {
    const auto model = read_numbers("models/V11_" + mode + ".model", "AC_MODEL_V1");
    verify_v11(model, mode);
    OnlineController controller(model, static_cast<Mode>(index++), 301);
    auto proposal = controller.propose(std::vector<double>(17), std::vector<double>(8));
    const bool network = mode == "actor_adapt" || mode == "full_adapt";
    ensure(proposal.q == (network ? section(proposal.actor.weights, 0, 6) : model.at("fixed_q")),
           mode + ": unexpected Q");
    ensure(proposal.r == (network ? section(proposal.actor.weights, 6, 2) : model.at("fixed_r")),
           mode + ": unexpected R");
    ensure(proposal.p == model.at(mode == "fixed" ? "fixed_qf" : "critic_p"),
           mode + ": unexpected terminal cost");
    controller.cancel();
    std::cout << "PASS native Q/R/P selection: " << mode << '\n';
  }
}
