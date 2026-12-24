#include "online_controller.hpp"
#include <iostream>
using namespace deployment;
int main(int argc, char **argv) {
  ensure(argc==3,"model mode");
  const int id=std::stoi(argv[2]);
  auto m=read_numbers(argv[1],"AC_MODEL_V1");
  OnlineController c(m,static_cast<Mode>(id),0);
  std::vector<double> x(17),eps(8),e(6,.02),en(6,.01);
  std::cout<<std::setprecision(17);
  for (int i=0;i<32;++i) {
    for(int j=0;j<17;++j) x[j]=std::sin(i+j*.3);
    for(int j=0;j<8;++j) eps[j]=std::cos(i-j*.2);
    auto a=c.propose(x,eps);
    for(auto v:{a.actor.mu,a.actor.sigma,a.q,a.r,a.p})
      for(auto t:v) std::cout<<t<<" ";
    std::cout<<"\n";
    c.cancel();
  }
  c.propose(x,eps);
  c.observe(e,en,-.5,false,false);
  auto post=c.model();
  ensure((post.at("W1")!=m.at("W1"))==(id==1 || id==3),"Actor update");
  ensure((post.at("critic_p")!=m.at("critic_p"))==(id>=2),"Critic update");
}
