// Recorded Stage21B R1.5 failure, offline only; no UART or actuator access.
#include "tracking_warm_start.hpp"
#include "reference_path.hpp"
#include "hardware_control.hpp"
#include <cassert>
#include <iostream>
#include <cmath>
using namespace deployment;
int main(int argc,char **argv) {
  assert(argc==2);
  const double cap=std::abs(wheel_angle(52,-1)),drag=.02*9.81,ts=.08;
  Values c{
    {"N",{10}},{"Ts",{ts}},{"sqp_max_iter",{7}},
    {"model",{2.4006116207951069,.044,.4,.35,.13095238095238099,.119047619047619,.02,9.81,.01}},
    {"state_lower",{.05,-INFINITY,-INFINITY,-4,-INFINITY,-INFINITY}},
    {"state_upper",{.15,INFINITY,INFINITY,4,INFINITY,INFINITY}},
    {"input_lower",{-2,-cap}},{"input_upper",{2,cap}},
    {"du_lower",{-.2,-.04}},{"du_upper",{.2,.04}},
    {"beta_max",{.6}},{"vy_abs_max",{.6}},
    {"q",{12,3,120,6,153.75,152.5}},{"r",{15,100}},{"qf",{24,6,240,12,307.5,305}},
    {"state",std::vector<double>(6,0)},{"previous",std::vector<double>(2,0)},
    {"reference",std::vector<double>(66,0)},{"guess",std::vector<double>(80,0)}
  };
  // Actual logged state and applied input from the previous successful proposal.
  const std::vector<std::vector<double>> states{
    {.08774169232868119,0,.0054541539124826066,.045814892864851152,.075624847952403498,.000090059656806623489},
    {.090875324197562668,0,.0065449846949792168,-.0098174770424681035,.082894729611095716,.00013581848833425303},
    {.095053500022737963,0,.0065449846949792168,.019634954084936207,.090498846741891625,.00018558802923253657},
    {.10027621980420708,0,.0087266462599715489,.0065449846949787354,.098520705787152912,.00024729843673573814}
  };
  const std::vector<std::vector<double>> previous{
    {.25435714261352171,.033710115457237011},
    {.27160384589148512,.067228982942935431},
    {.26882094753046659,.10036535448555663},
    {.25678124971577548,.13292798211356202}
  };
  const std::vector<double> progress{.075566084833757999,.082814844781458119,.090392640980933081,.098402337665416936};
  auto path=ReferencePath::load_csv(argv[1]);path.append_tail(.2);
  RouteTracker tracker(path);
  FixedNmpc solver(c,true);
  std::vector<double> guess(80,0);
  for(int i=0;i<10;++i) {
    guess[60+2*i]=previous[0][0];guess[61+2*i]=previous[0][1];
  }
  for(std::size_t k=0;k<states.size();++k) {
    const auto ref=tracker.from_progress(progress[k],ts,10);
    const double first_cap=drag+(.0999-states[k][0])/ts;
    assert(project_tracking_guess(solver,c,states[k],previous[k],first_cap,guess));
    auto x=states[k],u0=previous[k];
    for(int i=0;i<10;++i) {
      auto u=section(guess,60+2*i,2);
      assert(u[0]>=-2&&u[0]<=2&&std::abs(u[1])<=cap);
      assert(std::abs(u[0]-u0[0])<=.2+1e-12&&std::abs(u[1]-u0[1])<=.04+1e-12);
      if(i==0)assert(u[0]<=first_cap+1e-12);
      x=solver.predict(x,u);
      for(int j=0;j<6;++j)assert(std::abs(x[j]-guess[6*i+j])<1e-12);
      u0=u;
    }
    solver.set_step(states[k],previous[k],ref.states,guess,c.at("q"),c.at("r"),c.at("qf"));
    auto result=solver.evaluate_and_solve(first_cap);
    std::cout<<"proposal="<<k+2<<" status="<<solver.status()
             <<" violation="<<result.at("max_violation").at(0)<<std::endl;
    assert(result.at("success").at(0)==1&&result.at("max_violation").at(0)<=1e-6);
    if(k==3) {
      assert(std::abs(result.at("control").at(0)-.19149725244741161)<1e-5);
      assert(std::abs(result.at("control").at(1)-.17292798211356202)<1e-5);
    }
    guess=result.at("shifted");
  }
  const auto saved=guess;
  assert(!project_tracking_guess(solver,c,states.back(),previous.back(),-2.,guess));
  assert(guess==saved);
  std::cout<<"stage21b_projected_warm_start=PASS\n";
}
