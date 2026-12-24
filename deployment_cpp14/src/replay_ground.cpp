// No serial transport. Join only the TEL packets accepted by the original run.
#include "ground_estimator.hpp"
#include "heading_trial.hpp"
#include "numeric_io.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace deployment;

int main(int argc,char **argv) try {
  ensure(argc==3 || (argc==4 && std::string(argv[2])=="ekf"),"Usage: replay_ground RUN_DIR legacy|cg|ekf|ekf-imu [heading_scale_for_ekf] > estimate.csv");
  const auto dir=std::string(argv[1])+"/";
  const auto settings=read_numbers(dir+"effective_settings.txt","NMPC_HARDWARE_V1");
  GroundEstimator estimator(argv[2],field(settings,"model",9),integer(settings,"servo_sign",-1,1));
  HeadingTrial trial;
  if(argc==4){trial.configure(argv[3],false);estimator.joseph=true;}
  std::ifstream states(dir+"tracking_states.csv"), rx(dir+"rx.log");
  std::string row,line,status;
  ensure(rx && std::getline(states,row) && row.find("host_s,source,packet_seq,enc_ms,imu_ms,accepted,status,physical_x,physical_y,physical_yaw,")==0,
         "Expected Stage39 tracking_states.csv and rx.log");
  std::cout<<std::setprecision(16)
           <<"host_s,packet_seq,enc_ms,x_m,y_m,yaw_rad,vy_mps,r_radps,travel_m,ax_cg,ay_cg\n";
  Odometry odom;
  size_t count=0;
  bool stationary=true;
  while (std::getline(states,row)) {
    std::istringstream fields(row);
    std::string f[10];
    for (auto &s:f) ensure(bool(std::getline(fields,s,',')),"Truncated states row");
    if (f[5]!="1") continue;
    if (!count) {
      ensure(f[6]=="initialized","Missing initial baseline");
      Config cfg;
      cfg.x0=std::stod(f[7]); cfg.y0=std::stod(f[8]); cfg.yaw0=std::stod(f[9]);
      cfg.gyro_sign=1; cfg.max_speed=.30;
      odom=Odometry(cfg);
    }
    const auto seq=std::stoul(f[2]), enc=std::stoul(f[3]), imu=std::stoul(f[4]);
    Telemetry t{};
    bool found=false;
    while (std::getline(rx,line))
      if (line.compare(0,4,"TEL,")==0 && parse(line,t,status) &&
          t.sequence==seq && t.enc_ms==enc && t.imu_ms==imu) { found=true; break; }
    ensure(found,"Missing accepted TEL packet "+f[2]);
    ensure(odom.update(t,status),"Odometry rejected packet "+f[2]);
    if (t.speed!=0 || t.pwm!=0) stationary=false;
    ensure(estimator.update(t,argc==4?trial.update(t,odom.pose(),stationary):odom.pose(),stationary),"Invalid estimator input or insufficient stationary calibration at "+f[2]);
    const auto &p=estimator.pose();
    std::cout<<f[0]<<','<<t.sequence<<','<<t.enc_ms<<','<<p.x<<','<<p.y<<','<<p.yaw
             <<','<<p.vy<<','<<p.r<<','<<p.travel<<','<<estimator.ax()<<','<<estimator.ay()<<'\n';
    ++count;
  }
  ensure(count && estimator.ready() && states.eof(),"No complete sample stream");
  return 0;
} catch (const std::exception &e) {
  std::cerr<<e.what()<<'\n'; return 1;
}

