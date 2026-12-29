// Offline only. Command-driven no-slip rear axle, ideal actuators. No UART.
// Timestamped gyro with optional stationary noise, quantized tick and yaw.
// The true pose is never fed to the controller after initialization.
#include "hardware_session.hpp"
#include "hse2.hpp"
#include "tracking_bench_guard.hpp"
#include <random>
#include <iostream>
using namespace deployment;

int main(int argc,char** argv) try {
  ensure(argc==3,"Usage: hse2_closed_loop reference.csv clean|noise");
  const bool noise=std::string(argv[2])=="noise";
  ensure(noise || std::string(argv[2])=="clean","Invalid scenario");
  const auto cad=ReferencePath::load_csv(argv[1]);
  auto ref=cad;
  const double lr=HseCalibration::lever;
  ref.use_cg_heading(lr);
  const auto init=ref.rows().front().state;
  const Mode modes[]={Mode::Fixed,Mode::ActorAdapt,Mode::CriticAdapt,Mode::FullAdapt};
  const std::string names[]={"fixed","actor_adapt","critic_adapt","full_adapt"};
  int fails=0;
  for(int i=0;i<4;i++){
    int n=0,steps=0;
    double end_true=0,end_est=0;
    double sum2=0,peak=0,progress=ref.start(),cte=0,actual=ref.start(),distance=0,err2=0;
    std::string result="OK";
    try {
      auto cfg=read_numbers("hardware_inputs_v20_timing/hardware_sign_corrected.settings","NMPC_HARDWARE_V1");
      auto model=read_numbers("models/V11_"+names[i]+".model","AC_MODEL_V1");
      cfg["state_lower"][0]=.025;cfg["state_upper"][0]=.30;cfg["max_speed"][0]=.24;
      cfg["input_lower"][0]=-4;cfg["input_upper"][0]=4;
      cfg["du_lower"]={-.4,-.12};cfg["du_upper"]={.4,.12};
      cfg["feature_length"]={i==1||i==3?scalar(model,"train_length"):2.};
      const int sign=integer(cfg,"servo_sign",-1,1);
      HardwareSession control(model,cfg,cad,modes[i],0,true,true,true,.20,true,true,true,true);
      Hse2 filter;
      Telemetry t{};
      Pose raw{},truth{},estimate{};
      raw.x=init[4];raw.y=init[5];raw.yaw=init[2];
      double theta=init[2],x=raw.x-lr*cos(theta),y=raw.y-lr*sin(theta),travel=0;
      std::mt19937 rng(301);
      std::normal_distribution<double> gyro(0,.09512801134);
      auto advance=[&](double v,int servo){
        const double r=v*tan(wheel_angle(servo,sign))/.25;
        const double ds=.04*v;
        x+=ds*cos(theta+.02*r); y+=ds*sin(theta+.02*r);
        travel+=ds;theta+=.04*r;
        truth.x=x+lr*cos(theta);truth.y=y+lr*sin(theta);
        truth.yaw=theta;truth.travel=travel;
        ++t.sequence;t.enc_ms+=40;t.imu_ms=t.enc_ms-6;
        t.total_ticks=std::lround(travel/(HseCalibration::nominal*HseCalibration::encoder));
        t.speed=v/HseCalibration::encoder;t.pwm=v>0;
        raw.travel=t.total_ticks*HseCalibration::nominal;
        const double deg=(theta-.006*r-init[2])*180/pi/HseCalibration::heading;
        raw.yaw=init[2]+(noise?std::round(16*deg)/16:deg)*pi/180;
        raw.r=noise?std::round(16*(r*180/pi+gyro(rng)))/16*pi/180:r;
        ensure(filter.update(t,raw),"bad_sensor");
        estimate=filter.pose;estimate.vx=filter.filtered_v;
        if(v==0)return;
        ensure(ground_reference_pose_ok(ref,estimate,progress,cte),"estimated_corridor");
        ensure(ground_reference_pose_ok(ref,truth,actual,distance),"true_corridor");
        ++n;peak=std::max(peak,distance);sum2+=distance*distance;
        err2+=std::pow(estimate.x-truth.x,2)+std::pow(estimate.y-truth.y,2);
      };
      for(int j=0;j<25;j++)advance(0,75);
      for(int j=0;j<4;j++)advance(.08,75);
      control.initialize_tracking(estimate,{.08,.08,75});
      while(!control.reached() && steps<1150){
        const auto step=control.propose(estimate);
        ensure(!step.retry.exceeded_budget,"solver_budget");
        ensure(step.success&&!step.command.clipped,"solve_or_clip");
        control.accept();
        for(int j=0;j<2;j++)advance(step.command.speed,step.command.servo);
        control.feedback(estimate,false,false);++steps;
      }
      const auto goal=ref.rows().back().state;
      end_true=std::hypot(truth.x-goal[4],truth.y-goal[5]);
      end_est=std::hypot(estimate.x-goal[4],estimate.y-goal[5]);
      ensure(control.reached()&&progress>=ref.end()-.03000001&&cte<=.02&&end_est<=.05,"estimated_goal");
      ensure(actual>=ref.end()-.03000001&&distance<=.02&&end_true<=.05,"true_goal");
    } catch(const std::exception& e){result=e.what();++fails;}
    std::cout<<argv[1]<<','<<argv[2]<<','<<names[i]<<','<<result<<','<<steps<<','<<actual<<','
             <<1000*sqrt(sum2/std::max(n,1))<<','<<1000*peak<<','<<1000*sqrt(err2/std::max(n,1))<<','<<1000*distance<<','<<1000*cte<<','<<progress<<std::endl;
  }
  return fails?2:0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
