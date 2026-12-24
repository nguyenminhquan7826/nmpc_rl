// Offline only. Ideal no-slip rear axle, quantized encoder, instantaneous
// steering and speed response. No serial device, wall-clock scheduler or EKF tuning.
#include "ground_estimator.hpp"
#include "heading_trial.hpp"
#include "hardware_session.hpp"
#include "tracking_bench_guard.hpp"
#include <iostream>
using namespace deployment;

int main(int argc, char **argv) try {
  ensure((argc==4 || argc==5) && (std::string(argv[3])=="cg" || std::string(argv[3])=="ekf" ||
         std::string(argv[3])=="ekf-imu"),
         "Usage: ground_closed_loop RUN/effective_settings.txt reference.csv cg|ekf|ekf-imu [V11|V11_LR50|T02]");
  const auto settings=read_numbers(argv[1],"NMPC_HARDWARE_V1");
  const auto cad=ReferencePath::load_csv(argv[2]);
  const auto vehicle=field(settings,"model",9);
  const auto sign=integer(settings,"servo_sign",-1,1);
  auto ref=cad;
  ref.use_cg_heading(vehicle[5]);
  const auto start=ref.rows().front().state;
  const Mode modes[]={Mode::Fixed, Mode::ActorAdapt, Mode::CriticAdapt, Mode::FullAdapt};
  std::string files[]={"T02","T02_train_actor","T02_train_critic","T02_train_full"};
  const std::string profile=argc==5 ? argv[4] : "V11";
  ensure(profile=="T02" || profile=="V11" || profile=="V11_LR50","Unknown model profile");
  if (profile!="T02") {
    const std::string names[]={"fixed","actor_adapt","critic_adapt","full_adapt"};
    for(int i=0;i<4;++i) files[i]=profile+"_"+names[i];
  }
  for (int i=0;i<4;++i) {
    auto config=settings;
    auto model=read_numbers("models/"+files[i]+".model","AC_MODEL_V1");
    config["feature_length"]={i==1||i==3?scalar(model,"train_length"):2.};
    HardwareSession control(model,config,cad,modes[i],0,true,true,true,.20,true,true,true,true);
    GroundEstimator observer(argv[3],vehicle,sign);
    HeadingTrial trial;
    if(const char *gain=std::getenv("NMPC_V111_SCALE")) {
      ensure(profile=="V11" && std::string(argv[3])=="ekf","Expected V11 ekf");
      trial.configure(gain,false);observer.joseph=true;
    }
    Config cfg;
    cfg.x0=start[4]; cfg.y0=start[5]; cfg.yaw0=start[2]; cfg.gyro_sign=1;
    Odometry odom(cfg);
    Telemetry t{};
    t.servo_deg=75; t.flags=3;
    auto advance=[&]() {
      ++t.sequence; ++t.enc_sequence; ++t.imu_sequence;
      t.tx_ms+=40; t.enc_ms=t.imu_ms=t.tx_ms;
    };
    if (!observer.ready()) {
      for (int k=0;k<25;++k) {
        std::string status;
        ensure(odom.update(t,status) && observer.update(t,odom.pose(),true),"Bias calibration failed");
        advance();
      }
    }
    t.speed=.08;
    double travel=0, yaw=0, progress=0, cte=0, peak=0, raw_progress=0, raw_cte=0;
    auto sample=[&]() {
      std::string status;
      ensure(odom.update(t,status) && observer.update(t,trial.update(t,odom.pose(),false),false),"Estimator rejected");
      ensure(ground_reference_pose_ok(ref,observer.pose(),progress,cte) &&
             ground_reference_pose_ok(ref,observer.kinematic(),raw_progress,raw_cte),
             "Corridor guard at "+std::to_string(progress));
      peak=std::max(peak,cte);
    };
    sample();
    control.initialize_tracking(observer.pose(),{.08,.08,75});
    int count=0;
    while (!control.reached() && count<1150) {
      auto step=control.propose(observer.pose());
      if (!step.success || step.command.clipped) {
        std::cerr<<files[i]<<" s="<<progress<<" budget="<<step.retry.exceeded_budget
                 <<" solver="<<step.retry.final_status<<" clipped="<<step.command.clipped<<std::endl;
        throw std::runtime_error("Solve or command failed");
      }
      control.accept();
      double old_speed=t.speed, old_r=t.gyro_dps*pi/180;
      t.servo_deg=step.command.servo;
      t.speed=step.command.speed;
      t.gyro_dps=t.speed*std::tan(wheel_angle(t.servo_deg,sign))/.25*180/pi;
      for (int j=0;j<2;++j) {
        travel+=.04*t.speed;
        yaw+=.04*t.gyro_dps;
        t.yaw_deg=std::fmod(360-yaw/trial.scale,360);
        t.total_ticks=std::lround(travel/cfg.metres_per_count);
        const double r=t.gyro_dps*pi/180, alpha=(r-old_r)/.04;
        // Specific force at IMU relative to the rear axle.
        const double lx=vehicle[5]+GroundEstimator::imu_x, ly=GroundEstimator::imu_y;
        t.ax=(t.speed-old_speed)/.04-alpha*ly-r*r*lx;
        t.ay=t.speed*r+alpha*lx-r*r*ly;
        old_speed=t.speed; old_r=r;
        advance();
        sample();
      }
      auto p=observer.pose();
      p.vx=t.speed; // ideal velocity over the two 40 ms samples
      control.feedback(p,false,false);
      ++count;
    }
    ensure(control.reached() && progress>=ref.end()-.03-1e-8 && cte<=.02,"Goal not verified");
    std::cout<<argv[3]<<" "<<files[i]<<" steps="<<count<<" peak_estimated_cte_m="<<peak
             <<" actor="<<control.actor_updates()<<" critic="<<control.critic_updates()<<std::endl;
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr<<e.what()<<'\n'; return 1;
}

