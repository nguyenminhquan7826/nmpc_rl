// Included inside hardware_runner's private namespace.
// Real positive commands require explicit bounded physical test modes.
int run_tracking_pty(const Options &o, HardwareSession &session,
                     const ReferencePath &path, const Numbers &config) {
#ifndef __linux__
  (void)o; (void)session; (void)path; (void)config;
  throw std::runtime_error("Tracking PTY test requires Linux");
#else
  const char *gain=std::getenv("NMPC_V111_SCALE");
  const char *bias_env=std::getenv("NMPC_V111_BIAS");
  ensure(!bias_env || (gain && std::string(bias_env)=="stationary"),"Invalid bias trial");
  HeadingTrial trial;
  if(gain) trial.configure(gain,bias_env!=nullptr);
  // Both original pose guards use the calibrated heading. Sensor limits use raw TEL.
  const bool neutral=o.tracking_neutral_preflight;
  const bool hil=o.tracking_neutral_hil;
  const bool ground=o.tracking_ground_test||o.ground_rehearsal;
  const bool short_route=o.ground_short_route;
  const bool full_route=o.ground_open_racing;
  const bool arc=o.ground_arc_050m;
  const double arc_radius=o.ground_arc_r08?.8:o.ground_arc_r1?1.0:o.ground_arc_r15?1.5:o.ground_arc_r2?2.0:4.0;
  const bool arc_corridor=o.ground_arc_r2||o.ground_arc_r15||o.ground_arc_r1||o.ground_arc_r08;
  const double route_length=full_route?path.end()-path.start():o.ground_straight_1m?1.0:.5;
  const double route_travel_limit=route_length+.10;
  const bool slow=o.ground_slow_r15||o.ground_slow_r1;
  const bool r15_yaw015=o.ground_r15_yaw015;
  const bool speed020=o.ground_vref020;
  const double reference_speed=speed020?.20:slow?.065:.10;
  const double state_ceiling=speed020?(o.ground_vx_upper030?.30:.24):.15;
  const double mapping_ceiling=speed020?.24:.15;
  const double raw_ceiling=speed020?speed020_firmware_ceiling:.15;
  const double active_limit=full_route?(speed020?120.:205.):o.ground_straight_1m?14.0:slow?12.0:short_route?8.0:2.5;
  const bool bench=o.tracking_raised_bench||o.tracking_ground_test;
  const bool rehearsal=o.tracking_bench_rehearsal;
  const bool operator_gate=rehearsal||bench;
  const bool use_v80=o.bench_velocity80;
  const bool allow_steering=o.bench_steering;
  const bool wide=o.ground_steering_20deg;
  const bool servo25=o.ground_servo25;
  const bool servo30=o.ground_servo30_yaw2x;
  const bool full_speed010=o.ground_vref010;
  const double tracking_floor=o.ground_vmin025?.025:.05;
  const bool curve_startup=o.ground_curve_startup;
  const int startup_offset=o.ground_arc_r08?20:o.ground_arc_r1?15:10;
  const double startup_speed=(slow||o.ground_arc_r08)?.065:.08;
  const bool lut1155=session.uses_lut1155();
  ensure(!lut1155 || (full_route && !curve_startup && o.ground_figure_eight &&
         !o.ground_compact_route && o.ground_vref020), "Invalid V1155A route");
  if(lut1155) std::cerr<<"V1155A static LUT | RUN center 72 | ARM/STOP 75 | no delay compensation\n";
  const int startup_target=lut1155?72:curve_startup?75+startup_offset*integer(config,"servo_sign",-1,1):75;
  if(curve_startup) {
    const int sign=integer(config,"servo_sign",-1,1);
    ensure(sign!=0 && std::abs(wheel_angle(startup_target,sign)-std::atan(.25/arc_radius))<((o.ground_arc_r1||o.ground_arc_r08)?.006:.001),
           "Startup steering does not match selected curvature");
    int prev=75;
    for(int i=2;i<startup_offset+2;i+=2) {
      const int servo=75+std::min(i,startup_offset)*sign;
      const double delta=wheel_angle(servo,sign), change=delta-wheel_angle(prev,sign);
      ensure(delta>=config.at("input_lower").at(1)&&delta<=config.at("input_upper").at(1)&&
             std::abs(delta)<=scalar(config,"max_steering")&&
             change>=config.at("du_lower").at(1)&&change<=config.at("du_upper").at(1)&&
             bench_servo_ok(servo,true,wide,servo25,servo30),"Startup steering outside configured bounds");
      prev=servo;
    }
  }
  const bool count_guard=bench || (rehearsal && use_v80);
  const bool sync_guard=neutral||operator_gate;
  const bool neutral_only_test=neutral && !hil;
  // HIL virtual plant is only a straight-route integration fixture.
  if(full_route) {
    if (o.ground_figure_eight) {
      const auto &first=path.rows().front().state;
      const auto &goal=path.rows().back().state;
      ensure(path.rows().size()==967 && std::abs(route_length-9.6574969468)<1e-7 &&
             std::abs(first[4]-2.3464131852)<1e-7 && std::abs(first[5]-1.0599982836)<1e-7 &&
             std::abs(first[2]-2.335)<1e-7 &&
             std::abs(goal[4]-2.1511253331)<1e-7 && std::abs(goal[5]-1.0295809534)<1e-7,
             "Figure Eight requires compact extended route A");
    } else if (o.ground_compact_route) {
      struct CompactReference { std::size_t rows; double length,x,y,yaw,goal_x,goal_y; };
      const CompactReference routes[]={
        {1205,12.0344998202,.7161508148,.3553217923,.122338,3.3966852060,1.7139261524},
        {1274,12.7235458594,.4781067153,2.0262208459,-.414641,3.4619862514,1.5674782762},
        {1184,11.8277023051,1.8858088578,.6511727672,1.214487,3.2287379077,.6454661649},
      };
      const auto &ref=routes[o.ground_compact_route-'B'];
      const auto &first=path.rows().front().state;
      const auto &goal=path.rows().back().state;
      ensure(path.rows().size()==ref.rows && std::abs(route_length-ref.length)<1e-7 &&
             std::abs(first[4]-ref.x)<1e-7 && std::abs(first[5]-ref.y)<1e-7 &&
             std::abs(first[2]-ref.yaw)<1e-7 &&
             std::abs(goal[4]-ref.goal_x)<1e-7 && std::abs(goal[5]-ref.goal_y)<1e-7,
             "Compact route does not match the selected extended reference");
    } else ensure(path.rows().size()==1444&&std::abs(route_length-14.4264934282)<1e-7&&
           std::abs(path.rows().front().state[4]-.7396091873)<1e-7&&
           std::abs(path.rows().front().state[5]-3.5855424777)<1e-7&&
           std::abs(path.rows().front().state[2]+.0178784693)<1e-7&&
           std::abs(path.rows().back().state[4]-4.4237281957)<1e-7&&
           std::abs(path.rows().back().state[5]-1.6702615471)<1e-7,
           "Open Racing requires the existing compact C reference");
    double last_delta=0,last_s=0;
    for(std::size_t i=0;i<path.rows().size();++i) {
      const auto &row=path.rows()[i];
      if (o.ground_figure_eight || o.ground_compact_route)
        ensure(row.state[4]>=.30 && row.state[4]<=3.90 &&
               row.state[5]>=.30 && row.state[5]<=2.10 &&
               std::abs(row.curvature)<=1.37, "Compact route exceeds reference envelope");
      const double delta=std::atan(.25*row.curvature);
      ensure(std::abs(row.state[0]-reference_speed)<1e-9&&std::abs(row.curvature)<=1.526,
             "Open Racing reference speed or curvature outside checked profile");
      if(i)ensure(std::abs(delta-last_delta)*reference_speed*session.period()/(row.s-last_s)<=config.at("du_upper").at(1),
                  "Open Racing reference steering slew outside checked profile");
      else ensure(std::abs(delta)<=.025,"Open Racing startup requires near-straight entry");
      last_delta=delta;last_s=row.s;
    }
  }
  if ((hil || operator_gate)&&!full_route) {
    ensure(short_route?std::abs(path.end()-path.start()-route_length)<1e-8:path.end()-path.start()>=1,
           "Requires a straight reference of the selected route length");
    for (const auto &row:path.rows())
      ensure(std::abs(path.curvature(row.s)-(arc?1.0/arc_radius:0.0))<1e-9 &&
             std::abs(row.state[0]-reference_speed)<1e-9,
             "Ground/HIL requires selected reference curvature and speed");
  }
  if(short_route) {
    const auto &start=path.rows().front().state;
    for(const auto &row:path.rows()) {
      const double ds=row.s-path.start();
      const double turn=arc?ds/arc_radius:0.0;
      const double local_x=arc?arc_radius*std::sin(turn):ds;
      const double local_y=arc?arc_radius*(1-std::cos(turn)):0.0;
      const double expected_x=start[4]+local_x*std::cos(start[2])-local_y*std::sin(start[2]);
      const double expected_y=start[5]+local_x*std::sin(start[2])+local_y*std::cos(start[2]);
      const double heading_error=row.state[2]-start[2]-turn;
      ensure(std::hypot(row.state[4]-expected_x,row.state[5]-expected_y)<1e-6 &&
             std::abs(std::atan2(std::sin(heading_error),std::cos(heading_error)))<1e-6,
             "Ground route geometry inconsistent with selected straight/arc profile");
    }
  }
  if(ground) {
    const auto &start=path.rows().front().state;
    ensure(std::hypot(o.x0-start[4],o.y0-start[5])<=1e-6 &&
           std::abs(std::atan2(std::sin(o.yaw0-start[2]),
                               std::cos(o.yaw0-start[2])))<=1e-6,
           "First ground test requires aligned reference start, no artificial offset");
  }
  const std::string prefix="/dev/pts/";
  if (!neutral&&!bench) ensure(o.device.compare(0,prefix.size(),prefix)==0 &&
         o.device.size()>prefix.size() &&
         o.device.substr(prefix.size()).find_first_not_of("0123456789")==std::string::npos,
         "Tracking PTY test requires /dev/pts/N, never physical UART");
  auto is_pty=[](const struct stat &st) {
    return S_ISCHR(st.st_mode) && major(st.st_rdev)>=136 && major(st.st_rdev)<=143;
  };
  struct stat st{};
  if (!neutral&&!bench) ensure(::lstat(o.device.c_str(),&st)==0 && is_pty(st),
         "Tracking PTY test requires a devpts slave");
  auto is_bench_device=[](const struct stat &s){
    return S_ISCHR(s.st_mode)&&major(s.st_rdev)==166&&minor(s.st_rdev)==0;
  };
  if(bench)ensure(o.device=="/dev/ttyACM0"&&::lstat(o.device.c_str(),&st)==0&&is_bench_device(st),
      "Raised bench requires physical /dev/ttyACM0, not a link or PTY");
  if(bench)ensure(integer(config,"N",1,200)==10&&scalar(config,"solve_budget_ms")==60&&
      scalar(config,"ack_timeout_ms")==100&&scalar(config,"state_timeout_ms")==120,
      "Raised bench requires verified N=10 and timing profile");
  ensure(scalar(config,"max_speed")==mapping_ceiling &&
         config.at("state_lower").at(0)==tracking_floor &&
         config.at("state_upper").at(0)==state_ceiling &&
         std::abs(session.period()-.08)<1e-9,
         "PTY fixture requires tracking speed domain and Ts=80ms");
  std::unique_ptr<TagStart> tag;
  if (!o.tag_ip.empty())
    tag.reset(new TagStart(read_numbers(o.tag_settings,"APRILTAG_START_V1"),path.rows().front().state));
  bool tag_applied=false;
  double tag_arm_age=-1, tag_lock_camera_time=-1;
  ensure(::mkdir(o.output.c_str(),0755)==0,"Cannot create PTY output");
  if (tag) copy_file(o.tag_settings,o.output+"/tag_start.settings");
  std::ofstream tx(o.output+"/tx.log"), raw(o.output+"/rx.log"),
      events(o.output+"/events.csv"), summary(o.output+"/summary.txt");
  DeferredCsv states(o.output+"/tracking_states.csv",full_route),
      controls(o.output+"/tracking_control.csv",full_route),
      transitions(o.output+"/tracking_transitions.csv",full_route);
  std::ofstream acks(o.output+"/tracking_acks.csv");
  ensure(bool(tx)&&bool(raw)&&bool(events)&&bool(summary)&&bool(states)&&
         bool(controls)&&bool(transitions)&&bool(acks),"Cannot create tracking logs");
  const char *scale112=std::getenv("NMPC_V112_SHADOW");
  std::unique_ptr<Shadow112> shadow112;
  std::ofstream out112;
  bool valid112=true;
  if(scale112) {
    ensure(gain && o.estimator=="ekf","Shadow requires V111 heading and ekf");
    out112.open(o.output+"/shadow112.csv");
    ensure(bool(out112),"Cannot open shadow log");
    out112<<std::setprecision(16)<<"seq,enc_ms,imu_ms,sys,gyro,accel,mag,x_m,y_m,yaw_rad,travel_m,nis_r\n";
  }
  // V11.3 is observational only. Start from the same raw pose, never the
  // corrected V11.1 measurement or V11.2 output.
  const char *enable113=std::getenv("NMPC_V113_SHADOW");
  const char *hse_env=std::getenv("NMPC_HSE2");
  const std::string hse_mode=hse_env?hse_env:"off";
  const bool hse_hardware=hse_mode=="hardware";
  const bool hse_control=hse_mode=="control"||hse_hardware;
  const char *cte_trial=std::getenv("NMPC_HSE2_CTE_X2");
  ensure(!cte_trial || (std::string(cte_trial)=="1" && hse_control && full_route &&
         o.ground_figure_eight && !o.ground_compact_route &&
         (o.mode=="fixed" || o.mode=="actor_adapt" || o.mode=="critic_adapt" || o.mode=="full_adapt")),
         "CTE trial requires NMPC_HSE2_CTE_X2=1 and HSE2 route A");
  const auto corridor=cte_trial ? CorridorTrial::RouteA10cm : CorridorTrial::Standard;
  if(cte_trial) std::cerr<<"EXPERIMENT A "<<o.mode<<": tracking corridor 0.10 m, yaw and goal unchanged\n";
  double peak_hse_cte=0;
  Hse2ClockCheck hse_clock;
  const bool geometry=std::getenv("NMPC_HSE2_GEOMETRY")!=nullptr;
  Hse2 hse(geometry,geometry && o.manual_start);
  Pose guard_origin{}, calibrated_guard{}, calibrated_kin{};
  bool guard_origin_set=false;
  auto guard_pose=[&](const Pose& p){return geometry?hse_geometry_pose(p,guard_origin,o.manual_start):p;};
  bool hse_valid=true;
  // At most one fault snapshot, held in memory until STOP supervision completes.
  Telemetry hse_previous{},hse_fault_sample{};
  Pose hse_fault_pose{};
  double hse_fault_host=0;
  bool hse_has_previous=false,hse_has_fault=false;
  DeferredCsv hse_log, hse_diag;
  bool hse_inside=true;
  double hse_progress=path.start(),hse_cte=0;
  if(hse_env) {
    ensure(hse2_transport_allowed(hse_mode,o.ground_rehearsal,o.tracking_pty_test,
               o.tracking_ground_test,o.tracking_raised_bench,o.manual_start,
               o.confirm_hse2_hardware,o.device=="/dev/ttyACM0"),
           "HSE2 transport not admitted");
    ensure(!enable113 && !scale112 && !gain && !bias_env && o.estimator=="cg" &&
           full_route && speed020 &&
           o.ground_vx_upper030 && use_v80 && !tag && !hil && !neutral,
           "HSE2 requires a standalone transport, cg guard and no legacy filter flags");
    hse_log.open(o.output+"/hse2.csv",full_route);
    ensure(bool(hse_log),"Cannot open hse2.csv");
    hse_log<<std::setprecision(17)<<"seq,host_s,tx_ms,enc_ms,imu_ms,enc_seq,imu_seq,read_start_ms,read_end_ms,ticks,pwm,servo,flags,calibration,gyro_dps,heading_deg,raw_r,raw_yaw,speed,x,y,yaw,r,vy,v120,v_filter,bias,rest,reject,nis_r,nis_yaw,nis_v,nis_zero,nis_bias,guard_x,guard_y,guard_yaw,compute_us,control\n";
    hse_diag.open(o.output+"/hse2_diagnostics.csv",full_route);
    ensure(bool(hse_diag),"Cannot open HSE2 covariance log");
    hse_diag<<std::setprecision(17)<<"seq";
    for(auto c:{"r","yaw","v","zero","bias"})hse_diag<<",innovation_"<<c<<",variance_"<<c;
    for(int i=0;i<6;++i)for(int j=i;j<6;++j)hse_diag<<",P"<<i<<j;
    hse_diag<<'\n';
    if(geometry)std::cerr<<"V1155D geometry: live XY/travel calibration; independent calibrated CG guard; legacy speed retained\n";
    std::cerr<<"HSE2 "<<hse_mode<<" | 120 ms | encoder 0.973 | heading 1.014 | NMPC speed HSE2\n";
  }
  HeadingTrial heading113;
  std::unique_ptr<Shadow112> shadow113;
  std::ofstream out113;
  bool valid113=true;
  unsigned rows113=0;
  double last_host113=0;
  std::uint32_t enc113=0,imu113=0;
  if(enable113) {
    ensure(std::string(enable113)=="1" && gain && trial.scale==1.014 && !bias_env &&
           scale112 && std::string(scale112)=="0.967" && o.estimator=="ekf",
           "V113 requires 1, EKF, V111 scale 1.014, no bias and V112 scale 0.967");
    heading113.configure("1.013",false);
    out113.open(o.output+"/shadow113.csv");
    ensure(bool(out113),"Cannot open shadow113.csv");
    out113<<std::setprecision(16)<<"seq,enc_ms,imu_ms,host_s,dt_encoder_s,dt_imu_s,dt_host_s,"
      "x_m,y_m,yaw_rad,travel_m,raw_travel_m,yaw_raw,yaw_corrected,gyro_raw,gyro_corrected,"
      "heading_scale,encoder_scale,innovation_yaw,nis_yaw,innovation_r,nis_r\n";
  }
  DeferredCsv diag;
  if(gain) {
    diag.open(o.output+"/ekf_diagnostics.csv",full_route);
    ensure(bool(diag),"Cannot open EKF diagnostics");
    diag<<std::setprecision(16)<<"host_s,seq,enc_ms,imu_ms,calib,gyro_raw,gyro_corrected,bias,yaw_raw,yaw_corrected,updates";
    for(auto channel:{"vx","yaw","r","slip"})
      diag<<",innovation_"<<channel<<",variance_"<<channel<<",nis_"<<channel;
    for(int i=0;i<4;++i) for(int j=0;j<4;++j) diag<<",P"<<i<<j;
    diag<<'\n';
    std::cerr<<"Verified V11 "<<o.mode<<" scale="<<trial.scale<<" stationary bias="<<trial.auto_bias<<'\n';
  }
  copy_file(o.model,o.output+"/initial.model");
  copy_file(o.settings,o.output+"/settings.txt");
  if(speed020) {
    auto effective=config;
    if(lut1155) {
      effective.at("input_lower")[1]=session.steering_min();
      effective.at("input_upper")[1]=session.steering_max();
    }
    write_numbers(o.output+"/effective_settings.txt","NMPC_HARDWARE_V1",effective);
  }
  copy_file(o.reference,o.output+"/reference.csv");
  const char *source=o.tracking_ground_test?"ground_encoder_imu_odometry":
      o.ground_rehearsal?"synthetic_ground_pty":bench?"raised_wheel_encoder":
      hil?"virtual_hil":neutral?"physical_neutral":"synthetic_pty";
  states<<"host_s,source,packet_seq,enc_ms,imu_ms,accepted,status,physical_x,physical_y,physical_yaw,physical_vx,physical_r,reported_servo,reported_pwm,reported_ticks,physical_vy,raw_x,raw_y,raw_yaw,raw_r,cg_x,cg_y,ax_cg,ay_cg\n";
  controls<<"host_s,source,proposal_index,planned_seq,packet_seq,enc_ms,imu_ms,success,reached,clipped,progress,cte,solve_ms,attempts,solver_status,max_violation,proposal_ms,speed_request,servo_request";
  for (const auto &name:{"state","reference","error","Q","R","P","control","applied"})
    for (int j=0;j<(std::string(name)=="R"||std::string(name)=="control"||std::string(name)=="applied"?2:6);++j)
      controls<<','<<name<<j;
  for (const auto &name:{"actor_mu","actor_sigma","actor_latent"})
    for(int j=0;j<8;++j) controls<<','<<name<<j;
  controls<<'\n';
  transitions<<"host_s,source,transition,command_seq,enc_before_ms,enc_after_ms,imu_before_ms,imu_after_ms,ack_ms,reward,td,actor_step_norm,critic_step_norm,batch_size,actor_updates,critic_updates,feedback_ms,observe_total_ms,actor_update_ms,critic_evaluate_ms,critic_update_ms,next_x,next_y,next_yaw,next_vx,next_r";
  for(int j=0;j<6;++j)transitions<<",next_error"<<j;
  transitions<<",actor_advantage_first_transition,actor_advantages\n";
  acks<<"host_s,seq,armed,reason,mcu_ms,last_seq,matched,wait_ms\n";
  for(auto *s:{&states,&controls,&transitions})s->precision(17);
  acks.precision(17);
  Keyboard keyboard(operator_gate);
  Serial port;
  port.open_device(o.device);
  if (!neutral&&!bench) ensure(::fstat(port.fd,&st)==0 && is_pty(st) &&
         ::ttyname(port.fd) && o.device==::ttyname(port.fd),
         "Opened device is not the requested PTY slave");
  // Real device has a second, independent restriction in Serial::send.
  if(bench)ensure(::fstat(port.fd,&st)==0&&is_bench_device(st),
                   "Opened device is not the raised-bench UART");
  port.neutral_only=neutral;
  port.bench_only=bench||(rehearsal&&allow_steering);
  port.bench_allow_steering=allow_steering;
  port.wide_steering=wide;
  port.servo25=servo25;
  port.servo30=servo30;
  port.full_speed010=full_speed010;
  port.speed020=speed020;
  port.tx=&tx;
  port.drive=true;
  std::signal(SIGINT,signal_handler);
  std::signal(SIGTERM,signal_handler);
  ensure(::tcflush(port.fd,TCIFLUSH)==0,"Initial serial flush failed");
  // A real USB/UART adapter can release an old FIFO after opening.
  // Drain only before synchronization, with actuator power disconnected.
  // Preserve bytes separately for diagnosis; never feed them into odometry.
  std::size_t startup_discarded_bytes=0;
  if (neutral) {
    std::ofstream discarded(o.output+"/startup_discard.log",std::ios::binary);
    ensure(bool(discarded),"Cannot create startup discard log");
    const auto start=Clock::now();
    while (!interrupted && seconds(start)<o.discard_ms*.001) {
      pollfd p{port.fd,POLLIN,0};
      const int ready=::poll(&p,1,5);
      if (ready<0 && errno==EINTR) continue;
      ensure(ready>=0 && !(p.revents&(POLLERR|POLLHUP|POLLNVAL)),
             "Serial disconnected during startup drain");
      if (p.revents&POLLIN) {
        char bytes[2048];const auto n=::read(port.fd,bytes,sizeof(bytes));
        if (n<0 && (errno==EINTR||errno==EAGAIN)) continue;
        ensure(n>0,"Startup read failed");
        discarded.write(bytes,n);
        startup_discarded_bytes+=static_cast<std::size_t>(n);
      }
    }
    ensure(bool(discarded),"Startup discard log failed");
    ensure(::tcflush(port.fd,TCIFLUSH)==0,"Post-startup serial flush failed");
    ensure(!interrupted,"Interrupted before synchronization");
  }
  TrackingFlow flow(session,tracking_floor,raw_ceiling,operator_gate,use_v80,startup_target,startup_speed,speed020?.03:.01);
  #ifdef NMPC_CANONICAL_SPEED020_ESTIMATOR
  velocity_shadow::VelocityShadow estimator(speed020);
#else
  velocity_shadow::VelocityShadow estimator;
#endif
  DeferredCsv velocity_log;
  if(use_v80) {
    velocity_log.open(o.output+"/tracking_velocity.csv",full_route);
    ensure(bool(velocity_log),"Cannot create velocity log");
    velocity_log<<"packet_seq,enc_ms,raw_vx,v80,valid,reset\n"<<std::setprecision(17);
  }
  TrackingSlots slots(session.period());
  Config odom_cfg;
  odom_cfg.gyro_sign=1;
  const auto &initial=path.rows().front().state;
  odom_cfg.x0=o.x?o.x0:initial[4];
  odom_cfg.y0=o.y?o.y0:initial[5];
  odom_cfg.yaw0=o.yaw?o.yaw0:initial[2];
  // AprilTag ALIGN reports corrections (reference minus vehicle) in map axes.
  if (o.manual_start) {
    odom_cfg.x0=initial[4]-o.dx_cm*.01;
    odom_cfg.y0=initial[5]-o.dy_cm*.01;
    odom_cfg.yaw0=initial[2]-o.dyaw_deg*pi/180.;
  }
  odom_cfg.max_speed=speed020?.30:.20;
  Odometry odom(odom_cfg);
  const auto vehicle=field(config,"model",9);
  if(enable113) shadow113.reset(new Shadow112(vehicle,integer(config,"servo_sign",-1,1),"0.973",false));
  if(scale112) shadow112.reset(new Shadow112(vehicle,integer(config,"servo_sign",-1,1),scale112,true));
  auto guard_vehicle=vehicle;
  if(hse_control){
    guard_vehicle[5]=HseCalibration::lever;
    trial.scale=HseCalibration::heading;
  }
  GroundEstimator observer(o.estimator,guard_vehicle,integer(config,"servo_sign",-1,1));
  auto guard_path=path;
  if (o.estimator!="legacy") guard_path.use_cg_heading(guard_vehicle[5]);
  double cg_progress=path.start(), cg_cte=0;
  auto origin=Clock::now();
  auto now=[&](){return seconds(origin);};
  enum class WirePhase { Sync, WaitHealthy, ArmAck, PostArm, Active, FaultAck, FaultSettling, Done };
  WirePhase wire=WirePhase::Sync;
  double sent=0, last_sample=0, next_send=0;
  std::uint32_t expected=0, gate_ack_ms=0;
  std::size_t startup_runs=0, tracking_runs=0, intermediate_samples=0,
              missed_slots=0;
  double max_slot_late_ms=0, max_proposal_ms=0, max_compute_ms=0;
  double selected_arrival=0;
  bool neutral_wait_ack=false, neutral_acked=false, neutral_stopping=false;
  std::uint32_t neutral_ack_ms=0;
  unsigned neutral_stable=0, sync_attempts=1, neutral_ready_samples=0;
  std::size_t neutral_pre_sync_ignored=0, neutral_pre_gate_ignored=0;
  std::string odometry_status="none";
  std::size_t pre_sync_invalid_tel=0,pre_arm_invalid_tel=0,active_invalid_tel=0;
  std::string last_tel_parse_error="none";
  std::size_t neutral_transitions=0;
  double neutral_ack_max_ms=0, neutral_stop_begin=0;
  bool stop_ack=false, stationary=false;
  unsigned fault_stop_attempts=0, fault_stable=0;
  double fault_stop_acked_at=0;
  std::uint32_t fault_ack_ms=0;
  Telemetry fault_last{};
  bool fault_have_sample=false, operator_start=false, operator_stop=false;
  double bench_arm_time=-1, bench_peak_speed=0,bench_peak_window=0,bench_peak_count=0;
  double bench_peak_yaw_rate=0,bench_peak_v80=0;
  std::size_t ground_speed_transients=0;
  std::string bench_guard_detail="none";
  GroundYawPersistence ground_yaw;
  Telemetry bench_last{};
  bool bench_have_sample=false;
  unsigned bench_stop_stable=0;
  std::size_t bench_stop_recoil_samples=0;
  std::uint32_t bench_stop_ack_ms=0;
  Telemetry bench_stop_last{};
  bool bench_stop_have_sample=false,bench_stop_wait_logged=false;
  auto faulting=[&](){return wire==WirePhase::FaultAck||wire==WirePhase::FaultSettling;};
  auto check_operator=[&](){
    if (!operator_gate || operator_stop || faulting() || wire==WirePhase::Done) return;
    bool request=false;
    if (keyboard.stop_requested(request)) operator_stop=true;
    if (request && wire==WirePhase::WaitHealthy && neutral_ready_samples>=3)
      operator_start=true;
  };
  double max_abs_slot_error_ms=0;
  std::size_t logged_proposals=0,logged_transitions=0;
  // The controller clears its pending rollout at each completed Actor batch.
  // Full-horizon batches may consume only a prefix of that rollout.
  std::size_t actor_batch_end_transition=0;
  Pose virtual_pose{};
  std::uint32_t virtual_enc_ms=0, virtual_ack_ms=0;
  double virtual_speed=0, candidate_speed=0;
  int virtual_servo=75, candidate_servo=75;
  bool virtual_have_ack=false;
  const int virtual_servo_sign=integer(config,"servo_sign",-1,1);
  std::ofstream virtual_log;
  if (hil) {
    virtual_log.open(o.output+"/virtual_commands.csv");
    ensure(bool(virtual_log),"Cannot create virtual command log");
    virtual_log<<"host_s,seq,action,virtual_speed_mps,virtual_servo_deg,wire_speed_mps,wire_servo_deg\n";
  }
  std::string reason="completed", buffer;
  bool route_goal_reached=false;
  FullGoalEvidence goal_check;
  double full_progress=path.start(),full_cte=0,full_peak_cte=0;
  bool overflow=false;
  // Bounded, preallocated timing trace for the long-route experiment.
  // No diagnostic file I/O in the active loop; dump after STOP.
  struct RxTiming {
    double host_s, elapsed_ms, slot_due_s;
    const char *event;
    std::size_t slot, bytes;
    std::uint32_t command, packet, enc_ms, imu_ms;
    bool waiting;
  };
  std::vector<RxTiming> rx_timing(full_route?2048:0);
  std::size_t rx_timing_count=0;
  auto trace_rx=[&](const char *event,double elapsed_ms=0.,std::size_t bytes=0,
                    std::uint32_t packet=0,std::uint32_t enc_ms=0,std::uint32_t imu_ms=0) {
    if(!full_route)return;
    rx_timing[rx_timing_count%rx_timing.size()]={now(),elapsed_ms,
       slots.active()?slots.due():0.,event,slots.index(),bytes,expected,
       packet,enc_ms,imu_ms,slots.waiting()};
    ++rx_timing_count;
  };
  auto emit=[&](const std::string &action,double speed,int servo) {
    ensure(!lut1155 || action!="RUN" || (servo>=46 && servo<=105),
           "V1155A RUN outside calibrated range");
    ensure(!neutral_only_test || (speed==0 && servo==75),
           "Neutral preflight refuses non-neutral command");
    ensure(!hil || (std::isfinite(speed) && speed>=0 && speed<=.15 &&
                    servo>=45 && servo<=105 &&
                    (action=="RUN" || (speed==0 && servo==75))),
           "Invalid virtual command");
    if((bench||allow_steering)&&action!="STOP") {
      ensure(!interrupted&&!operator_stop&&operator_start&&bench_command_ok(speed,servo,allow_steering,wide,servo25,servo30,full_speed010,speed020)&&
             (!slow||speed<=.0699+1e-9),
             "Raised bench command admission rejected");
      if(action=="ARM")bench_arm_time=now();
      ensure(bench_arm_time>=0&&now()-bench_arm_time<active_limit&&now()<o.duration,
             "Raised bench active deadline");
    }
    expected=++port.sequence;
    // The physical Serial::send gate independently rejects ANY non-neutral
    // frame in both real-UART test modes. Never send the virtual candidate.
    if (hil) {
      candidate_speed=speed;candidate_servo=servo;
      virtual_log<<now()<<','<<expected<<','<<action<<','<<speed<<','<<servo<<",0,75\n";
      virtual_log.flush();ensure(bool(virtual_log),"Virtual command log failed");
      port.send(command_frame(expected,action,0,75));
    } else port.send(command_frame(expected,action,speed,servo));
    sent=now();
    events<<sent<<",tx_"<<action<<','<<expected<<'\n';events.flush();
  };
  auto fail=[&](const std::string &why) {
    if (faulting() || wire==WirePhase::Done) return;
    trace_rx("fault");
    reason=why; flow.fault(why);
    stop_ack=false;port.stop_confirmed=false;
    wire=WirePhase::FaultAck;fault_stop_attempts=1;
    emit("STOP",0,75);
    events<<now()<<",fault,"<<why<<'\n';events.flush();
  };
  auto newer=[](std::uint32_t a,std::uint32_t b){
    const auto d=a-b;return d!=0 && d<0x80000000U;
  };
  auto after=[&](const Telemetry &p){
    return newer(p.enc_ms,gate_ack_ms)&&newer(p.read_start_ms,gate_ack_ms);
  };
  auto aligned=[&](const Pose &p) {
    return std::hypot(p.x-initial[4],p.y-initial[5])<=.15 &&
      std::abs(std::atan2(std::sin(p.yaw-initial[2]),
                         std::cos(p.yaw-initial[2])))<=.15;
  };
  std::vector<PacketTime> timing;
  if(full_route)timing.reserve(8192);
  PacketTime dummy{}, *selected_time=nullptr;
  bool timing_ok=true;
  // Bounded RAM evidence of retry/failed proposals; final failure is retained
  // separately from earlier recovered retries. Write only after the stop loop.
  struct CapturedSolve {
    unsigned long proposal=0;
    std::uint32_t packet=0;
    double proposal_ms=0;
    bool exceeded=false, skipped=false;
    std::vector<SolverAttemptTrace> attempts;
  };
  std::vector<CapturedSolve> recovered_solves;
  recovered_solves.reserve(16);
  CapturedSolve terminal_solve;
  unsigned dropped_solves=0;
  bool saw_terminal_solve=false;
  auto consume=[&](const std::string &line,double received) {
    Ack a{};
    if (line.compare(0,4,"ACK,")==0) {
      if (!parse_ack(line,a)) return;
      acks<<now()<<','<<a.seq<<','<<a.armed<<','<<a.reason<<','<<a.ms
          <<','<<a.last_seq<<','<<(a.seq==expected)<<','<<(now()-sent)*1000<<'\n';
      if (a.seq!=expected) return;
      if (wire==WirePhase::FaultAck) {
        if (a.reason==0 && !a.armed && now()-sent<=.1) {
          stop_ack=port.stop_confirmed=true;
          fault_ack_ms=a.ms;fault_stop_acked_at=now();
          fault_stable=0;fault_have_sample=false;
          wire=WirePhase::FaultSettling;
        }
        return;
      }
      if (wire==WirePhase::Sync || wire==WirePhase::ArmAck) {
        const bool arm=wire==WirePhase::ArmAck;
        if (now()-sent>.1 || a.reason!=0 || a.armed!=arm || (arm && a.last_seq!=a.seq)) {
          fail("initial_ack_rejected");return;
        }
        if (!arm) {
          port.sequence=a.last_seq;
          if (sync_guard) {
            // Establish the first odometry baseline only after STOP ACK.
            odom=Odometry(odom_cfg);
            if (tag) {
              try {
                tag->listen(o.tag_ip,now());
              } catch (const std::exception &e) {
                std::cerr<<e.what()<<'\n'; fail("tag_start_socket");return;
              }
              std::cerr<<"Waiting for stationary AprilTag "<<tag->id<<" from "
                       <<o.tag_ip<<" on UDP "<<tag->port<<" (10 s). q to abort.\n";
            }
            neutral_ready_samples=0;
            bench_have_sample=false;
          }
        }
        gate_ack_ms=a.ms;
        wire=arm?WirePhase::PostArm:WirePhase::WaitHealthy;
        last_sample=now();
      } else if (wire==WirePhase::Active) {
        if (neutral_only_test) {
          if (!neutral_wait_ack) return;
          if (now()-sent>.1 || a.reason!=0 ||
              a.armed==neutral_stopping || (!neutral_stopping && a.last_seq!=a.seq)) {
            fail("neutral_ack_rejected");return;
          }
          neutral_ack_max_ms=std::max(neutral_ack_max_ms,(now()-sent)*1000);
          neutral_wait_ack=false;neutral_acked=true;neutral_ack_ms=a.ms;
          if (neutral_stopping) stop_ack=true;
          return;
        }
        const bool accepted=flow.acknowledge(a,now());
        if (flow.phase()==TrackingPhase::Fault) fail(flow.reason());
        else if (accepted) {
          if (flow.phase()==TrackingPhase::Stop) {
            stop_ack=true;bench_stop_ack_ms=a.ms;bench_stop_stable=0;
            bench_stop_have_sample=false;bench_stop_wait_logged=false;
          }
          if (hil) {
            // ACK refers to the real neutral frame only; advance the ideal
            // virtual actuator on the same transaction, not physical motion.
            virtual_speed=candidate_speed;virtual_servo=candidate_servo;
            virtual_ack_ms=a.ms;virtual_have_ack=true;
            neutral_ack_max_ms=std::max(neutral_ack_max_ms,(now()-sent)*1000);
          }
        }
      }
      return;
    }
    if (wire==WirePhase::FaultAck || wire==WirePhase::Done) return;
    Telemetry t{};std::string status;
    if (!parse(line,t,status)) {
      if (line.compare(0,4,"TEL,")!=0) return;
      if(use_v80) estimator.clear();
      last_tel_parse_error=status;
      if (wire==WirePhase::FaultSettling) {
        fault_stable=0;
        return;
      }
      // STOP synchronization must precede any trust in received telemetry.
      // Do not drain for a second with powered actuators: send STOP first.
      // Stale/corrupt pre-sync TEL cannot authorize ARM, update odometry or
      // refresh telemetry liveness. Keep the exact parser error in events.
      if(sync_guard && wire==WirePhase::Sync) {
        ++pre_sync_invalid_tel;
        events<<now()<<",pre_sync_invalid_tel,0,"<<status<<'\n';events.flush();
        return;
      }
      if(operator_gate && wire==WirePhase::WaitHealthy) {
        // Still disarmed after verified STOP. Revoke readiness and any r;
        // require three new healthy samples and a new operator authorization.
        // Do not reset odometry or refresh last_sample; timeout still applies.
        ++pre_arm_invalid_tel;
        neutral_ready_samples=0;operator_start=false;
        events<<now()<<",pre_arm_invalid_tel,0,"<<status<<'\n';events.flush();
        if(pre_arm_invalid_tel>3)fail("bench_invalid_tel");
        return;
      }
      if(operator_gate&&!faulting()) {
        ++active_invalid_tel;
        events<<now()<<",active_invalid_tel,0,"<<status<<'\n';events.flush();
        fail("bench_invalid_tel");
      }
      return;
    }
    if(full_route && timing.size()==8192)timing_ok=false;
    if(!timing_ok && !faulting()){
      fail("packet_time_capacity");return;
    }
    const bool record=full_route && timing.size()<8192;
    if(record)timing.emplace_back();
    auto &pt=record?timing.back():dummy;
    pt.seq=t.sequence;pt.rx=received;pt.parse=now();
    trace_rx("tel_parsed",0.,line.size(),t.sequence,t.enc_ms,t.imu_ms);
    if (wire==WirePhase::FaultSettling) {
      // Independent raw post-STOP evidence: do not clear a faulted odometer
      // or call the controller, and never convert a FAULT to success.
      if (now()-fault_stop_acked_at>2) return;
      if (!newer(t.enc_ms,fault_ack_ms)||!newer(t.read_start_ms,fault_ack_ms)) return;
      if (fault_have_sample && (!newer(t.sequence,fault_last.sequence)||
          !newer(t.enc_sequence,fault_last.enc_sequence)||
          !newer(t.imu_sequence,fault_last.imu_sequence)||
          !newer(t.enc_ms,fault_last.enc_ms)||!newer(t.imu_ms,fault_last.imu_ms))) return;
      if (fault_have_sample && (t.enc_ms-fault_last.enc_ms>100 ||
                               t.imu_ms-fault_last.imu_ms>100)) fault_stable=0;
      const bool count_stopped=!count_guard ||
        (fault_have_sample&&t.total_ticks==fault_last.total_ticks&&t.delta_ticks==0&&
         t.enc_interval_ms>0&&t.enc_interval_ms<=100);
      fault_last=t;fault_have_sample=true;
      const bool healthy=t.protocol_version==2 && (t.flags&3)==3 &&
        t.system_status==5 && t.system_error==0 &&
        t.tx_ms-t.enc_ms<=100 && t.tx_ms-t.imu_ms<=100 &&
        t.imu_ms==t.read_end_ms && t.read_end_ms-t.read_start_ms<=100 &&
        (t.enc_ms-t.imu_ms<=50||t.imu_ms-t.enc_ms<=50);
      const bool stopped=count_stopped && healthy && std::isfinite(t.speed) &&
        std::abs(t.speed)<=.01 && std::isfinite(t.gyro_dps) &&
        std::abs(t.gyro_dps*pi/180)<=.1 && t.servo_deg==75 && t.pwm==0;
      fault_stable=stopped?fault_stable+1:0;
      events<<now()<<",fault_stop_sample,"<<t.sequence<<','<<stopped<<'\n';events.flush();
      events<<now()<<",fault_coast,"<<t.sequence<<','<<t.enc_ms<<','<<t.imu_ms
            <<','<<t.total_ticks<<','<<t.speed<<','<<t.gyro_dps<<','<<t.yaw_deg
            <<','<<t.servo_deg<<','<<t.pwm<<','<<healthy<<'\n';
      if (fault_stable>=3) {stationary=true;wire=WirePhase::Done;}
      return;
    }
    if (sync_guard && wire==WirePhase::Sync) {
      ++neutral_pre_sync_ignored;return;
    }
    if (sync_guard && wire==WirePhase::WaitHealthy && !after(t)) {
      ++neutral_pre_gate_ignored;return;
    }
    const bool post_stop=operator_gate&&stop_ack&&
      (flow.phase()==TrackingPhase::Stop||flow.phase()==TrackingPhase::Stopped)&&
      newer(t.enc_ms,bench_stop_ack_ms)&&newer(t.read_start_ms,bench_stop_ack_ms);
    const bool recoil_allowed=post_stop&&t.pwm==0&&t.servo_deg==75&&t.speed>=-.01;
    if (t.protocol_version!=2 || (t.flags&3)!=3 ||
        t.system_status!=5 || t.system_error!=0 ||
        t.tx_ms-t.enc_ms>100 || t.tx_ms-t.imu_ms>100 ||
        (t.enc_ms-t.imu_ms>50 && t.imu_ms-t.enc_ms>50) ||
        (t.speed<0&&!recoil_allowed) || t.speed>raw_ceiling) {
      fail("pty_telemetry_safety");
      events<<now()<<",telemetry_safety_detail,"<<t.sequence<<','<<t.speed<<','
            <<t.flags<<','<<t.system_status<<','<<t.system_error<<','
            <<t.tx_ms-t.enc_ms<<','<<t.tx_ms-t.imu_ms<<'\n';events.flush();
      return;
    }
    // Raw speed floor is checked even for duplicate or rejected odometry.
    if (!neutral && flow.phase()==TrackingPhase::Tracking && t.speed<tracking_floor) {
      events<<now()<<",tracking_speed_floor_detail,"<<t.sequence<<",raw="<<t.speed
            <<",limit="<<tracking_floor<<",delta_ticks="<<t.delta_ticks<<",servo="<<t.servo_deg<<",pwm="<<t.pwm<<'\n';
      events.flush();
      fail("tracking_speed_outside_domain");return;
    }
    // During post-ARM acquisition, reject stale pre-ACK samples from
    // odometry only after the raw health/speed checks above.
    if (sync_guard && wire==WirePhase::PostArm && !after(t)) {
      ++neutral_pre_gate_ignored;return;
    }
    // Check physical output even for duplicate samples before odometry.
    if (neutral && (std::abs(t.speed)>.01 || t.pwm!=0 || t.servo_deg!=75 ||
                    std::abs(t.gyro_dps*pi/180)>.1)) {
      fail("neutral_motion_or_output");return;
    }
    const bool ground_speed_active=ground&&wire==WirePhase::Active&&
        (flow.phase()==TrackingPhase::Start||flow.phase()==TrackingPhase::Tracking);
    const bool fast_moving=speed020&&wire==WirePhase::Active&&
        (flow.phase()==TrackingPhase::Tracking||flow.phase()==TrackingPhase::Stop||flow.phase()==TrackingPhase::Stopped);
    const double measured_cap=fast_moving?speed020_measured_max:bench_measured_max;
    const bool speed_candidate=ground_speed_active&&
        (t.speed>=measured_cap||bench_count_speed(t)>=measured_cap);
    // No allowance for successive high raw samples, gaps or missing history.
    const bool isolated_speed=bench_have_sample&&t.sequence-bench_last.sequence==1&&
        t.enc_ms-bench_last.enc_ms==40&&bench_last.speed<measured_cap&&
        bench_count_speed(bench_last)<measured_cap;
    if(count_guard) {
      bench_peak_speed=std::max(bench_peak_speed,std::abs(t.speed));
      bench_peak_count=std::max(bench_peak_count,std::abs(bench_count_speed(t)));
      const bool steering_phase=allow_steering&&wire==WirePhase::Active&&
          (flow.phase()==TrackingPhase::Tracking||flow.phase()==TrackingPhase::Stop||
           ((curve_startup||lut1155)&&flow.phase()==TrackingPhase::Start));
      const bool ground_moving=ground&&wire==WirePhase::Active&&
          (flow.phase()==TrackingPhase::Start||flow.phase()==TrackingPhase::Tracking||
           flow.phase()==TrackingPhase::Stop||flow.phase()==TrackingPhase::Stopped);
      if(lut1155 && steering_phase && t.servo_deg<46) {
        bench_guard_detail="servo_range";fail("bench_speed_count_or_output_guard");return;
      }
      if((curve_startup||lut1155)&&wire==WirePhase::Active&&flow.phase()==TrackingPhase::Start&&
         (t.servo_deg<std::min(75,startup_target)||t.servo_deg>std::max(75,startup_target))) {
        bench_guard_detail="startup_servo_range";fail("bench_speed_count_or_output_guard");return;
      }
      bench_peak_yaw_rate=std::max(bench_peak_yaw_rate,std::abs(t.gyro_dps*pi/180));
      const bool full_tracking=servo30&&ground_moving&&
          (flow.phase()==TrackingPhase::Tracking||fast_moving);
      if(const char *violation=bench_sample_violation(t,post_stop,steering_phase,ground_moving,speed_candidate,wide,servo25,servo30,full_tracking,fast_moving)) {
        bench_guard_detail=violation;
        events<<now()<<",bench_guard_detail,"<<t.sequence<<','<<violation
              <<",raw="<<t.speed<<",count="<<bench_count_speed(t)
              <<",yaw_radps="<<t.gyro_dps*pi/180<<",yaw_limit="
              <<(ground_moving?(full_tracking?(fast_moving?speed020_yaw_hard:ground_full_tracking_hard_yaw_rate_max):ground_moving_yaw_rate_max):bench_yaw_rate_max)
              <<",raw_limit="<<(speed_candidate&&t.enc_interval_ms==10?
                                    (fast_moving?speed020_raw_max:ground_raw_transient_max):measured_cap)
              <<",servo="<<t.servo_deg<<",pwm="<<t.pwm<<",dt="<<t.enc_interval_ms
              <<",delta_ticks="<<t.delta_ticks<<'\n';
        events.flush();
        fail("bench_speed_count_or_output_guard");return;
      }
    }
    const bool accepted_sample=odom.update(t,status);
    if (tag && wire==WirePhase::WaitHealthy) {
      if (!tag->poll(now())) {
        fail(std::string("tag_start_")+tag->reason());return;
      }
      if (accepted_sample && !tag_applied && tag->locked()) {
        // Use this same accepted TEL as encoder and relative IMU origin.
        // Keep all raw motion checks and require new healthy samples before r.
        const auto &start=tag->pose();
        odom_cfg.x0=start.x; odom_cfg.y0=start.y; odom_cfg.yaw0=start.yaw;
        odom=Odometry(odom_cfg);
        if (!odom.update(t,status)) {fail("tag_start_baseline");return;}
        observer=GroundEstimator(o.estimator,vehicle,integer(config,"servo_sign",-1,1));
        neutral_ready_samples=0; operator_start=false;
        full_progress=cg_progress=path.start(); full_peak_cte=0;
        tag_applied=true; tag_lock_camera_time=tag->timestamp();
        events<<now()<<",tag_start_locked,"<<t.sequence<<','<<start.x<<','<<start.y
              <<','<<start.yaw<<','<<tag->count()<<'\n';
        std::cerr<<"AprilTag locked in route frame (m, deg): X="<<start.x<<" Y="<<start.y
                 <<" yaw="<<start.yaw*180/pi<<". Keep vehicle still.\n";
      }
    }
    const auto &raw_pose=odom.pose();
    Pose measurement=raw_pose;
    if(hse_control && accepted_sample){
      // Separate algebraic corridor check only. HSE2 consumes unmodified raw_pose.
      Pose guard_input=raw_pose;
      guard_input.travel*=HseCalibration::encoder;
      measurement=trial.update(t,guard_input,wire==WirePhase::WaitHealthy);
    }
    if (gain && accepted_sample && (!tag || tag_applied)) {
      observer.joseph=true;
      try {measurement=trial.update(t,raw_pose,wire==WirePhase::WaitHealthy);}
      catch(const std::exception &) {fail("stationary_gyro_invalid");return;}
    }
    if (accepted_sample && !observer.update(t,measurement,wire==WirePhase::WaitHealthy)) {
      fail("ground_estimator_invalid");return;
    }
    if(accepted_sample && geometry){
      if(!guard_origin_set){guard_origin=observer.pose();guard_origin_set=true;}
      calibrated_guard=guard_pose(observer.pose());
      calibrated_kin=guard_pose(observer.kinematic());
    }
    if(hse_control && accepted_sample && hse_valid) {
        const auto start=now();
        hse_valid=hse.update(t,raw_pose);
        pt.filter=now();
        const double us=(pt.filter-start)*1e6;
        if(!hse_valid){
          hse_has_fault=true;hse_fault_sample=t;hse_fault_pose=raw_pose;hse_fault_host=received;
          fail("hse2_bad_sample");return;
        }
        hse_previous=t;hse_has_previous=true;
        const auto &v=hse.pose;
        const auto &old=geometry?calibrated_guard:observer.pose();
        hse_log<<t.sequence<<','<<received<<','<<t.tx_ms<<','<<t.enc_ms<<','<<t.imu_ms
          <<','<<t.enc_sequence<<','<<t.imu_sequence<<','<<t.read_start_ms<<','<<t.read_end_ms
          <<','<<t.total_ticks<<','<<t.pwm<<','<<t.servo_deg<<','<<t.flags<<','<<t.calibration
          <<','<<t.gyro_dps<<','<<t.yaw_deg<<','<<raw_pose.r<<','<<raw_pose.yaw<<','<<t.speed
          <<','<<v.x<<','<<v.y<<','<<v.yaw<<','<<v.r<<','<<v.vy<<','<<hse.speed
          <<','<<hse.filtered_v<<','<<hse.bias<<','<<hse.rest<<','<<hse.rejected;
        for(double val:hse.nis)hse_log<<','<<val;
        hse_log<<','<<old.x<<','<<old.y<<','<<old.yaw<<','<<us<<','<<hse_control<<'\n';
        hse_diag<<t.sequence;
        for(int i=0;i<5;++i)hse_diag<<','<<hse.innovation[i]<<','<<hse.variance[i];
        for(int i=0;i<6;++i)for(int j=i;j<6;++j)hse_diag<<','<<hse.covariance()[i][j];
        hse_diag<<'\n';
        if(!hse_log||!hse_diag){hse_valid=false;fail("hse2_log_io");return;}
      }
    if(!hse_control)pt.filter=now();
    if(gain && accepted_sample && (!tag || tag_applied)) {
      if(shadow113 && valid113) {
        try {
          const double stamp=now();
          const bool prearm=wire==WirePhase::WaitHealthy;
          const auto corrected=heading113.update(t,raw_pose,prearm);
          valid113=shadow113->update(t,corrected,prearm);
          if(valid113) {
            const auto &filter=shadow113->filter;
            const auto &pose=filter.pose();
            out113<<t.sequence<<','<<t.enc_ms<<','<<t.imu_ms<<','<<stamp;
            if(rows113) out113<<','<<std::uint32_t(t.enc_ms-enc113)*.001
              <<','<<std::uint32_t(t.imu_ms-imu113)*.001<<','<<stamp-last_host113;
            else out113<<",,,";
            out113<<','<<pose.x<<','<<pose.y<<','<<pose.yaw<<','<<pose.travel<<','<<raw_pose.travel
              <<','<<raw_pose.yaw<<','<<corrected.yaw<<','<<raw_pose.r<<','<<corrected.r<<",1.013,0.973";
            for(int j:{1,2}) {
              if(filter.updates>j) out113<<','<<filter.innovation[j]<<','<<filter.nis[j];
              else out113<<",,";
            }
            out113<<'\n';
            last_host113=stamp; enc113=t.enc_ms; imu113=t.imu_ms;
            ++rows113;
            valid113=bool(out113);
          }
        } catch(const std::exception &) { valid113=false; }
        if(!valid113) std::cerr<<"V11.3 shadow unavailable; discard this comparison\n";
      }
      if(shadow112 && valid112) {
        valid112=shadow112->update(t,measurement,wire==WirePhase::WaitHealthy);
        if(valid112) {
          const auto &alt=shadow112->filter;
          const auto &p=alt.pose();
          out112<<t.sequence<<','<<t.enc_ms<<','<<t.imu_ms;
          for(int shift:{6,4,2,0}) out112<<','<<((t.calibration>>shift)&3);
          out112<<','<<p.x<<','<<p.y<<','<<p.yaw<<','<<p.travel<<',';
          if(alt.updates>=3) out112<<alt.nis[2];
          out112<<'\n';
          valid112=bool(out112);
        }
      }
      diag<<now()<<','<<t.sequence<<','<<t.enc_ms<<','<<t.imu_ms<<','<<t.calibration
          <<','<<raw_pose.r<<','<<measurement.r<<','<<trial.bias<<','<<raw_pose.yaw
          <<','<<measurement.yaw<<','<<observer.updates;
      for(int i=0;i<4;++i) {
        if(i<observer.updates) diag<<','<<observer.innovation[i]<<','<<observer.variance[i]<<','<<observer.nis[i];
        else diag<<",,,";
      }
      for(const auto &row:observer.covariance()) for(double v:row) diag<<','<<v;
      diag<<'\n';
      if(!diag){fail("ekf_log_error");return;}
    }
    const auto &observed=hse_control?hse.pose:observer.pose();
    // Start replay at the actual tag baseline. Pre-lock TEL stays in rx.log.
    if (!tag || tag_applied) states<<(full_route?received:now())<<','<<source<<','<<t.sequence<<','<<t.enc_ms<<','<<t.imu_ms
          <<','<<accepted_sample<<','<<status<<','<<observed.x<<','<<observed.y
          <<','<<observed.yaw<<','<<t.speed<<','<<observed.r<<','<<t.servo_deg
          <<','<<t.pwm<<','<<t.total_ticks<<','<<observed.vy
          <<','<<raw_pose.x<<','<<raw_pose.y<<','<<raw_pose.yaw<<','<<raw_pose.r
          <<','<<(geometry?calibrated_kin:observer.kinematic()).x<<','<<(geometry?calibrated_kin:observer.kinematic()).y
          <<','<<observer.ax()<<','<<observer.ay()<<'\n';
    if (!accepted_sample) {
      if(use_v80) estimator.clear();
      odometry_status=status;
      events<<now()<<",odometry_rejected,"<<t.sequence<<','<<t.enc_ms
            <<','<<t.imu_ms<<','<<status<<'\n';events.flush();
      if(speed_candidate) {bench_guard_detail="raw_speed_unverified";fail("bench_speed_count_or_output_guard");}
      else if (odom.faulted()) fail("pty_odometry_fault");
      return;
    }
    if(ground&&wire==WirePhase::Active&&
       (flow.phase()==TrackingPhase::Start||flow.phase()==TrackingPhase::Tracking)&&
       ground_yaw.update(t,r15_yaw015&&flow.phase()==TrackingPhase::Tracking,servo30&&flow.phase()==TrackingPhase::Tracking,fast_moving)) {
      bench_guard_detail="yaw_rate_sustained";
      events<<now()<<",bench_guard_detail,"<<t.sequence<<",yaw_rate_sustained,yaw_radps="
            <<t.gyro_dps*pi/180<<",limit_radps="
            <<(servo30&&flow.phase()==TrackingPhase::Tracking?(speed020?speed020_yaw_sustained:ground_full_tracking_yaw_rate_max):r15_yaw015&&flow.phase()==TrackingPhase::Tracking?ground_r15_tracking_yaw_rate_max:ground_sustained_yaw_rate_max)
            <<",consecutive="<<ground_yaw.streak<<'\n';
      events.flush();
      fail("bench_speed_count_or_output_guard");return;
    }
    if(count_guard) {
      if(ground&&(wire==WirePhase::WaitHealthy||wire==WirePhase::PostArm)&&
         (t.speed!=0||t.delta_ticks!=0||
          (bench_have_sample&&t.total_ticks!=bench_last.total_ticks))) {
        fail("ground_not_stationary_before_start");return;
      }
      if(bench_have_sample) {
        const double window=bench_window_speed(t,bench_last);
        bench_peak_window=std::max(bench_peak_window,std::abs(window));
        const bool post_stop_window=post_stop&&t.pwm==0&&t.servo_deg==75&&
          newer(bench_last.enc_ms,bench_stop_ack_ms)&&
          newer(bench_last.read_start_ms,bench_stop_ack_ms);
        if(!std::isfinite(window)||window<(post_stop_window?-.01:0)||window>=measured_cap) {
          bench_guard_detail="window_speed";
          events<<now()<<",bench_guard_detail,"<<t.sequence<<",window_speed,v40_or_interval="<<window<<'\n';events.flush();
          fail("bench_window_speed_guard");return;
        }
         if((wire==WirePhase::WaitHealthy||wire==WirePhase::PostArm)&&window>.01) {
          fail("bench_not_stationary");return;
        }
      }
      bench_last=t;bench_have_sample=true;
    }
    double model_vx=NAN;
    if(use_v80) {
      const auto e=estimator.update(t);
      model_vx=e.v80;
      velocity_log<<t.sequence<<','<<t.enc_ms<<','<<t.speed<<',';
      if(std::isfinite(model_vx)) velocity_log<<model_vx;
      velocity_log<<','<<e.valid<<','<<e.reset<<'\n';
      if(!full_route)velocity_log.flush();
      ensure(bool(velocity_log),"Velocity log failed");
      if(ground_speed_active&&std::isfinite(e.v80)) {
        bench_peak_v80=std::max(bench_peak_v80,std::abs(e.v80));
        if(e.v80>=measured_cap||e.v80<0) {
          bench_guard_detail="window80_speed";
          events<<now()<<",bench_guard_detail,"<<t.sequence<<",window80_speed,v80="<<e.v80<<'\n';
          events.flush();fail("bench_window_speed_guard");return;
        }
      }
      if(speed_candidate) {
        if(!ground_speed_windows_ok(e.v40,e.v80,isolated_speed,fast_moving)) {
          bench_guard_detail="raw_speed_unverified_or_repeated";
          events<<now()<<",bench_guard_detail,"<<t.sequence<<','<<bench_guard_detail
                <<",raw="<<t.speed<<",v40="<<e.v40<<",v80="<<e.v80
                <<",isolated="<<isolated_speed<<'\n';
          events.flush();fail("bench_speed_count_or_output_guard");return;
        }
        ++ground_speed_transients;
        events<<now()<<",ground_speed_transient,"<<t.sequence<<",raw="<<t.speed
              <<",v40="<<e.v40<<",v80="<<e.v80<<'\n';events.flush();
      }
      if(wire==WirePhase::WaitHealthy && !std::isfinite(model_vx)) {
        neutral_ready_samples=0;operator_start=false;
      }
    }
    // v40/v80 remain raw safety checks. Never feed them to HSE2 or mix into NMPC.
    if(hse_control)model_vx=hse.filtered_v;
    last_sample=full_route?received:now();
    const auto &pose=geometry?calibrated_guard:observer.pose();
    if(full_route) {
      CorridorEvidence primary,kin;
      const bool ok=ground_reference_pose_ok(guard_path,pose,full_progress,full_cte,&primary,corridor);
      if(!ok || (o.estimator!="legacy" && !ground_reference_pose_ok(
             guard_path,geometry?calibrated_kin:observer.kinematic(),cg_progress,cg_cte,&kin,corridor))) {
        const double fault_time=now();
        fail("ground_odometry_envelope"); // Send STOP before writing diagnostics.
        const auto &hit=ok?kin:primary;
        events<<fault_time<<",ground_reference_corridor_fault,"<<t.sequence<<",s="<<full_progress
              <<",travel="<<pose.travel<<",x="<<pose.x<<",y="<<pose.y<<'\n';
        summary<<std::setprecision(12)
               <<"corridor_fault_packet="<<t.sequence
               <<"\ncorridor_fault_source="<<(ok?"kinematic":o.estimator.c_str())
               <<"\ncorridor_fault_check="<<hit.reason
               <<"\ncorridor_candidate_s_m="<<hit.s
               <<"\ncorridor_distance_m="<<hit.distance
               <<"\ncorridor_travel_error_m="<<hit.travel_error
               <<"\ncorridor_yaw_error_rad="<<hit.yaw_error
               <<"\ncorridor_primary_yaw_error_rad="<<primary.yaw_error
               <<"\ncorridor_servo_cmd_deg="<<t.servo_deg
               <<"\ncorridor_gyro_dps="<<t.gyro_dps<<'\n';
        events.flush();return;
      }
      if(hse_env && hse_inside){
        CorridorEvidence evidence;
        hse_inside=ground_reference_pose_ok(guard_path,hse.pose,hse_progress,hse_cte,&evidence,corridor);
        if(hse_inside)peak_hse_cte=std::max(peak_hse_cte,hse_cte);
        if(!hse_inside){
          if(hse_control)fail("hse2_odometry_envelope");
          summary<<"hse2_first_exit_seq="<<t.sequence<<"\nhse2_first_exit_reason="<<evidence.reason
                 <<"\nhse2_exit_distance_m="<<evidence.distance<<"\nhse2_exit_yaw_rad="<<evidence.yaw_error<<"\n";
          if(hse_control)return;
        }
      }
      full_peak_cte=std::max(full_peak_cte,full_cte);
    }
    if(ground&&!full_route&&(!(arc_corridor?ground_arc_pose_ok(pose,initial[4],initial[5],initial[2],arc_radius,route_travel_limit):
                   first_ground_pose_ok(pose,initial[4],initial[5],initial[2],short_route?route_travel_limit:.25))||
                (short_route&&pose.travel>route_travel_limit))) {
      fail("ground_odometry_envelope");return;
    }
    if(post_stop&&t.speed<0) {
      ++bench_stop_recoil_samples;
      events<<now()<<",bench_stop_recoil,"<<t.sequence<<','<<t.speed<<','<<t.delta_ticks<<'\n';
      events.flush();
    }
    // Extra STOP confirmation uses full encoder windows after STOP ACK.
    // The generic lifecycle can reach Stopped one sample earlier: retain
    // the disarmed transport until this independent condition also holds.
    // Apply the same policy in operator-gated PTY rehearsal.
    if(operator_gate && stop_ack &&
       (flow.phase()==TrackingPhase::Stop||flow.phase()==TrackingPhase::Stopped)) {
      if(now()-sent>2){fail("bench_stop_count_not_confirmed");return;}
      if(newer(t.enc_ms,bench_stop_ack_ms)&&newer(t.read_start_ms,bench_stop_ack_ms)) {
        const bool fresh=!bench_stop_have_sample||
          (newer(t.sequence,bench_stop_last.sequence)&&
           newer(t.enc_sequence,bench_stop_last.enc_sequence)&&
           newer(t.imu_sequence,bench_stop_last.imu_sequence)&&
           newer(t.enc_ms,bench_stop_last.enc_ms)&&
           newer(t.imu_ms,bench_stop_last.imu_ms));
        if(fresh) {
          const bool zero_window=bench_stop_have_sample&&
            t.enc_ms-bench_stop_last.enc_ms<=100&&t.imu_ms-bench_stop_last.imu_ms<=100&&
            t.total_ticks==bench_stop_last.total_ticks;
          const bool zero_output=t.enc_interval_ms>0&&t.enc_interval_ms<=100&&
            t.speed==0&&t.delta_ticks==0&&t.pwm==0&&t.servo_deg==75&&
            std::abs(raw_pose.r)<=.1;
          bench_stop_stable=zero_window&&zero_output?bench_stop_stable+1:0;
          bench_stop_last=t;bench_stop_have_sample=true;
          events<<now()<<",bench_stop_count_sample,"<<t.sequence<<','<<bench_stop_stable<<'\n';
          events.flush();
        } else bench_stop_stable=0;
      }
    }
    if (neutral && (std::abs(t.speed)>.01 || t.pwm!=0 ||
        t.servo_deg!=75 || std::abs(pose.r)>.1)) {
      fail("neutral_motion_or_output");return;
    }
    if (wire==WirePhase::WaitHealthy && after(t)) {
      if (!aligned(pose)||pose.vx>.02||std::abs(raw_pose.r)>.1||
          t.servo_deg!=75||t.pwm!=0) {
        fail("pty_arm_pose");return;
      }
      if ((tag && !tag_applied) || !observer.ready() || !trial.ready()) return;
      if(hse_hardware && !hse_clock.ready){
        if(!hse_clock.add(t.enc_ms,received)){fail("hse2_prearm_clock");return;}
        if(!hse_clock.ready)return;
        events<<now()<<",hse2_clock_screen,0,"<<hse_clock.ppm<<'\n';events.flush();
        std::cerr<<"HSE2 live clock screen "<<hse_clock.ppm<<" ppm | keep stationary.\n";
      }
      if(hse_hardware && (!hse.rest || hse.rejected))return;
      if (sync_guard && neutral_ready_samples<3) {
        ++neutral_ready_samples;
        if (neutral_ready_samples<3) return;
        if (operator_gate) {
          events<<now()<<",operator_ready,0\n";events.flush();
          std::cerr<<(o.tracking_ground_test?"Clear ground only":
                       o.ground_rehearsal?"Ground PTY rehearsal":
                       bench?"Raised wheels only":"PTY bench rehearsal")
                   <<" ready: press r to ARM, q to abort.\n";
        }
      }
      if (use_v80 && (!std::isfinite(model_vx) || std::abs(model_vx)>.01)) return;
      if (operator_gate && !operator_start) return;
      if (operator_stop || interrupted) {fail("operator_abort");return;}
      if (tag) {
        if (!tag->poll(now()) || !tag->healthy(now())) {fail("tag_start_lost_before_arm");return;}
        tag_arm_age=tag->age(now());
        tag->stop(); // no camera feedback during RUN
      }
      emit("ARM",0,75);wire=WirePhase::ArmAck;
    } else if (wire==WirePhase::PostArm && after(t)) {
      if (neutral_only_test) {
        slots.begin(t,now());selected_arrival=now();
      } else if (!flow.begin_after_arm(t,hse_control?hse.pose:pose,now(),model_vx)) {
        fail(flow.reason().empty()?"pty_start_rejected":flow.reason());return;
      }
      if (hil) {
        virtual_pose=pose;virtual_enc_ms=t.enc_ms;
        virtual_speed=0;virtual_servo=75;virtual_have_ack=false;
      }
      wire=WirePhase::Active;next_send=now();
    } else if (wire==WirePhase::Active) {
      if (neutral_only_test) {
        const double arrival=now();
        if (neutral_stopping) {
          if (neutral_acked && newer(t.enc_ms,neutral_ack_ms) &&
              newer(t.read_start_ms,neutral_ack_ms)) {
            if (++neutral_stable>=3) {
              stationary=true;port.stop_confirmed=true;wire=WirePhase::Done;
            }
          }
          return;
        }
        const auto selected=slots.classify(t,arrival);
        if (selected==TrackingSlots::Sample::Invalid) {
          ++missed_slots;fail("neutral_slot_invalid");return;
        }
        if (selected==TrackingSlots::Sample::Early) {
          ++intermediate_samples;return;
        }
        if (!neutral_acked || !newer(t.enc_ms,neutral_ack_ms) ||
            !newer(t.read_start_ms,neutral_ack_ms)) {
          fail("neutral_feedback_not_post_ack");return;
        }
        max_slot_late_ms=std::max(max_slot_late_ms,
            (slots.lateness(arrival)-session.period())*1000);
        max_abs_slot_error_ms=std::max(max_abs_slot_error_ms,
            std::abs(slots.lateness(arrival)-session.period())*1000);
        slots.advance(t,arrival);
        selected_arrival=arrival;neutral_acked=false;
        ++neutral_transitions;
        events<<arrival<<",neutral_feedback_slot,"<<slots.index()<<'\n';events.flush();
        return;
      }
      const auto phase_before=flow.phase();
      pt.decision=now();
      const auto arrival=full_route?received:pt.decision;
      Telemetry feedback_sample=t;
      Pose feedback_pose=hse_control?hse.pose:pose;
      if (hil) {
        // Keep physical timestamps and health. Synthetic state is isolated
        // from odometry and actual output checks above. Do not treat an
        // ACK as evidence that a physical non-neutral command was executed.
        const double dt=(t.enc_ms-virtual_enc_ms)*.001;
        virtual_enc_ms=t.enc_ms;
        if (virtual_have_ack && newer(t.enc_ms,virtual_ack_ms) &&
            newer(t.read_start_ms,virtual_ack_ms)) {
          virtual_pose.vx=virtual_speed;
          virtual_pose.r=virtual_speed*std::tan(wheel_angle(virtual_servo,virtual_servo_sign))/.25;
          feedback_sample.servo_deg=virtual_servo;
        } else {
          feedback_sample.servo_deg=75;
        }
        virtual_pose.x+=virtual_pose.vx*dt*std::cos(virtual_pose.yaw+.5*virtual_pose.r*dt);
        virtual_pose.y+=virtual_pose.vx*dt*std::sin(virtual_pose.yaw+.5*virtual_pose.r*dt);
        virtual_pose.yaw+=virtual_pose.r*dt;
        virtual_pose.travel+=virtual_pose.vx*dt;
        feedback_sample.speed=virtual_pose.vx;
        feedback_sample.gyro_dps=virtual_pose.r*180/pi;
        feedback_pose=virtual_pose;
      }
      const auto before_transitions=flow.transitions();
      if (phase_before==TrackingPhase::Tracking && slots.active()) {
        // Safety checks still apply to intermediate samples. A sample at
        // a missed slot cannot update the critic or restart the epoch.
        if (feedback_sample.speed<tracking_floor) {fail("tracking_speed_outside_domain");return;}
        pt.deadline=slots.due()+session.period()+.025;
        const auto selected=slots.classify(t,arrival);
        if (selected==TrackingSlots::Sample::Invalid) {
          ++missed_slots;fail("tracking_slot_sample_invalid");return;
        }
        if (selected==TrackingSlots::Sample::Early) ++intermediate_samples;
      }
      const auto before_servo_waits=flow.startup_servo_waits();
      if(full_route && processing_overdue(phase_before,slots,now())){
        ++missed_slots;fail("tracking_processing_deadline");return;
      }
      // ACK and TEL may share one read. The lifecycle uses processing
      // time to stay monotonic. The schedule and freshness use receive time.
      flow.feedback(feedback_sample,feedback_pose,full_route?now():arrival,tracking_runs>=o.tracking_pty_steps,model_vx);
      pt.feedback=now();
      if(flow.startup_servo_waits()!=before_servo_waits ||
          (phase_before==TrackingPhase::Start&&flow.reason()=="startup_servo_mismatch")) {
        events<<arrival<<','<<(flow.startup_servo_waits()!=before_servo_waits?
            "startup_servo_wait":"startup_servo_mismatch_detail")<<','<<t.sequence
            <<",expected="<<flow.startup_servo()<<",reported="<<t.servo_deg<<'\n';
        events.flush();
      }
      if (flow.transitions()!=before_transitions) {
        max_slot_late_ms=std::max(max_slot_late_ms,(slots.lateness(arrival)-session.period())*1000);
        max_abs_slot_error_ms=std::max(max_abs_slot_error_ms,
            std::abs(slots.lateness(arrival)-session.period())*1000);
        slots.advance(t,arrival);
        selected_time=&pt;selected_arrival=arrival;
        const auto &u=flow.last_update();
        transitions<<arrival<<','<<source<<','<<flow.transitions()<<','
          <<flow.feedback_command_seq()<<','<<flow.proposal_encoder_ms()<<','<<t.enc_ms
          <<','<<flow.proposal_imu_ms()<<','<<t.imu_ms<<','<<flow.feedback_ack_ms()
          <<','<<session.reward()<<','<<u.td<<','<<u.actor_step_norm<<','<<u.critic_step_norm
          <<','<<u.batch_size<<','<<session.actor_updates()<<','<<session.critic_updates()
          <<','<<flow.last_feedback_ms()<<','<<u.observe_total_ms<<','<<u.actor_update_ms
          <<','<<u.critic_evaluate_ms<<','<<u.critic_update_ms
          <<','<<feedback_pose.x<<','<<feedback_pose.y<<','<<feedback_pose.yaw
          <<','<<(use_v80?model_vx:feedback_pose.vx)<<','<<feedback_pose.r;
        for(double v:session.next_error())transitions<<','<<v;
        // Preserve the actual advantage vector and its original transition IDs.
        // Horizon=1 uses TD directly rather than populating Returns.
        if(u.batch_size) {
          transitions<<','<<(actor_batch_end_transition+1)<<',';
          if(u.returns.advantages.empty() && u.batch_size==1) transitions<<u.td;
          else for(std::size_t j=0;j<u.returns.advantages.size();++j) {
            if(j) transitions<<';';
            transitions<<u.returns.advantages[j];
          }
          actor_batch_end_transition=flow.transitions();
        } else transitions<<",,";
        transitions<<'\n';transitions.flush();
        ensure(bool(transitions),"Transition log failed");
        ++logged_transitions;
        events<<arrival<<",tracking_feedback_slot,"<<slots.index()<<'\n';events.flush();
      }
      if (flow.phase()==TrackingPhase::Fault) {fail(flow.reason());return;}
      if (phase_before==TrackingPhase::Start && flow.phase()==TrackingPhase::Tracking) {
        if (!aligned(feedback_pose)) {fail("pty_handoff_alignment");return;}
        events<<now()<<",tracking_entered,"<<t.sequence<<'\n';events.flush();
        slots.begin(t,arrival);selected_time=&pt;
        selected_arrival=arrival;
      }
      if (flow.phase()==TrackingPhase::Stopped) {
        if(operator_gate&&bench_stop_stable<3) {
          if(!bench_stop_wait_logged) {
            events<<now()<<",bench_stop_wait_counts,"<<t.sequence<<','<<bench_stop_stable<<'\n';
            events.flush();bench_stop_wait_logged=true;
          }
          return;
        }
        stationary=true;port.stop_confirmed=true;wire=WirePhase::Done;
      }
    }
  };
  port.sequence=UINT32_MAX;
  emit("STOP",0,75);
  try {
    double previous_loop=now();
    while (wire!=WirePhase::Done) {
      const double loop_now=now();
      if(loop_now-previous_loop>.010)trace_rx("loop_gap",(loop_now-previous_loop)*1000);
      previous_loop=loop_now;
      if (wire==WirePhase::FaultAck && now()-sent>.1) {
        if (fault_stop_attempts>=2) break;
        ++fault_stop_attempts;emit("STOP",0,75);
      }
      if (wire==WirePhase::FaultSettling && now()-fault_stop_acked_at>2) break;
      if (!faulting()) {
        check_operator();
        if (operator_stop) fail("operator_abort");
        else if (interrupted || now()>o.duration) fail("pty_test_timeout_or_interrupt");
        else if (operator_gate&&stop_ack&&flow.phase()==TrackingPhase::Stopped&&
                 now()-sent>2)fail("bench_stop_count_not_confirmed");
        else if ((bench||allow_steering)&&bench_arm_time>=0&&now()-bench_arm_time>=active_limit&&
                 flow.phase()!=TrackingPhase::Stop&&flow.phase()!=TrackingPhase::Stopped)
          fail("bench_active_timeout");
        else if (sync_guard && wire==WirePhase::Sync && now()-sent>.1 &&
                 sync_attempts<3) {
          ++sync_attempts;emit("STOP",0,75);
        } else if ((wire==WirePhase::Sync || wire==WirePhase::ArmAck) &&
                 now()-sent>.1) fail("pty_initial_ack_timeout");
        else if (wire!=WirePhase::Sync && wire!=WirePhase::ArmAck &&
                 now()-last_sample>.12) fail("pty_telemetry_timeout");
      }
      pollfd fd{port.fd,POLLIN,0};
      const double poll_begin=now();
      int ready=::poll(&fd,1,2);
      const double poll_ms=(now()-poll_begin)*1000;
      if(ready>0||poll_ms>10.)trace_rx("poll",poll_ms);
      if (ready<0 && errno==EINTR) continue;
      ensure(ready>=0 && !(fd.revents&(POLLERR|POLLHUP|POLLNVAL)),"PTY disconnected");
      if (fd.revents&POLLIN) {
        char data[1024];const double read_begin=now();
        auto n=::read(port.fd,data,sizeof(data));
        const double received=now();
        trace_rx("read",(now()-read_begin)*1000,n>0?static_cast<std::size_t>(n):0);
        if (n<0 && (errno==EAGAIN||errno==EINTR)) continue;
        ensure(n>0,"PTY read failed");
        const double log_begin=now();
        raw.write(data,n);
        if(!full_route)raw.flush();
        trace_rx("raw_write",(now()-log_begin)*1000,static_cast<std::size_t>(n));
        ensure(bool(raw),"Raw UART log failed");
        for (ssize_t i=0;i<n && wire!=WirePhase::Done;++i) {
          const char c=data[i];
          if (c=='\n') {
            const bool valid=!overflow;
            std::string frame;frame.swap(buffer);overflow=false;
            check_operator();
            if (!faulting() && operator_stop) fail("operator_abort");
            else if (interrupted && !faulting())
              fail("pty_test_timeout_or_interrupt");
            if (valid) {
              const double frame_begin=now();
              trace_rx("frame_begin",0.,frame.size());
              consume(frame,received);
              trace_rx("frame_end",(now()-frame_begin)*1000,frame.size());
            }
            else if(use_v80) {
              estimator.clear();
              if(!faulting() && wire!=WirePhase::Done) fail("bench_velocity_frame_overflow");
            }
          } else if (c!='\r' && !overflow) {
            if (buffer.size()<512) buffer+=c;
            else {buffer.clear();overflow=true;}
          }
        }
      }
      if (wire!=WirePhase::Active) continue;
      check_operator();
      if (operator_stop) {fail("operator_abort");continue;}
      if (interrupted || now()>o.duration) {
        fail("pty_test_timeout_or_interrupt");continue;
      }
      if (neutral_only_test) {
        if (neutral_wait_ack && now()-sent>.1) {
          fail("neutral_ack_timeout");continue;
        }
        if (neutral_stopping) {
          if (now()-neutral_stop_begin>2) fail("neutral_stop_timeout");
          continue;
        }
        if (neutral_transitions>=o.tracking_pty_steps) {
          neutral_stopping=true;neutral_stop_begin=now();
          neutral_wait_ack=true;neutral_acked=false;
          emit("STOP",0,75);continue;
        }
        if (slots.expired(now())) {
          ++missed_slots;fail("neutral_slot_deadline");continue;
        }
        if (slots.admit(now())) {
          if (!slots.mark_sent(now())) {
            fail("neutral_send_deadline");continue;
          }
          neutral_wait_ack=true;neutral_acked=false;
          emit("RUN",0,75);++tracking_runs;
        }
        continue;
      }
      flow.tick(now());
      if (flow.phase()==TrackingPhase::Fault) {fail(flow.reason());continue;}
      if (flow.finished() && flow.phase()==TrackingPhase::Tracking) {
        if(full_route) {
          const auto &p=geometry?calibrated_guard:observer.pose();
          const auto &goal=path.rows().back().state;
          goal_check.checked=true;
          goal_check.controller_reached=session.reached()||flow.proposal().reached;
          goal_check.require_hse=hse_control;
          goal_check.guard=goal_evidence(path.end(),full_progress,full_cte,
                                        std::hypot(p.x-goal[4],p.y-goal[5]));
          if(hse_control) goal_check.hse=goal_evidence(path.end(),hse_progress,hse_cte,
                                        std::hypot(hse.pose.x-goal[4],hse.pose.y-goal[5]));
          route_goal_reached=goal_check.verified();
          if(!route_goal_reached){fail("full_route_goal_not_verified");continue;}
          events<<now()<<",full_route_goal,"<<flow.transitions()<<','<<full_progress<<'\n';events.flush();
        }
        if(short_route) {
          const auto &p=odom.pose();
          const double along=(p.x-initial[4])*std::cos(initial[2])+
                             (p.y-initial[5])*std::sin(initial[2]);
          const double lateral=-(p.x-initial[4])*std::sin(initial[2])+
                                 (p.y-initial[5])*std::cos(initial[2]);
          const double progress=arc?arc_radius*std::atan2(along,arc_radius-lateral):along;
          const double arc_cte=arc?std::abs(std::hypot(along,arc_radius-lateral)-arc_radius):0.0;
          route_goal_reached=(session.reached()||flow.proposal().reached)&&
               progress>=route_length-.03-1e-8&&(!arc||arc_cte<=.02);
          if(!route_goal_reached){fail("short_route_step_limit");continue;}
          events<<now()<<",short_route_goal,"<<flow.transitions()<<','<<progress<<'\n';
          events.flush();
        }
        const auto seq=port.sequence+1;
        if (!flow.stop_sent(seq,now())) {fail("pty_stop_rejected");continue;}
        emit("STOP",0,75);continue;
      }
      if (flow.phase()==TrackingPhase::Tracking && slots.expired(now())) {
        trace_rx("slot_deadline");
        ++missed_slots;fail("tracking_slot_deadline");continue;
      }
      if (flow.phase()==TrackingPhase::Start && now()+1e-9>=next_send &&
          flow.startup_sent(port.sequence+1,now())) {
        emit("RUN",flow.startup_request(),flow.startup_servo());
        if(curve_startup) {events<<now()<<",curve_startup_servo,"<<flow.startup_servo()<<'\n';events.flush();}
        ++startup_runs;next_send=now()+session.period();
      } else if (flow.phase()==TrackingPhase::Tracking && slots.admit(now())) {
        const auto begin=now();
        if(full_route && begin-selected_arrival>session.period()*.5625){
          fail("tracking_sample_stale");continue;
        }
        const auto count_before=flow.proposal_count();
        if(selected_time)selected_time->solve_start=begin;
        const bool proposed=flow.propose(begin);
        if(selected_time)selected_time->solve_end=now();
        const double proposal_ms=(now()-begin)*1000;
        if (flow.proposal_count()!=count_before) {
          const auto &step=flow.proposal();
          const auto &sample=flow.selected_sample();
          if (full_route && (!step.success || step.retry.attempts>1) && !step.reached) {
            CapturedSolve captured;
            captured.proposal=flow.proposal_count();
            captured.packet=sample.sequence;
            captured.proposal_ms=proposal_ms;
            captured.exceeded=step.retry.exceeded_budget;
            captured.skipped=step.retry.skipped_budget;
            captured.attempts=step.solver_attempts;
            if (!step.success) { terminal_solve=std::move(captured); saw_terminal_solve=true; }
            else if(recovered_solves.size()<16) recovered_solves.push_back(std::move(captured));
            else ++dropped_solves;
          }
          controls<<begin<<','<<source<<','<<flow.proposal_count()<<','<<port.sequence+1
            <<','<<sample.sequence<<','<<sample.enc_ms<<','<<sample.imu_ms
            <<','<<step.success<<','<<step.reached<<','<<step.command.clipped
            <<','<<step.progress<<','<<step.cte<<','<<step.solve_ms<<','<<step.retry.attempts
            <<','<<step.retry.final_status<<','<<step.retry.max_violation<<','<<proposal_ms;
          if(step.success)controls<<','<<step.command.speed<<','<<step.command.servo;
          else controls<<",,";
          auto vector=[&](const std::vector<double> &v,std::size_t n) {
            for(std::size_t i=0;i<n;++i) {controls<<',';if(i<v.size())controls<<v[i];}
          };
          for(const auto *v:{&step.state,&step.reference,&step.error,&step.q})
            vector(*v,6);
          vector(step.r,2);vector(step.p,6);vector(step.control,2);vector(step.applied,2);
          vector(step.mu,8);vector(step.sigma,8);vector(step.latent,8);
          controls<<'\n';controls.flush();
          ensure(bool(controls),"Control log failed");++logged_proposals;
        }
        if (!proposed) {
          if (flow.phase()==TrackingPhase::Fault) fail(flow.reason());
          continue;
        }
        max_proposal_ms=std::max(max_proposal_ms,proposal_ms);
        if(full_route&&std::abs(flow.proposal().progress-full_progress)>.05) {
          fail("full_route_projection_mismatch");continue;
        }
        const auto command=flow.proposal().command;
        if((bench||use_v80)&&(!bench_command_ok(command.speed,command.servo,allow_steering,wide,servo25,servo30,full_speed010,speed020)||
            (slow&&command.speed>.0699+1e-9))) {
          fail("bench_command_limit");continue;
        }
        // Include the preceding feedback/learning and all proposal work.
        // Reserve the existing 20 ms serial write window, not only solve time.
        check_operator();
        if (operator_stop) {fail("operator_abort");continue;}
        const double ready=now();
        max_compute_ms=std::max(max_compute_ms,(ready-selected_arrival)*1000);
        if (interrupted || ready>=o.duration ||
            ready-selected_arrival>=session.period()-.02 ||
            ready>=slots.due()+session.period()-.02) {
          ++missed_slots;fail("tracking_compute_deadline");continue;
        }
        if (!slots.mark_sent(ready) || !flow.tracking_sent(port.sequence+1,ready)) {
          ++missed_slots;fail("pty_tracking_send_rejected");continue;
        }
        events<<begin<<",tracking_proposal_slot,"<<slots.index()<<'\n';
        emit("RUN",command.speed,command.servo);
        ++tracking_runs;
        const double written=std::chrono::duration<double>(port.last_write-origin).count();
        if(selected_time)selected_time->tx=written;
        if(full_route && written>=std::min(selected_arrival,slots.due())+session.period()){
          ++missed_slots;fail("tracking_tx_deadline");continue;
        }

      }
      if (flow.phase()==TrackingPhase::Fault) fail(flow.reason());
    }
  } catch (const std::exception &e) {
    reason=std::string("pty_exception:")+e.what();
    flow.fault(reason);
    try {emit("STOP",0,75);} catch (...) {}
  }
  session.cancel();
  bool csv_ok=true;
  if (full_route) {
    bool trace_ok=true;
    try {
      std::ofstream trace(o.output+"/solver_attempts.csv");
      ensure(bool(trace),"Cannot open solver attempt index");
      trace<<std::setprecision(17)<<"proposal,packet,attempt,proposal_ms,attempt_ms,status_code,max_violation,success,exceeded_budget,skipped_budget,case_file,status_file\n";
      auto save_attempts=[&](const CapturedSolve &row) {
        for(std::size_t j=0;j<row.attempts.size();++j) {
          const auto &a=row.attempts[j];
          const auto stem=std::string("solver_case_")+std::to_string(row.proposal)+"_"+std::to_string(j+1);
          write_numbers(o.output+"/"+stem+".txt","NMPC_SOLVER_CASE_V1159",a.input);
          std::ofstream status(o.output+"/"+stem+".status.txt");
          status<<a.status<<'\n';status.flush();
          ensure(bool(status),"Cannot save solver status");
          trace<<row.proposal<<','<<row.packet<<','<<j+1<<','<<row.proposal_ms<<','<<a.elapsed_ms
               <<','<<a.code<<','<<a.violation<<','<<a.success<<','<<row.exceeded<<','<<row.skipped
               <<','<<stem<<".txt,"<<stem<<".status.txt\n";
        }
      };
      for(const auto &row:recovered_solves)save_attempts(row);
      if(saw_terminal_solve)save_attempts(terminal_solve);
      trace.flush();ensure(bool(trace),"Cannot save solver index");
    } catch(const std::exception &e) {
      trace_ok=false;std::cerr<<"Solver evidence incomplete: "<<e.what()<<'\n';
    }
    summary<<"v1159_solver_trace_ok="<<trace_ok<<"\nv1159_solver_trace_dropped="<<dropped_solves
           <<"\nv1159_solver_qp_max_iter=100\n";
    csv_ok=csv_ok&&trace_ok;
  }
  if(hse_has_fault){
    std::ofstream detail(o.output+"/hse2_fault.csv");
    detail<<std::setprecision(17)
          <<"reason,host_s,seq,tx_ms,enc_ms,imu_ms,enc_seq,imu_seq,read_start_ms,read_end_ms,ticks,delta_ticks,pwm,servo,flags,calibration,gyro_dps,heading_deg,speed,raw_x,raw_y,raw_yaw,raw_r,raw_vx,raw_travel,raw_vy,previous_valid,previous_seq,previous_enc_ms,previous_imu_ms\n";
    const auto &t=hse_fault_sample;const auto &p=hse_fault_pose;
    detail<<hse.fault_reason<<','<<hse_fault_host<<','<<t.sequence<<','<<t.tx_ms<<','<<t.enc_ms<<','<<t.imu_ms
          <<','<<t.enc_sequence<<','<<t.imu_sequence<<','<<t.read_start_ms<<','<<t.read_end_ms
          <<','<<t.total_ticks<<','<<t.delta_ticks<<','<<t.pwm<<','<<t.servo_deg<<','<<t.flags<<','<<t.calibration
          <<','<<t.gyro_dps<<','<<t.yaw_deg<<','<<t.speed<<','<<p.x<<','<<p.y<<','<<p.yaw<<','<<p.r
          <<','<<p.vx<<','<<p.travel<<','<<p.vy<<','<<hse_has_previous<<','<<hse_previous.sequence
          <<','<<hse_previous.enc_ms<<','<<hse_previous.imu_ms<<'\n';
    detail.flush();
    csv_ok=csv_ok&&bool(detail);
  }
  for(auto f:{&states,&controls,&transitions,&velocity_log,&diag,&hse_log,&hse_diag})
    if(!f->finish())csv_ok=false;
  if(full_route){
    timing_ok=write_packet_times(o.output+"/packet_times.csv",timing)&&timing_ok;
    summary<<"packet_times_ok="<<timing_ok<<"\ndeferred_csv_ok="<<csv_ok<<'\n';
  }
  raw.flush();
  if(use_v80)velocity_log.flush();
  bool rx_timing_written=false;
  if(full_route) {
    std::ofstream timing_log(o.output+"/rx_timing.csv");
    timing_log<<std::setprecision(17)
      <<"host_s,event,elapsed_ms,bytes,slot,slot_due_s,waiting,command_seq,packet_seq,enc_ms,imu_ms\n";
    const auto start=rx_timing_count>rx_timing.size()?rx_timing_count-rx_timing.size():0;
    for(auto i=start;i<rx_timing_count;++i) {
      const auto &r=rx_timing[i%rx_timing.size()];
      timing_log<<r.host_s<<','<<r.event<<','<<r.elapsed_ms<<','<<r.bytes<<','
        <<r.slot<<','<<r.slot_due_s<<','<<r.waiting<<','<<r.command<<','
        <<r.packet<<','<<r.enc_ms<<','<<r.imu_ms<<'\n';
    }
    timing_log.flush();
    rx_timing_written=bool(timing_log);
  }
  write_numbers(o.output+"/final.model","AC_MODEL_V1",session.model());
  if (tag) {
    summary<<std::setprecision(15)<<"tag_start_applied="<<tag_applied
           <<"\ntag_camera_ip="<<o.tag_ip<<"\ntag_id="<<tag->id
           <<"\ntag_lock_camera_s="<<tag_lock_camera_time
           <<"\ntag_arm_age_s="<<tag_arm_age<<'\n';
    if (tag_applied)
      summary<<"tag_start_camera_x_m="<<odom_cfg.x0+tag->dx
             <<"\ntag_start_camera_y_m="<<odom_cfg.y0+tag->dy<<'\n';
  }
  if (tag_applied || o.manual_start) {
    const double dx=odom_cfg.x0-initial[4], dy=odom_cfg.y0-initial[5];
    summary<<std::setprecision(15)<<"initial_pose_source="<<(o.manual_start?"manual":"tag")
           <<"\ninitial_x_m="<<odom_cfg.x0<<"\ninitial_y_m="<<odom_cfg.y0
           <<"\ninitial_yaw_rad="<<odom_cfg.yaw0
           <<"\ninitial_ey_m="<<-dx*std::sin(initial[2])+dy*std::cos(initial[2])
           <<"\ninitial_pos_error_m="<<std::hypot(dx,dy)
           <<"\ninitial_yaw_error_deg="<<(odom_cfg.yaw0-initial[2])*180/pi<<'\n';
  }
  summary<<std::setprecision(6);
  if(gain) summary<<"heading_scale="<<trial.scale<<"\ngyro_bias_rad_s="<<trial.bias
    <<"\ngyro_samples="<<trial.samples<<"\ngyro_mean="<<trial.mean<<"\ngyro_sd="<<trial.sd()
    <<"\nv11_verified=1\njoseph=1\n";
  if(scale112) {
    out112.flush();
    summary<<"shadow112_valid="<<(valid112 && bool(out112))<<"\nshadow112_scale="<<scale112
           <<"\nshadow112_lr_m=0.11\nshadow112_lf_m=0.14\nshadow112_imu_x_m=-0.05\nshadow112_imu_y_m=-0.05\n";
  }
  if(hse_env){
      hse_log.flush();
      summary<<"hse2_mode="<<hse_mode<<"\nhse2_valid="<<(hse.rows&&hse_valid&&bool(hse_log))
             <<"\nhse2_rows="<<hse.rows<<"\nhse2_imu_newer_rows="<<hse.imu_newer_rows
             <<"\nhse2_fault_detail="<<hse.fault_reason<<"\nhse2_fault_packet="<<(hse_has_fault?hse_fault_sample.sequence:0)
             <<"\nhse2_inside="<<hse_inside<<"\nhse2_zero_rows="<<hse.zero_rows
             <<"\nhse2_control="<<hse_control<<"\nhse2_control_speed=HSE2\n"
             <<"hse2_geometry="<<(geometry?"V1155C":"off")<<"\n"
             <<"hse2_geometry_tag_origin="<<(geometry&&o.manual_start)<<"\n"
             <<"hse2_geometry_scale="<<std::setprecision(12)<<(geometry?HseGeometry::scale:1.)<<"\n"
             <<"hse2_geometry_turn_m="<<(geometry?HseGeometry::turn:0.)<<"\n"
             <<"hse2_hardware="<<hse_hardware<<"\nhse2_clock_screen="<<hse_clock.ready
             <<"\nhse2_clock_samples="<<hse_clock.samples<<"\nhse2_clock_ppm="<<hse_clock.ppm<<"\n";
    }
  if(enable113) {
    out113.flush();
    summary<<"shadow113_valid="<<(rows113 && valid113 && bool(out113))
           <<"\nshadow113_rows="<<rows113<<"\nshadow113_heading_scale=1.013\nshadow113_encoder_scale=0.973"
           <<"\nshadow113_lf_m=0.14\nshadow113_lr_m=0.11\nshadow113_adaptive=0\nshadow113_control=0\n";
  }
  if(full_route)summary<<"tracking_corridor_limit_m="<<corridor_limit(corridor)
                       <<"\nhse2_peak_accepted_cte_m="<<peak_hse_cte<<'\n';
  summary<<"servo_mapping="<<(lut1155?"V1155A":"legacy")<<"\n";
  summary<<"state_estimator="<<(hse_control?"hse2":o.estimator.c_str())
         <<"\nrear_to_cg_m="<<guard_vehicle[5]
         <<"\nimu_offset_x_m="<<GroundEstimator::imu_x
         <<"\nimu_offset_y_m="<<GroundEstimator::imu_y
         <<"\naccel_updates="<<observer.accel_updates()
         <<"\naccel_bias_x="<<observer.bias_x()<<"\naccel_bias_y="<<observer.bias_y()
         <<"\ntest_only=1\nmode="<<o.mode
         <<"\nadaptive_ground="<<o.confirm_adaptive_ground
         <<"\nstate_source="<<source
         <<"\nlogged_proposals="<<logged_proposals
         <<"\nlogged_transitions="<<logged_transitions
         <<"\nrequested_tracking_steps="<<o.tracking_pty_steps
         <<"\nbench_velocity_window_ms="<<(use_v80?80:10)
         <<"\nbench_steering_enabled="<<allow_steering
         <<"\nground_steering_20deg="<<(wide&&!servo25)
         <<"\nground_servo25="<<(servo25&&!servo30)
         <<"\nground_servo30_yaw2x="<<servo30
         <<"\nground_vmin025="<<o.ground_vmin025
         <<"\nground_vref010="<<(full_speed010&&!speed020)
         <<"\nground_vref020="<<speed020
         <<"\ntracking_prediction_vx030="<<o.ground_vx_upper030
         <<"\ntracking_state_upper_mps="<<state_ceiling
         <<"\ntracking_mapping_speed_upper_mps="<<mapping_ceiling
         <<"\ntracking_steering_increment_rad="<<config.at("du_upper").at(1)
         <<"\nground_measured_limit_mps="<<(speed020?speed020_measured_max:bench_measured_max)
         <<"\ntracking_speed_floor_mps="<<tracking_floor
         <<"\ntracking_servo_min="<<(lut1155?46:allow_steering?ground_servo_min(wide,servo25,servo30):75)
         <<"\ntracking_servo_max="<<(allow_steering?ground_servo_max(wide,servo25,servo30):75)
         <<"\ntracking_steering_command_cap_deg="<<(allow_steering?std::abs(wheel_angle(ground_servo_max(wide,servo25,servo30)))*180/pi:0.)
         <<"\nground_short_route="<<short_route
         <<"\nground_compact_route="<<(o.ground_compact_route?o.ground_compact_route:'-')
         <<"\nground_figure_eight="<<o.ground_figure_eight
         <<"\nground_open_racing="<<full_route
         <<"\nrx_timing_written="<<rx_timing_written
         <<"\nrx_timing_events="<<rx_timing_count
         <<"\nfull_route_progress_m="<<full_progress
         <<"\nfull_route_peak_corridor_cte_m="<<full_peak_cte
         <<"\nground_straight_1m="<<o.ground_straight_1m
         <<"\nground_arc_050m="<<arc
         <<"\nground_arc_r2="<<o.ground_arc_r2
         <<"\nground_arc_r15="<<o.ground_arc_r15
         <<"\nground_arc_r1="<<o.ground_arc_r1
         <<"\nground_arc_r08="<<o.ground_arc_r08
         <<"\nstartup_speed_target_mps="<<startup_speed
         <<"\nground_arc_corridor="<<arc_corridor
         <<"\nground_curve_startup="<<curve_startup
         <<"\nground_slow_r15="<<o.ground_slow_r15
         <<"\nground_slow_r1="<<o.ground_slow_r1
         <<"\nground_reference_speed_mps="<<reference_speed
         <<"\nground_command_cap_mps="<<(speed020?.1999:slow?.0699:.0999)
         <<"\nstartup_servo_target="<<startup_target
         <<"\nstartup_servo_waits="<<flow.startup_servo_waits()
         <<"\nground_arc_radius_m="<<(arc?arc_radius:0.0)
         <<"\nground_route_length_m="<<((short_route||full_route)?route_length:0)
         <<"\nground_active_limit_s="<<active_limit
         <<"\nroute_goal_reached="<<route_goal_reached
         <<"\ngoal_checked="<<goal_check.checked
         <<"\ngoal_controller_reached="<<goal_check.controller_reached
         <<"\ngoal_requires_hse="<<goal_check.require_hse
         <<"\ngoal_guard_progress_m="<<goal_check.guard.progress
         <<"\ngoal_guard_cte_m="<<goal_check.guard.cte
         <<"\ngoal_guard_distance_m="<<goal_check.guard.distance
         <<"\ngoal_guard_progress_ok="<<goal_check.guard.progress_ok
         <<"\ngoal_guard_cte_ok="<<goal_check.guard.cte_ok
         <<"\ngoal_guard_distance_ok="<<goal_check.guard.distance_ok
         <<"\ngoal_hse_progress_m="<<goal_check.hse.progress
         <<"\ngoal_hse_cte_m="<<goal_check.hse.cte
         <<"\ngoal_hse_distance_m="<<goal_check.hse.distance
         <<"\ngoal_hse_progress_ok="<<goal_check.hse.progress_ok
         <<"\ngoal_hse_cte_ok="<<goal_check.hse.cte_ok
         <<"\ngoal_hse_distance_ok="<<goal_check.hse.distance_ok
         <<"\nfinal_odom_x_m="<<(hse_control?hse.pose:observer.pose()).x
         <<"\nfinal_odom_y_m="<<(hse_control?hse.pose:observer.pose()).y
         <<"\nfinal_odom_travel_m="<<odom.pose().travel
         <<"\nground_test="<<o.tracking_ground_test
         <<"\nground_rehearsal="<<o.ground_rehearsal
         <<"\nraised_wheel_bench="<<o.tracking_raised_bench
         <<"\nbench_guard_detail="<<bench_guard_detail
         <<"\nbench_peak_abs_yaw_rate_radps="<<bench_peak_yaw_rate
         <<"\nground_moving_yaw_limit_radps="<<(ground?ground_moving_yaw_rate_max:bench_yaw_rate_max)
         <<"\nground_tracking_hard_yaw_limit_radps="<<(servo30?(speed020?speed020_yaw_hard:ground_full_tracking_hard_yaw_rate_max):ground?ground_moving_yaw_rate_max:bench_yaw_rate_max)
         <<"\nground_r15_yaw015="<<(r15_yaw015&&o.ground_arc_r15)
         <<"\nground_arc_yaw015="<<r15_yaw015
         <<"\nground_startup_sustained_yaw_limit_radps="<<ground_sustained_yaw_rate_max
         <<"\nground_sustained_yaw_limit_radps="<<(servo30?(speed020?speed020_yaw_sustained:ground_full_tracking_yaw_rate_max):r15_yaw015?ground_r15_tracking_yaw_rate_max:ground_sustained_yaw_rate_max)
         <<"\nground_raw_transient_limit_mps="<<(speed020?speed020_raw_max:ground_raw_transient_max)
         <<"\nground_speed_transients="<<ground_speed_transients
         <<"\nbench_peak_v80_mps="<<bench_peak_v80
         <<"\nbench_peak_abs_speed_mps="<<bench_peak_speed
         <<"\nbench_peak_count_speed_mps="<<bench_peak_count
         <<"\nbench_peak_window_speed_mps="<<bench_peak_window
         <<"\nbench_stop_recoil_samples="<<bench_stop_recoil_samples
         <<"\nbench_stop_count_samples="<<bench_stop_stable
         <<"\nbench_rehearsal="<<rehearsal
         <<"\noperator_start="<<operator_start
         <<"\nfault_stop_stationary_samples="<<fault_stable
         <<"\nfault_stop_attempts="<<fault_stop_attempts
         <<"\ntracking_max_abs_slot_error_ms="<<max_abs_slot_error_ms
         <<"\nneutral_preflight="<<neutral
         <<"\nneutral_hil="<<hil
         <<"\nvirtual_tracking_transitions="<<(hil?flow.transitions():0)
         <<"\nstartup_discarded_read_bytes="<<startup_discarded_bytes
         <<"\npre_sync_invalid_tel="<<pre_sync_invalid_tel
         <<"\npre_arm_invalid_tel="<<pre_arm_invalid_tel
         <<"\nactive_invalid_tel="<<active_invalid_tel
         <<"\nlast_tel_parse_error="<<last_tel_parse_error
         <<"\nneutral_pre_sync_ignored="<<neutral_pre_sync_ignored
         <<"\nneutral_pre_gate_ignored="<<neutral_pre_gate_ignored
         <<"\nneutral_ready_samples="<<neutral_ready_samples
         <<"\nodometry_status="<<odometry_status
         <<"\nneutral_ack_max_ms="<<neutral_ack_max_ms
         <<"\nreason="<<reason
         <<"\nstartup_runs="<<startup_runs<<"\ntracking_runs="<<tracking_runs
         <<"\ntracking_transitions="<<(neutral?0:flow.transitions())
         <<"\nneutral_transitions="<<neutral_transitions
         <<"\ntracking_intermediate_samples="<<intermediate_samples
         <<"\ntracking_missed_slots="<<missed_slots
         <<"\ntracking_max_slot_late_ms="<<max_slot_late_ms
         <<"\ntracking_max_proposal_ms="<<max_proposal_ms
         <<"\ntracking_max_compute_ms="<<max_compute_ms
         <<"\ntracking_phase_trim_sum_ms="<<slots.trim_sum()*1000
         <<"\ntracking_phase_trim_max_ms="<<slots.trim_max()*1000
         <<"\nactor_updates="<<session.actor_updates()
         <<"\ncritic_updates="<<session.critic_updates()
         <<"\nstop_ack="<<stop_ack<<"\nstationary_confirmed="<<stationary<<'\n';
  if (neutral||bench)
    std::cerr<<(o.tracking_ground_test?"First ground test: ":bench?"Raised-wheel bench: ":hil?"Neutral HIL: ":"Neutral preflight: ")<<reason<<", transitions="
             <<((hil||bench)?flow.transitions():neutral_transitions)<<", stop_ack="<<stop_ack
             <<", summary="<<o.output<<"/summary.txt\n";
  return csv_ok && timing_ok && (!full_route||rx_timing_written) && reason=="completed" && stationary && stop_ack &&
      (!neutral_only_test || (neutral_transitions==o.tracking_pty_steps &&
                    session.actor_updates()==0 && session.critic_updates()==0)) &&
      ((short_route||full_route)?route_goal_reached:(!(hil||bench) || flow.transitions()==o.tracking_pty_steps)) ? 0:2;
#endif
}
