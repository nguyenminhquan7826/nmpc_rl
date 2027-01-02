"""Real CTL/ACK/TEL2 frames over a virtual serial port. Never connects hardware."""
import binascii, bisect, csv, math, os, pty, select, signal, subprocess, tempfile, time, unittest
from pathlib import Path
from test_hardware_runner import setup, wire, EXE

class TrackingPTY(unittest.TestCase):
 def run_case(self, mode, fault=None):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); args=setup(p)
   settings=p/'settings'
   settings.write_text('\n'.join('state_lower 6 0.05 -inf -inf -4 -inf -inf' if l.startswith('state_lower ') else l for l in settings.read_text().splitlines())+'\n')
   master,slave=pty.openpty()
   os.set_blocking(master,False)
   proc=subprocess.Popen([str(EXE),*args,'--device',os.ttyname(slave),
     '--tracking-pty-test','--duration','6','--mode',mode],
     stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
   actions=[]; runs=0; ms=1000; seq=0; buf=b''; scheduled=[]
   last_sample_host=0
   def send_sample(speed,servo=75,delta=80):
    nonlocal seq,ms,last_sample_host
    seq+=1;ms+=delta;last_sample_host=time.monotonic()
    # Synthetic speed and zero ticks: protocol test, not vehicle dynamics.
    os.write(master,wire(f'TEL,2,{seq},{ms},{seq},{ms},0,0,{speed},'
       f'{servo},0,{seq},{ms-2},0,0,0,0,34,3,0,0,0,0,{ms-7},{ms-2},10,5,0'))
   try:
    start=time.monotonic()
    while proc.poll() is None and time.monotonic()-start<8:
     now=time.monotonic()
     for item in scheduled[:]:
      due,speed,servo,delta=item
      if now>=due:
       send_sample(speed,servo,delta);scheduled.remove(item)
     try: buf+=os.read(master,4096)
     except (BlockingIOError,OSError): pass
     while b'\n' in buf:
      line,buf=buf.split(b'\n',1)
      fields=line.decode().strip().split(',')
      if fields[0]!='CTL': continue
      self.assertEqual(int(fields[-1],16),binascii.crc_hqx(','.join(fields[:-1]).encode(),0xffff))
      req=int(fields[2]); action=fields[3];actions.append(action)
      speed=float(fields[4]);servo=int(fields[5])
      if action=='RUN': runs+=1
      if fault=='missing_ack' and action=='RUN' and runs==11:
       # No selected feedback; keep telemetry alive long enough for ACK timeout.
       scheduled.append((last_sample_host+.04,speed,servo,40))
       continue
      if fault=='interrupt' and action=='RUN' and runs==11:
       proc.send_signal(signal.SIGINT)
       continue
      if fault=='overspeed_retry_stop' and action=='STOP' and runs and actions.count('STOP')==2:
       scheduled.clear()
       continue
      armed=int(action!='STOP')
      os.write(master,wire(f'ACK,1,{req},{armed},0,{ms+2},{req}'))
      if action=='STOP':
       scheduled.clear()
       for i in range(3 if runs else 1):
        scheduled.append((now+.025+.035*i,0,75,40))
      elif action=='ARM':
       scheduled.append((now+.025,0,75,40))
      elif action=='RUN':
       if runs<=10:
        scheduled.append((now+.035,speed,servo,80))
       else:
        base=last_sample_host
        if fault in ('overspeed','overspeed_retry_stop') and runs==11: speed=.1922
        scheduled.append((base+.04,speed,servo,40))
        if fault=='missed_slot' and runs==11:
         scheduled.append((base+.12,speed,servo,80))
        else:
         scheduled.append((base+.08,speed,servo,40))
     time.sleep(.001)
    out,err=proc.communicate(timeout=2)
    summary_path=p/'out/summary.txt'
    if not summary_path.is_file():
     self.fail(f"hardware_runner exited {proc.returncode} without summary.txt\nstderr: {err}\nstdout: {out}")
    summary=dict(l.split('=',1) for l in summary_path.read_text().splitlines())
    self.assertEqual(actions[:2],['STOP','ARM'])
    self.assertEqual(actions[-1],'STOP')
    with (p/'out/tracking_control.csv').open() as f:control=list(csv.DictReader(f))
    with (p/'out/tracking_transitions.csv').open() as f:trans=list(csv.DictReader(f))
    self.assertEqual(len(control),1 if fault else 2)
    self.assertEqual(len(trans),0 if fault else 2)
    self.assertEqual(int(summary['logged_transitions']),len(trans))
    self.assertEqual(int(summary['logged_proposals']),len(control))
    for c,t in zip(control,trans):
     self.assertEqual(c['planned_seq'],t['command_seq'])
     self.assertEqual(c['enc_ms'],t['enc_before_ms'])
     self.assertEqual(c['imu_ms'],t['imu_before_ms'])
     self.assertTrue(65<=int(t['enc_after_ms'])-int(t['enc_before_ms'])<=95)
     self.assertEqual(t['source'],'synthetic_pty')
     self.assertTrue(c['Q0'] and t['reward'])
    if fault:
     self.assertEqual(proc.returncode,2,out+err+str(summary))
     expected={'missing_ack':'tracking_ack_timeout','overspeed':'pty_telemetry_safety',
               'missed_slot':'tracking_slot_deadline',
               'overspeed_retry_stop':'pty_telemetry_safety',
               'interrupt':'pty_test_timeout_or_interrupt'}[fault]
     if fault=='overspeed_retry_stop':
      self.assertEqual(actions.count('STOP'),3)
      self.assertEqual(summary['fault_stop_attempts'],'2')
     self.assertEqual(summary['reason'],expected)
     self.assertEqual(summary['tracking_runs'],'1')
     self.assertEqual(summary['stop_ack'],'1')
     self.assertEqual(summary['stationary_confirmed'],'1')
     self.assertEqual(summary['fault_stop_stationary_samples'],'3')
     self.assertEqual(summary['tracking_transitions'],'0')
     self.assertEqual(summary['critic_updates'],'0')
     self.assertEqual(summary['actor_updates'],'0')
    else:
     self.assertEqual(proc.returncode,0,out+err+str(summary))
     self.assertEqual(summary['startup_runs'],'10')
     self.assertEqual(summary['tracking_transitions'],'2')
     self.assertEqual(summary['tracking_runs'],'2')
     self.assertEqual(summary['tracking_intermediate_samples'],'2')
     self.assertEqual(summary['tracking_missed_slots'],'0')
     self.assertEqual(summary['stationary_confirmed'],'1')
     self.assertEqual(summary['stop_ack'],'1')
     self.assertEqual(int(summary['critic_updates']),2 if mode in ('critic_adapt','full_adapt') else 0)
     self.assertEqual(int(summary['actor_updates']),2 if mode in ('actor_adapt','full_adapt') else 0)
   finally:
    if proc.poll() is None:proc.kill();proc.wait()
    os.close(master);os.close(slave)
 def test_free_running_drift(self):
  self.free_running(False)
 def test_neutral_preflight(self):
  self.free_running(True)
 def test_neutral_hil(self):
  self.free_running(True,hil=True)
 def test_neutral_hil_motion_fault(self):
  self.free_running(True,hil=True,motion=True)
 def test_bench_rehearsal(self):
  self.free_running(False,rehearsal=True)
 def test_bench_rehearsal_corrupt_after_arm(self):
  self.free_running(False,rehearsal=True,corrupt_after_arm=True)
 def test_bench_velocity80(self):
  self.free_running(False,rehearsal=True,velocity80=True)
 def test_bench_velocity80_corrupt_after_arm(self):
  self.free_running(False,rehearsal=True,velocity80=True,corrupt_after_arm=True)
 def test_bench_steering(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True)
 def test_ground_rehearsal(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True)
 def test_ground_rehearsal_ten_steps(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,steps_override=10)
 def test_ground_short_route(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True)
 def test_ground_arc_050m(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True)
 def test_ground_arc_wide_steering(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True)
 def test_ground_arc_r2(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=2.)
 def test_ground_arc_r15(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.5)
 def test_ground_arc_r15_curve_startup(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.5,curve_startup=True)
 def test_ground_arc_r15_slow(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.5,curve_startup=True,slow=True)
 def test_ground_r15_yaw015_allowed(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.5,curve_startup=True,yaw015=True,yaw_spike=7.5,yaw_samples=3)
 def test_ground_r15_yaw015_sustained_stop(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.5,curve_startup=True,yaw015=True,yaw_spike=9.5,yaw_samples=3)
 def test_ground_arc_r1(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.,curve_startup=True,yaw015=True)
 def test_ground_arc_r1_servo25(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.,curve_startup=True,yaw015=True,servo25=True)
 def test_ground_arc_r1_servo25_slow(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.,curve_startup=True,yaw015=True,servo25=True,slow=True)
 def test_ground_arc_r1_servo30(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.,curve_startup=True,yaw015=True,servo25=True,slow=True,servo30=True)
 def test_ground_arc_r1_servo30_yaw_allowed(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.,curve_startup=True,yaw015=True,servo25=True,slow=True,servo30=True,yaw_spike=14.,yaw_samples=3)
 def test_ground_arc_r1_servo30_yaw_sustained(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.,curve_startup=True,yaw015=True,servo25=True,slow=True,servo30=True,yaw_spike=19.,yaw_samples=3)
 def test_ground_arc_r1_servo30_yaw_hard(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.,curve_startup=True,yaw015=True,servo25=True,slow=True,servo30=True,yaw_spike=24.)
 def test_ground_arc_r1_reduced_floor_allows_four_counts(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.,curve_startup=True,yaw015=True,servo25=True,slow=True,servo30=True,vmin025=True,low_ticks=4)
 def test_ground_arc_r1_reduced_floor_stops_two_counts(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.,curve_startup=True,yaw015=True,servo25=True,slow=True,servo30=True,vmin025=True,low_ticks=2)
 def test_ground_arc_r1_original_floor_stops_four_counts(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.,curve_startup=True,yaw015=True,servo25=True,slow=True,servo30=True,low_ticks=4)
 def test_ground_arc_r1_servo30_vref010(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=1.,curve_startup=True,yaw015=True,servo25=True,servo30=True,vmin025=True,vref010=True)
 def test_ground_arc_r08_servo30_vref010(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,arc=True,wide=True,arc_radius=.8,curve_startup=True,yaw015=True,servo25=True,servo30=True,vmin025=True,vref010=True)
 def test_ground_open_racing_full_route(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,wide=True,yaw015=True,servo25=True,servo30=True,vmin025=True,vref010=True,full_route=True)
 def test_ground_open_racing_v020(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,wide=True,yaw015=True,servo25=True,servo30=True,vmin025=True,vref010=True,full_route=True,vref020=True)
 @unittest.skipUnless(os.environ.get('STAGE31_OUT'),'Explicit Stage31 only')
 def test_stage31_open_racing_v020(self):
  for mode in ('fixed','actor_adapt','critic_adapt','full_adapt'):
   with self.subTest(mode=mode):
    print('\nSTAGE31:',mode,flush=True)
    self.free_running(False,rehearsal=True,velocity80=True,
      steering=True,ground=True,wide=True,yaw015=True,
      servo25=True,servo30=True,vmin025=True,vref010=True,
      full_route=True,vref020=True,mode=mode,stage31=True)
 @unittest.skipUnless(os.environ.get('STAGE31_OUT'),'Explicit Stage39 only')
 def test_stage39_open_racing_vx030(self):
  for mode in ('fixed','actor_adapt','critic_adapt','full_adapt'):
   with self.subTest(mode=mode):
    self.free_running(False,rehearsal=True,velocity80=True,
      steering=True,ground=True,wide=True,yaw015=True,
      servo25=True,servo30=True,vmin025=True,vref010=True,
      full_route=True,vref020=True,mode=mode,stage31=True,vx030=True)
 @unittest.skipUnless(os.environ.get('STAGE31_OUT'),'Explicit Figure Eight test only')
 def test_figure_eight_four_modes(self):
  for mode in ('fixed','actor_adapt','critic_adapt','full_adapt'):
   with self.subTest(mode=mode):
    self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,
      wide=True,yaw015=True,servo25=True,servo30=True,vmin025=True,
      vref010=True,full_route=True,vref020=True,mode=mode,stage31=True,vx030=True,
      figure_eight=True)

 @unittest.skipUnless(os.environ.get('STAGE31_OUT'),'Explicit compact route test only')
 def test_compact_route_four_modes(self):
  routes=os.environ.get('COMPACT_ROUTE','BCD')
  self.assertIn(routes,('B','C','D','BCD'))
  for route in routes:
   for mode in ('fixed','actor_adapt','critic_adapt','full_adapt'):
    with self.subTest(route=route,mode=mode):
     self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,
       wide=True,yaw015=True,servo25=True,servo30=True,vmin025=True,
       vref010=True,full_route=True,vref020=True,mode=mode,stage31=True,vx030=True,
       compact_route=route)

 def test_ground_straight_1m(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,short_route=True,straight_1m=True)
 def test_ground_rehearsal_corrupt_after_arm(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,corrupt_after_arm=True)
 def test_ground_yaw_transient(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,yaw_spike=9.25)
 def test_ground_yaw_guard(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,yaw_spike=12.)
 def test_ground_yaw_sustained(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,yaw_spike=7.5,yaw_samples=3)
 def test_ground_speed_transient(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,speed_spikes=1)
 def test_ground_speed_repeated(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,speed_spikes=2)
 def test_ground_speed_hard_ceiling(self):
  self.free_running(False,rehearsal=True,velocity80=True,steering=True,ground=True,speed_spikes=1,spike_ticks=16)
 def free_running(self,neutral,hil=False,motion=False,rehearsal=False,corrupt_after_arm=False,velocity80=False,steering=False,ground=False,yaw_spike=0.,yaw_samples=1,steps_override=None,short_route=False,speed_spikes=0,spike_ticks=15,straight_1m=False,arc=False,wide=False,arc_radius=4.,curve_startup=False,slow=False,yaw015=False,servo25=False,servo30=False,vmin025=False,low_ticks=None,vref010=False,full_route=False,vref020=False,mode='fixed',stage31=False,vx030=False,figure_eight=False,compact_route=None):
  # Independent telemetry. Neutral uses the measured faster MCU clock case.
  single=os.environ.get('NMPC_HSE2')=='control'
  period=.040 if single else .0392 if neutral else .041
  if single:
   exe=Path(__file__).resolve().parents[1]/'build/hse2_replay'
   nominal,k,heading_scale,lr_hse=map(float,subprocess.check_output([exe,'--calibration'],text=True).split())
   self.assertTrue(full_route and (figure_eight or compact_route))
   previous_s=0.
  ref_speed=.065 if slow else .1
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);args=setup(p)
   settings=p/'settings'
   settings.write_text('\n'.join('state_lower 6 0.05 -inf -inf -4 -inf -inf' if l.startswith('state_lower ') else l for l in settings.read_text().splitlines())+'\n')
   if stage31:
    root=Path(__file__).resolve().parents[1]
    inputs=root/'hardware_inputs_v20_timing'
    (p/'model').write_bytes((inputs/'initial.model').read_bytes())
    settings.write_bytes((inputs/'hardware_sign_corrected.settings').read_bytes())
    if vx030:
     (p/'model').write_bytes((root/'hardware_inputs_stage34/Original_V20.model').read_bytes())
   estimator=os.environ.get('STATE_ESTIMATOR','legacy') if figure_eight or compact_route else 'legacy'
   if full_route:
    source=Path(__file__).resolve().parents[1]/'offline_validation/compact_v20_v010_20261205_141838/references/C_open_racing_v010.csv'
    if vref020:source=source.with_name('C_open_racing_v020.csv')
    if figure_eight or compact_route:
     name={None:"A_figure_eight","B":"B_hairpin_slalom","C":"C_open_racing","D":"D_spiral_slalom"}[compact_route]
     source=root/f'examples/compact_refs_420x240_footprint_extended/references/{name}.csv'
     model_name={'fixed':'T02','actor_adapt':'T02_train_actor','critic_adapt':'T02_train_critic','full_adapt':'T02_train_full'}[mode]
     profile=os.environ.get('NMPC_PROFILE','V11')
     self.assertIn(profile,('V11','V11_LR50','T02'))
     if profile!='T02':model_name=f'{profile}_{mode}'
     (p/'model').write_bytes((root/'models'/f'{model_name}.model').read_bytes())
    (p/'route.csv').write_text(source.read_text())
    with source.open() as f: route_rows=list(csv.DictReader(f))
    route_s=[float(r['s_m']) for r in route_rows]
    route_yaw=[float(r['psi_ref_rad']) for r in route_rows]
    route_k=[float(r['kappa_1_per_m']) for r in route_rows]
    if estimator!='legacy':
     # Generate ideal rear encoder travel and body yaw from CG positions.
     # Use successive XY chords, independently of the C++ reference conversion.
     lr=lr_hse if single else .119047619047619
     body=[route_yaw[0]]; rear=[0.]
     for a,b in zip(route_rows,route_rows[1:]):
      dx=float(b['X_ref_m'])-float(a['X_ref_m'])
      dy=float(b['Y_ref_m'])-float(a['Y_ref_m'])
      h=body[-1]
      turn=2*math.atan2(dy*math.cos(h)-dx*math.sin(h),2*lr+dx*math.cos(h)+dy*math.sin(h))
      body.append(h+turn)
      rear.append(rear[-1]+dx*math.cos(h+turn/2)+dy*math.sin(h+turn/2))
     route_k=[(body[min(i+1,len(body)-1)]-body[max(i-1,0)])/
              (rear[min(i+1,len(body)-1)]-rear[max(i-1,0)]) for i in range(len(body))]
     # Inverse of the hypothesized V1155C odometry bias. The prescribed
     # truth path is unchanged; encoder travel is biased before TEL generation.
     if single and os.environ.get('NMPC_HSE2_GEOMETRY')=='1':
      rear=[(d+.02229945*(h-body[0]))/.97357684 for d,h in zip(rear,body)]
      self.assertTrue(all(b>a for a,b in zip(rear,rear[1:])))
     route_yaw,route_s=body,rear
    def interp(values,s):
     i=max(0,min(len(route_s)-2,bisect.bisect_right(route_s,s)-1))
     a=max(0.,min(1.,(s-route_s[i])/(route_s[i+1]-route_s[i])))
     return values[i]+a*(values[i+1]-values[i])
   if short_route:
    route=p/'route.csv'
    route.write_text('\n'.join(route.read_text().splitlines()[:102 if straight_1m else 52])+'\n')
    if arc:
     header=route.read_text().splitlines()[0]
     route.write_text(header+'\n'+''.join(
      f'{i},{i*.01},{i*.01/ref_speed},{ref_speed},0,{i*.01/arc_radius},{ref_speed/arc_radius},{arc_radius*math.sin(i*.01/arc_radius)},{arc_radius*(1-math.cos(i*.01/arc_radius))},{1/arc_radius}\n' for i in range(51)))
   master,slave=pty.openpty();os.set_blocking(master,False)
   steps=steps_override if steps_override is not None else (5 if velocity80 else 10 if rehearsal else 8 if hil else 32)
   keys=pty.openpty() if rehearsal else None
   key_sent=False
   transport=['--tracking-neutral-preflight','--confirm-disconnected'] if neutral else ['--tracking-pty-test']
   if hil:transport.append('--tracking-neutral-hil')
   if rehearsal:transport+=['--tracking-bench-rehearsal','--x0','0','--y0','0','--yaw0-deg','0'] if not full_route else ['--tracking-bench-rehearsal','--x0',route_rows[0]['X_ref_m'],'--y0',route_rows[0]['Y_ref_m'],'--yaw0-deg',str(math.degrees(route_yaw[0]))]
   if velocity80:transport.append('--bench-velocity80')
   if steering:transport.append('--bench-steering')
   if wide:transport.append('--ground-steering-20deg')
   if servo25:transport.append('--ground-servo25')
   if servo30:transport.append('--ground-servo30-yaw2x')
   if vmin025:transport.append('--ground-vmin025')
   if vref020:transport.append('--ground-vref020')
   elif vref010:transport.append('--ground-vref010')
   if compact_route:transport+=['--ground-compact-route',compact_route]
   if estimator!='legacy':transport+=['--ground-estimator',estimator]
   if figure_eight:transport.append('--ground-figure-eight')
   if vx030:transport.append('--ground-vx-upper030')
   if curve_startup:transport.append('--ground-curve-startup')
   if slow:transport.append('--ground-slow-r1' if arc_radius==1. else '--ground-slow-r15')
   if yaw015:transport.append('--ground-arc-yaw015' if arc_radius in (1.,.8) else '--ground-r15-yaw015')
   if steering and not ground:transport+=['--y0','.03','--yaw0-deg','5']
   if ground:transport.append('--tracking-ground-rehearsal')
   if short_route:transport.append(('--ground-arc-r08-050m' if arc_radius==.8 else '--ground-arc-r1-050m' if arc_radius==1. else '--ground-arc-r15-050m' if arc_radius==1.5 else '--ground-arc-r2-050m' if arc_radius==2. else '--ground-arc-050m') if arc else '--ground-straight-1m' if straight_1m else '--ground-short-route')
   elif full_route:transport.append('--ground-open-racing')
   else:transport+=['--tracking-pty-steps',str(steps)]
   proc=subprocess.Popen([str(EXE),*args,'--device',os.ttyname(slave),
     *transport,'--duration','80' if figure_eight else '100' if compact_route else '130' if vref020 else '220' if full_route else '20' if straight_1m else '15' if slow else '10' if short_route else '8','--mode',mode],
     stdin=keys[1] if rehearsal else None,
     stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
   seq=0;ms=1000;last=0;speed=0;servo=75;armed=False;actions=[];buf=b''
   # Reproduce the observed coast: encoder total can increase in the
   # first zero instantaneous-speed sample after the final STOP.
   total_ticks=0;coast_next=0;yaw_sent=0;run_servos=[]
   yaw_hard=abs(yaw_spike)*math.pi/180>(.40 if servo30 else .20)
   yaw_fault=yaw_hard or (yaw_samples>=3 and abs(yaw_spike)*math.pi/180>(.30 if servo30 else .15 if yaw015 else .10))
   low_sent=False
   low_fault=low_ticks is not None and low_ticks*math.pi*.065*(13/38)/(11*4*19)/.01<(.025 if vmin025 else .05)
   speed_sent=0
   speed_fault=speed_spikes>1 or (speed_spikes>0 and spike_ticks>=16)
   sent_tel=[]
   start=time.monotonic();next_tel=None
   try:
    while proc.poll() is None and time.monotonic()-start<(130 if vref020 else 220 if full_route else 20 if straight_1m else 15 if slow else 10):
     # Acknowledge pending commands before generating the next telemetry sample.
     timeout=.002 if next_tel is None else max(0.,min(.002,next_tel-time.monotonic()))
     select.select([master],[],[],timeout)
     now=time.monotonic()
     try:buf+=os.read(master,4096)
     except (BlockingIOError,OSError):pass
     while b'\n' in buf:
      line,buf=buf.split(b'\n',1)
      f=line.decode().strip().split(',')
      if f[0]!='CTL':continue
      self.assertEqual(int(f[-1],16),binascii.crc_hqx(','.join(f[:-1]).encode(),0xffff))
      req,act=int(f[2]),f[3];actions.append(act)
      if act=='STOP':
       armed=False;speed=0;servo=75
       if rehearsal and not corrupt_after_arm and 'RUN' in actions:
        coast_next=3
       if next_tel is None:
        next_tel=now+.025
        if rehearsal:
         os.write(master,b'TEL,2,broken,0000\r\n')
        if neutral:
         # Reordered valid old samples before STOP ACK would previously
         # poison odometry. A later stale sample follows that ACK too.
         for old_seq,old_ms in [(9000,900000),(8999,899960)]:
          os.write(master,wire(f'TEL,2,{old_seq},{old_ms},{old_seq},{old_ms},0,0,0,75,0,{old_seq},{old_ms-2},0,0,0,0,34,3,0,0,0,0,{old_ms-7},{old_ms-2},10,5,0'))
      elif act=='ARM':armed=True;last=req
      elif act=='RUN':
       self.assertTrue(armed)
       last=req;speed=float(f[4]);servo=int(f[5]);run_servos.append(servo)
       if rehearsal:
        self.assertGreaterEqual(speed,0)
        self.assertLessEqual(speed,.1999 if vref020 else .0699 if slow else .0999 if vref010 else .10)
        if steering:self.assertTrue((45<=servo<=105) if servo30 else (50<=servo<=100) if servo25 else (52<=servo<=98) if wide else (70<=servo<=80))
        else:self.assertEqual(servo,75)
       if neutral:
        self.assertEqual(speed,0)
        self.assertEqual(servo,75)
      os.write(master,wire(f'ACK,1,{req},{int(armed)},0,{ms+2},{last}'))
      if rehearsal and len(actions)==1 and act=='STOP':
       os.write(master,b'TEL,2,broken,0000\r\n')
      if corrupt_after_arm and act=='ARM':
       os.write(master,b'TEL,2,broken,0000\r\n')
      if neutral and len(actions)==1 and act=='STOP':
       old_ms=ms-40;old_seq=9999
       os.write(master,wire(f'TEL,2,{old_seq},{old_ms},{old_seq},{old_ms},0,0,0,75,0,{old_seq},{old_ms-2},0,0,0,0,34,3,0,0,0,0,{old_ms-7},{old_ms-2},10,5,0'))
     now=time.monotonic()
     if next_tel is not None and now>=next_tel:
      seq+=1;ms+=40;next_tel+=period
      if rehearsal and not key_sent and seq>=(32 if estimator=='ekf-imu' else 7):
       self.assertEqual(actions,['STOP'])
       os.write(keys[0],b'r');key_sent=True
      reported=.02 if motion and 'RUN' in actions and armed else speed
      delta_ticks=0
      if coast_next==3:
       total_ticks+=5;coast_next=2
      elif coast_next==2:
       # -1 count in the last 10 ms, but net zero over the 40 ms window.
       reported=-.0084;delta_ticks=-1;coast_next=1
      elif coast_next==1:
       total_ticks-=1;coast_next=0
      elif velocity80 and armed and speed>0:
       # Synthetic physically consistent counts; distinct 10ms and 80ms
       # velocities in tracking. No actual actuator is connected.
       d=3.141592653589793*.065*(13/38)/(11*4*19)
       if single:d=nominal*k
       delta_ticks=round(speed*.01/d) if full_route else 10 if not slow and speed>=.07 else round(speed*.01/d)
       reported=round(delta_ticks*(nominal if single else d)/.01,4)
       total_ticks+=round(speed*.04/d) if full_route else 4*delta_ticks+(2 if speed>=(.05 if slow else .07) else 0)
       if low_ticks is not None and not low_sent and len(run_servos)>16:
        total_ticks+=low_ticks-delta_ticks
        delta_ticks=low_ticks;reported=round(delta_ticks*(nominal if single else d)/.01,4);low_sent=True
       if speed_spikes and speed>=.07 and speed_sent<speed_spikes:
        # 15 ticks during the last 10 ms, but 42 over all 40 ms.
        delta_ticks=spike_ticks;reported=round(delta_ticks*(nominal if single else d)/.01,4)
        speed_sent+=1
      # Prescribed geometric telemetry, not a closed-loop vehicle simulation.
      heading= -total_ticks*(math.pi*.065*(13/38)/(11*4*19))/arc_radius*180/math.pi if arc else 0.
      gyro=reported/arc_radius*180/math.pi if arc else 0.
      if full_route:
       s=total_ticks*(math.pi*.065*(13/38)/(11*4*19))
       if single:s=total_ticks*nominal*k
       heading=-math.degrees(interp(route_yaw,s)-route_yaw[0])
       if (figure_eight or compact_route) and "NMPC_V111_SCALE" in os.environ:
        heading/=float(os.environ["NMPC_V111_SCALE"])
       gyro=math.degrees(reported*interp(route_k,s))
       if single:
        heading/=heading_scale
        gyro=math.degrees((interp(route_yaw,s)-interp(route_yaw,previous_s))/.040)
        previous_s=s
      if yaw_spike and armed and 'RUN' in actions and yaw_sent<yaw_samples and (not yaw015 or len(run_servos)>12):
       gyro=yaw_spike;yaw_sent+=1
      # Reproduce real HSE TEL2 packet 8962: the IMU read may finish
      # one millisecond after the encoder. Keep encoder cadence unchanged.
      imu=ms+1 if single and seq%16==12 else ms-2
      tx=max(ms,imu)
      before_write=time.monotonic()
      os.write(master,wire(f'TEL,2,{seq},{tx},{seq},{ms},{total_ticks},{delta_ticks},{reported},'
       f'{servo},0,{seq},{imu},0,0,{gyro},{heading},34,3,0,0,0,0,{ms-7 if imu<=ms else imu-7},{imu},10,5,0'))
      if stage31:sent_tel.append((seq,next_tel-period,before_write,time.monotonic()))
    out,err=proc.communicate(timeout=2)
    summary_path=p/'out/summary.txt'
    if not summary_path.is_file():
     self.fail(f"hardware_runner exited {proc.returncode} without summary.txt\nstderr: {err}\nstdout: {out}")
    summary=dict(l.split('=',1) for l in summary_path.read_text().splitlines())
    self.assertEqual(proc.returncode,2 if motion or corrupt_after_arm or yaw_fault or speed_fault or low_fault else 0,out+err+str(summary))
    if single and full_route and proc.returncode==0:
     self.assertGreater(int(summary['hse2_imu_newer_rows']),0)
    self.assertEqual(actions[:2],['STOP','ARM'])
    self.assertEqual(actions[-1],'STOP')
    self.assertEqual(actions.count('ARM'),1)
    if rehearsal:
     self.assertEqual(summary['pre_sync_invalid_tel'],'1')
     self.assertEqual(summary['pre_arm_invalid_tel'],'1')
     self.assertEqual(summary['last_tel_parse_error'],'CRC mismatch')
    if low_ticks is not None:
     self.assertTrue(low_sent)
     self.assertAlmostEqual(float(summary['tracking_speed_floor_mps']),.025 if vmin025 else .05)
     if low_fault:
      self.assertEqual(summary['reason'],'tracking_speed_outside_domain')
      self.assertIn(',tracking_speed_floor_detail,',(p/'out/events.csv').read_text())
      self.assertEqual(summary['stop_ack'],'1')
      self.assertEqual(summary['stationary_confirmed'],'1')
      self.assertGreater(int(summary['tracking_transitions']),0)
      return
    if speed_spikes:
     self.assertEqual(speed_sent,speed_spikes)
     self.assertEqual(summary['ground_speed_transients'],str(0 if spike_ticks>=16 else 1))
     if speed_fault:
      self.assertEqual(summary['reason'],'bench_speed_count_or_output_guard')
      self.assertEqual(summary['bench_guard_detail'],'raw_speed' if spike_ticks>=16 else 'raw_speed_unverified_or_repeated')
      self.assertEqual(summary['stop_ack'],'1')
      self.assertEqual(summary['stationary_confirmed'],'1')
      return
    if yaw_spike:
     self.assertTrue(yaw_sent)
     self.assertAlmostEqual(float(summary['bench_peak_abs_yaw_rate_radps']),abs(yaw_spike)*3.141592653589793/180,places=6)
     if yaw_fault:
      self.assertEqual(summary['reason'],'bench_speed_count_or_output_guard')
      self.assertEqual(summary['bench_guard_detail'],'yaw_rate' if yaw_hard else 'yaw_rate_sustained')
      if yaw015:self.assertGreater(int(summary['tracking_transitions']),0)
      else:self.assertEqual(summary['tracking_transitions'],'0')
      self.assertEqual(summary['stop_ack'],'1')
      self.assertEqual(summary['stationary_confirmed'],'1')
      self.assertIn(',bench_guard_detail,',(p/'out/events.csv').read_text())
      return
     self.assertEqual(summary['bench_guard_detail'],'none')
    if corrupt_after_arm:
     self.assertEqual(summary['reason'],'bench_invalid_tel')
     self.assertEqual(summary['active_invalid_tel'],'1')
     self.assertEqual(actions.count('RUN'),0)
     self.assertEqual(summary['tracking_transitions'],'0')
     self.assertEqual(summary['stop_ack'],'1')
     self.assertEqual(summary['stationary_confirmed'],'1')
     return
    if motion:
     self.assertEqual(summary['reason'],'neutral_motion_or_output')
     self.assertEqual(summary['virtual_tracking_transitions'],'0')
     self.assertEqual(summary['stop_ack'],'1')
     self.assertEqual(actions.count('RUN'),1)
     return
    if full_route:
     self.assertEqual(summary['ground_open_racing'],'1')
     self.assertEqual(summary['rx_timing_written'],'1')
     with (p/'out/rx_timing.csv').open() as f: trace=list(csv.DictReader(f))
     self.assertTrue(0<len(trace)<=2048)
     self.assertTrue(any(r['event']=='tel_parsed' and int(r['packet_seq'])>0 for r in trace))
     self.assertTrue(any(r['event']=='read' and int(r['bytes'])>0 for r in trace))
     self.assertTrue(all(float(a['host_s'])<=float(b['host_s']) for a,b in zip(trace,trace[1:])))
     self.assertGreaterEqual(int(summary['rx_timing_events']),len(trace))
     self.assertEqual(summary['route_goal_reached'],'1')
     self.assertEqual(summary['reason'],'completed')
     self.assertEqual(summary['state_estimator'],'hse2' if single else estimator)
     if 'NMPC_V111_SCALE' in os.environ:
      self.assertEqual(summary['v11_verified'],'1')
      self.assertAlmostEqual(float(summary['heading_scale']),float(os.environ['NMPC_V111_SCALE']))
      self.assertTrue((p/'out/ekf_diagnostics.csv').stat().st_size>1000)
     self.assertGreaterEqual(float(summary['full_route_progress_m']),float(route_rows[-1]['s_m'])-.031)
     if compact_route:
      self.assertEqual(summary["ground_compact_route"],compact_route)
      self.assertEqual(summary["tracking_missed_slots"],"0")
     if figure_eight:
      self.assertEqual(summary["ground_figure_eight"],"1")
      self.assertEqual(summary["tracking_missed_slots"],"0")
     self.assertLessEqual(float(summary['full_route_peak_corridor_cte_m']),.05)
     steps=int(summary['tracking_transitions'])
     self.assertEqual(summary['ground_vref020'],str(int(vref020)))
     if vx030:
      self.assertEqual(summary['tracking_prediction_vx030'],'1')
      self.assertAlmostEqual(float(summary['tracking_state_upper_mps']),.30)
      self.assertAlmostEqual(float(summary['tracking_mapping_speed_upper_mps']),.24)
      self.assertAlmostEqual(float(summary['ground_measured_limit_mps']),.24)
      self.assertAlmostEqual(float(summary['ground_raw_transient_limit_mps']),.25)
      self.assertAlmostEqual(float(summary['ground_command_cap_mps']),.1999)
      settings_fields={line.split()[0]:line.split()[2:] for line in (p/'out/effective_settings.txt').read_text().splitlines()[1:]}
      self.assertAlmostEqual(float(settings_fields['state_upper'][0]),.30)
      self.assertAlmostEqual(float(settings_fields['max_speed'][0]),.24)
     self.assertGreater(steps,500 if figure_eight else 650 if compact_route else 800 if vref020 else 1600)
     self.assertLess(steps,950 if figure_eight else 1150 if compact_route else 1500 if vref020 else 2600)
    if short_route:
     self.assertEqual(summary['route_goal_reached'],'1')
     self.assertEqual(summary['ground_short_route'],'1')
     self.assertEqual(summary['ground_straight_1m'],str(int(straight_1m)))
     self.assertEqual(summary['ground_arc_050m'],str(int(arc)))
     self.assertEqual(summary['ground_steering_20deg'],str(int(wide and not servo25)))
     self.assertEqual(summary['ground_servo25'],str(int(servo25 and not servo30)))
     self.assertEqual(summary['ground_servo30_yaw2x'],str(int(servo30)))
     self.assertEqual(summary['ground_vmin025'],str(int(vmin025)))
     self.assertEqual(summary['ground_vref010'],str(int(vref010)))
     self.assertAlmostEqual(float(summary['ground_command_cap_mps']),.0699 if slow else .0999)
     self.assertAlmostEqual(float(summary['tracking_speed_floor_mps']),.025 if vmin025 else .05)
     self.assertEqual(summary['ground_curve_startup'],str(int(curve_startup)))
     self.assertEqual(summary['ground_slow_r15'],str(int(slow and arc_radius==1.5)))
     self.assertEqual(summary['ground_slow_r1'],str(int(slow and arc_radius==1.)))
     self.assertEqual(summary['ground_r15_yaw015'],str(int(yaw015 and arc_radius==1.5)))
     self.assertEqual(summary['ground_arc_yaw015'],str(int(yaw015)))
     self.assertEqual(summary['ground_arc_r1'],str(int(arc and arc_radius==1.)))
     self.assertEqual(summary['ground_arc_r08'],str(int(arc and arc_radius==.8)))
     self.assertAlmostEqual(float(summary['startup_speed_target_mps']),.065 if slow or arc_radius==.8 else .08)
     self.assertAlmostEqual(float(summary['ground_sustained_yaw_limit_radps']), .30 if servo30 else .15 if yaw015 else .10)
     self.assertAlmostEqual(float(summary['ground_startup_sustained_yaw_limit_radps']),.10)
     self.assertAlmostEqual(float(summary['ground_moving_yaw_limit_radps']),.20)
     self.assertAlmostEqual(float(summary['ground_tracking_hard_yaw_limit_radps']),.40 if servo30 else .20)
     self.assertAlmostEqual(float(summary['ground_reference_speed_mps']),ref_speed)
     if curve_startup:
      expected=list(range(77,96,2)) if arc_radius==.8 else [77,79,81,83,85,87,89,90] if arc_radius==1. else [77,79,81,83,85]
      self.assertEqual(summary['startup_servo_target'],str(expected[-1]))
      self.assertEqual(run_servos[:len(expected)],expected)
      self.assertTrue(all(s==expected[-1] for s in run_servos[len(expected)-1:int(summary['startup_runs'])]))
     self.assertEqual(summary['tracking_servo_min'],'45' if servo30 else '50' if servo25 else '52' if wide else '70')
     self.assertEqual(summary['tracking_servo_max'],'105' if servo30 else '100' if servo25 else '98' if wide else '80')
     if arc:self.assertEqual(float(summary['ground_arc_radius_m']),arc_radius);self.assertEqual(summary['ground_arc_corridor'],str(int(arc_radius!=4.)));self.assertGreater(float(summary['final_odom_y_m']),.13 if arc_radius==.8 else .10 if arc_radius==1. else .06 if arc_radius==1.5 else .04 if arc_radius==2. else .02)
     self.assertGreaterEqual(float(summary['final_odom_x_m']),.97 if straight_1m else arc_radius*math.sin(.47/arc_radius)-.001 if arc else .47)
     self.assertLessEqual(float(summary['final_odom_travel_m']),1.10 if straight_1m else .60)
     steps=int(summary['tracking_transitions'])
     self.assertGreater(steps,10)
     self.assertLess(steps,180 if straight_1m else 140 if slow else 100)
    self.assertEqual(int(summary['tracking_runs']),steps)
    self.assertEqual(int(summary['tracking_transitions']),0 if neutral else steps)
    self.assertEqual(int(summary['neutral_transitions']),steps if neutral and not hil else 0)
    self.assertEqual(int(summary['virtual_tracking_transitions']),steps if hil else 0)
    if hil:
     with (p/'out/tracking_transitions.csv').open() as f:trans=list(csv.DictReader(f))
     self.assertEqual(len(trans),steps)
     self.assertTrue(all(t['source']=='virtual_hil' for t in trans))
     with (p/'out/tracking_states.csv').open() as f:physical=list(csv.DictReader(f))
     self.assertTrue(all(float(t['physical_vx'])==0 for t in physical))
     with (p/'out/virtual_commands.csv').open() as f:rows=list(csv.DictReader(f))
     self.assertTrue(any(float(x['virtual_speed_mps'])>0 for x in rows))
     self.assertTrue(all(float(x['wire_speed_mps'])==0 and int(x['wire_servo_deg'])==75 for x in rows))
    self.assertEqual(int(summary['tracking_intermediate_samples']),steps)
    self.assertEqual(summary['tracking_missed_slots'],'0')
    self.assertEqual(summary['stationary_confirmed'],'1')
    if mode in ('actor_adapt','full_adapt'):
     self.assertGreater(int(summary['actor_updates']),0)
    else:self.assertEqual(summary['actor_updates'],'0')
    if mode in ('critic_adapt','full_adapt'):
     self.assertEqual(int(summary['critic_updates']),steps)
    else:self.assertEqual(summary['critic_updates'],'0')
    if stage31:
     self.assertEqual(summary['stop_ack'],'1')
     self.assertLess(float(summary['tracking_max_compute_ms']),60)
     runs=[l.split(',') for l in (p/'out/tx.log').read_text().splitlines() if ',RUN,' in l]
     self.assertAlmostEqual(float(runs[0][4]),.03)
    if neutral:
     self.assertLess(float(summary['tracking_phase_trim_sum_ms']),-5 if hil else -25)
     self.assertEqual(summary['neutral_pre_sync_ignored'],'2')
     self.assertEqual(summary['neutral_pre_gate_ignored'],'1')
     self.assertEqual(summary['neutral_ready_samples'],'3')
     self.assertEqual(summary['odometry_status'],'none')
    elif single:self.assertLess(abs(float(summary['tracking_phase_trim_sum_ms'])),25)
    else:self.assertGreater(float(summary['tracking_phase_trim_sum_ms']),5 if rehearsal else 25)
    if rehearsal:
     self.assertEqual(summary['requested_tracking_steps'],str(950 if figure_eight else 1150 if compact_route else 1500 if vref020 else 2600 if full_route
                           else 180 if straight_1m else 140 if slow else 100 if short_route else steps))
     self.assertEqual(summary['bench_rehearsal'],'1')
     self.assertEqual(summary['operator_start'],'1')
     self.assertEqual(summary['bench_stop_count_samples'],'3')
     self.assertEqual(summary['bench_stop_recoil_samples'],'1')
     self.assertEqual(summary['reason'],'completed')
     self.assertEqual(summary['fault_stop_attempts'],'0')
     self.assertEqual(actions.count('STOP'),2)
     events=(p/'out/events.csv').read_text()
     self.assertIn(',bench_stop_wait_counts,',events)
    if velocity80:
     self.assertEqual(summary['bench_velocity_window_ms'],'80')
     with (p/'out/tracking_velocity.csv').open() as f:vel={r['packet_seq']:r for r in csv.DictReader(f)}
     with (p/'out/tracking_control.csv').open() as f:controls=list(csv.DictReader(f))
     self.assertEqual(len(controls),steps)
     if estimator!='legacy':
      self.assertGreater(max(abs(float(c['state1'])) for c in controls),.015)
      self.assertGreater(max(abs(float(c['reference1'])) for c in controls),.015)
     self.assertEqual(summary['bench_steering_enabled'],str(int(steering)))
     if steering and not ground:self.assertTrue(any(int(r['servo_request'])!=75 for r in controls))
     if ground:
      self.assertEqual(summary['ground_test'],'0')
      self.assertEqual(summary['ground_rehearsal'],'1')
      self.assertEqual(summary['state_source'],'synthetic_ground_pty')
     self.assertTrue(any(abs(float(r['state0'])-float(vel[r['packet_seq']]['raw_vx']))>1e-4 for r in controls))
     if single:
      with (p/'out/hse2.csv').open() as f:est={r['seq']:r for r in csv.DictReader(f)}
     for r in controls:
      seq=r['packet_seq']
      expected=est[seq]['v_filter'] if single else vel[seq]['v80']
      self.assertAlmostEqual(float(r['state0']),float(expected),places=10)
      self.assertEqual(r['success'],'1')
      self.assertEqual(r['clipped'],'0')
      if steering:self.assertTrue((45<=int(r['servo_request'])<=105) if servo30 else (50<=int(r['servo_request'])<=100) if servo25 else (52<=int(r['servo_request'])<=98) if wide else (70<=int(r['servo_request'])<=80))
      else:
       self.assertEqual(int(r['servo_request']),75)
       self.assertAlmostEqual(float(r['control1']),0.,places=6)
       self.assertEqual(float(r['applied1']),0.)
      self.assertLessEqual(float(r['speed_request']),.1999 if vref020 else .0699 if slow else .0999 if vref010 else .1)
    self.assertLessEqual(float(summary['tracking_phase_trim_max_ms']),3.00001)
   finally:
    if proc.poll() is None:proc.kill();proc.wait()
    if stage31 and (p/'out').exists():
     import shutil
     dst=Path(os.environ['STAGE31_OUT'])/(compact_route or '')/mode
     shutil.copytree(p/'out',dst)
     with (dst/'pty_sender.csv').open('w',newline='') as f:
      writer=csv.writer(f);writer.writerow(['seq','due','before','after']);writer.writerows(sent_tel)
     print('SAVED:',dst,flush=True)
    os.close(master);os.close(slave)
    if keys:
     os.close(keys[0]);os.close(keys[1])
 def test_four_modes(self):
  for mode in ['fixed','actor_adapt','critic_adapt','full_adapt']:
   with self.subTest(mode=mode):self.run_case(mode)
 def test_missing_ack_and_overspeed(self):
  for fault in ['missing_ack','overspeed','missed_slot','overspeed_retry_stop','interrupt']:
   with self.subTest(fault=fault):self.run_case('full_adapt',fault)
 def test_neutral_requires_confirmation(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);args=setup(p)
   r=subprocess.run([str(EXE),*args,'--device','/dev/null','--tracking-neutral-preflight'],capture_output=True,text=True)
   self.assertNotEqual(r.returncode,0)
   self.assertIn('requires --confirm-disconnected',r.stderr)
   self.assertFalse((p/'out').exists())
 def test_raised_bench_cli_rejects_unsafe_options(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);args=setup(p)
   common=[str(EXE),*args,'--tracking-raised-bench','--tracking-bench-steps','2',
           '--x0','0','--y0','0','--yaw0-deg','0','--duration','10']
   for extra in [
       ['--device','/dev/ttyACM0'],
       ['--device','/dev/null','--confirm-raised-wheels-servo-off-cutoff-ready'],
       ['--device','/dev/ttyACM0','--confirm-raised-wheels-servo-off-cutoff-ready','--mode','full_adapt'],
       ['--device','/dev/ttyACM0','--confirm-raised-wheels-servo-off-cutoff-ready','--drive'],
       ['--device','/dev/ttyACM0','--confirm-raised-wheels-servo-off-cutoff-ready','--tracking-bench-steps','11'],
       ['--device','/dev/ttyACM0','--confirm-raised-wheels-servo-off-cutoff-ready','--tracking-bench-steps','0'],
       ['--device','/dev/ttyACM0','--confirm-raised-wheels-servo-off-cutoff-ready','--tracking-bench-steps','2.5']]:
    r=subprocess.run(common+extra,capture_output=True,text=True)
    self.assertNotEqual(r.returncode,0,r.stdout+r.stderr)
    self.assertFalse((p/'out').exists())
 def test_steering_bench_cli_rejects_unsafe_options(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);args=setup(p)
   common=[str(EXE),*args,'--device','/dev/ttyACM0','--tracking-raised-bench',
           '--tracking-bench-steps','5','--x0','0','--y0','0','--yaw0-deg','0',
           '--duration','10']
   for extra in [
       ['--bench-steering','--bench-velocity80','--confirm-raised-wheels-servo-off-cutoff-ready'],
       ['--bench-steering','--confirm-raised-wheels-steering-cutoff-ready'],
       ['--confirm-raised-wheels-steering-cutoff-ready'],
       ['--bench-steering','--bench-velocity80','--confirm-raised-wheels-steering-cutoff-ready','--mode','critic_adapt']]:
    r=subprocess.run(common+extra,capture_output=True,text=True)
    self.assertNotEqual(r.returncode,0,r.stdout+r.stderr)
    self.assertFalse((p/'out').exists())
 def test_ground_cli_rejects_unsafe_options(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);args=setup(p)
   common=[str(EXE),*args,'--device','/dev/ttyACM0','--tracking-ground-test',
           '--tracking-bench-steps','5','--x0','0','--y0','0','--yaw0-deg','0',
           '--duration','10']
   good=['--bench-velocity80','--bench-steering','--confirm-clear-ground-cutoff-ready']
   for extra in [
       ['--bench-velocity80','--bench-steering'],
       ['--bench-velocity80','--confirm-clear-ground-cutoff-ready'],
       good+['--tracking-bench-steps','11'],
       good+['--ground-short-route'], good+['--ground-straight-1m'], good+['--ground-arc-050m'],
       good+['--ground-steering-20deg'],
       good+['--ground-arc-r2-050m'],
       good+['--ground-arc-r15-050m'],
       good+['--ground-arc-r1-050m'],
       good+['--ground-arc-yaw015'],
       good+['--ground-servo25'],
        good+['--ground-servo30-yaw2x'],
        good+['--ground-vmin025'],
        good+['--ground-vref010'],
        good+['--ground-vref020'],
        good+['--confirm-speed020-preflight'],
        good+['--ground-arc-r08-050m'],
        good+['--ground-open-racing'],
       good+['--ground-curve-startup'],
       good+['--ground-slow-r15'],
        good+['--ground-slow-r1'],
       good+['--ground-r15-yaw015'],
       good+['--drive'],
       good+['--tracking-raised-bench'],
       good+['--mode','critic_adapt']]:
    r=subprocess.run(common+extra,capture_output=True,text=True)
    self.assertNotEqual(r.returncode,0,r.stdout+r.stderr)
    self.assertFalse((p/'out').exists())
 def test_non_pty_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);args=setup(p)
   r=subprocess.run([str(EXE),*args,'--device','/dev/null','--tracking-pty-test'],capture_output=True,text=True)
   self.assertNotEqual(r.returncode,0)
   self.assertIn('requires /dev/pts/N',r.stderr)
   self.assertFalse((p/'out').exists())
if __name__=='__main__':unittest.main()

