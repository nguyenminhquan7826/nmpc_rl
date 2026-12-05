"""PTY test, not a motor or physical safety test."""
import binascii,os,pty,subprocess,sys,time,unittest,termios,math
EXE=sys.argv.pop(1)
def wire(p):return (p+f',{binascii.crc_hqx(p.encode(),0xffff):04X}\r\n').encode()
class Tests(unittest.TestCase):
 def test_confirmation(self):
  r=subprocess.run([EXE],capture_output=True,text=True)
  self.assertEqual(r.returncode,1)
 def test_pulse_and_guard(self):
  for case in ('normal','fast','reverse','no_motion','rejected','fast_stop_retry'):
   with self.subTest(case=case):
    m,s=pty.openpty();os.set_blocking(m,False)
    r=subprocess.Popen([EXE,'--device',os.ttyname(s),'--confirm-wheels-raised-and-cutoff-ready'],
                       stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    start=time.monotonic();next_tel=start;seq=1;last=0;armed=False
    run=False;buf=b'';actions=[];total=0;lost_stop=False
    dist=2*math.pi*.0325/(11*4*19*(38/13))
    try:
     while r.poll() is None and time.monotonic()-start<4:
      now=time.monotonic();ms=1000+int((now-start)*1000)
      if actions and now>=next_tel:
       delta=0
       if run and case!='no_motion':delta=15 if case in ('fast','fast_stop_retry') else -4 if case=='reverse' else 4
       total+=delta*4
       v=delta*dist/.01
       os.write(m,wire(f'TEL,2,{seq},{ms},{seq},{ms},{total},{delta},{v:.6f},75,{100 if run else 0},{seq},{ms-2},0,0,0,0,34,3,0,0,0,0,{ms-7},{ms-2},10,5,0'))
       seq+=1;next_tel=now+.04
      try:buf+=os.read(m,4096)
      except BlockingIOError:pass
      while b'\n' in buf:
       line,buf=buf.split(b'\n',1);f=line.decode().strip().split(',')
       if f[0]!='CTL' or termios.tcgetattr(s)[3]&termios.ICANON:continue
       self.assertEqual(int(f[-1],16),binascii.crc_hqx(','.join(f[:-1]).encode(),0xffff))
       req,act=int(f[2]),f[3];actions.append(act)
       self.assertEqual(int(f[5]),75)
       self.assertEqual(float(f[4]),.03 if act=='RUN' else 0)
       reason=0
       if act=='STOP':
        armed=run=False
        if case=='fast_stop_retry' and actions.count('RUN') and not lost_stop:
         lost_stop=True
         continue
       elif act=='ARM':armed=True;last=req
       elif act=='RUN':
        if case=='rejected':armed=False;reason=2
        else:run=True;last=req
       os.write(m,wire(f'ACK,1,{req},{int(armed)},{reason},{ms},{last}'))
      time.sleep(.001)
     out,err=r.communicate(timeout=2)
     self.assertEqual(r.returncode,0 if case=='normal' else 2,out+err)
     self.assertEqual(actions[:3],['STOP','ARM','RUN'])
     self.assertEqual(actions[-1],'STOP')
     self.assertEqual(actions.count('ARM'),1)
     self.assertIn('final_stop_confirmed=1',out+err)
     self.assertNotIn('stop_error=',err)
     self.assertIn('peak_abs_count_speed_mps=',out)
     if case=='normal':
      self.assertIn('result=PASS_LOW_SPEED_BENCH',out)
      self.assertIn('stationary_report_confirmed=1',out)
     if case in ('fast','reverse','fast_stop_retry'):
      self.assertIn('host speed/direction guard',err)
      self.assertEqual(actions.count('RUN'),1)
     if case=='fast_stop_retry':
      self.assertIn('stop_ack_retry=1',err)
      self.assertEqual(actions[-2:],['STOP','STOP'])
     if case=='rejected':self.assertIn('mcu_range_or_latch_rejection=1',out)
    finally:
     if r.poll() is None:r.kill();r.wait()
     os.close(m);os.close(s)
if __name__=='__main__':unittest.main()
