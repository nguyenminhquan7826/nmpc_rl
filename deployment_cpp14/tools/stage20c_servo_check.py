#!/usr/bin/env python3
"""Motor-disconnected static servo check; guarded CTL only, never nonzero speed."""
import argparse
import binascii
import secrets
import time


def encode(seq, kind, servo):
    body = f'CTL,1,{seq},{kind},0.000000,{servo}'.encode('ascii')
    return body + f',{binascii.crc_hqx(body, 0xffff):04X}\r\n'.encode('ascii')


def decode(line):
    try:
        body, crc = line.strip().rsplit(b',', 1)
        if len(crc) != 4 or int(crc, 16) != binascii.crc_hqx(body, 0xffff):
            return None
        return body.decode('ascii').split(',')
    except (ValueError, UnicodeError):
        return None


class AckTimeout(RuntimeError):
    pass


class Check:
    def __init__(self, port):
        self.port = port
        self.seq = secrets.randbits(32)
        self.buf = bytearray()
        self.last_tel = None
        self.target_samples = 0
        self.target = 75
        self.ticks = None
        self.last_fresh = None
        self.invalid_frames = 0
        self.last_ack = None
        self.stop_ack_ms = None

    def read(self, until, active=False):
        while time.monotonic() < until:
            i = self.buf.find(b'\n')
            if i < 0:
                self.buf.extend(self.port.read(min(4096, max(1, self.port.in_waiting))))
                if len(self.buf) > 8192:
                    raise RuntimeError('RX buffer overflow')
                continue
            raw = bytes(self.buf[:i+1]); del self.buf[:i+1]
            p = decode(raw)
            if p is None:
                self.invalid_frames += 1
                if active:
                    raise RuntimeError('Invalid RX frame while armed')
                continue
            if p[:2] == ['ACK', '1'] and len(p) == 7:
                self.last_ack = ','.join(p)
            if p[:2] == ['TEL', '2'] and len(p) == 28:
                seq, ticks, dt = int(p[2]), int(p[6]), int(p[7])
                speed, servo, pwm = float(p[8]), int(p[9]), int(p[10])
                healthy = (int(p[18]) & 3) == 3 and int(p[26]) == 5 and int(p[27]) == 0
                stationary = speed == 0 and dt == 0 and pwm == 0
                if active and (not healthy or not stationary or (self.ticks is not None and ticks != self.ticks)):
                    raise RuntimeError('Motion/PWM/sensor guard: ' + ','.join(p[:11]))
                if active and self.last_tel is not None and (seq-self.last_tel) % 2**32 != 1:
                    raise RuntimeError('Telemetry sequence gap')
                fresh = seq != self.last_tel
                self.last_tel = seq
                if fresh:
                    if not active and self.stop_ack_ms is not None:
                        # Ignore telemetry acquired before the matched STOP ACK.
                        if not all(0 < (int(p[j])-self.stop_ack_ms) % 2**32 < 2**31 for j in (5,23)):
                            continue
                    self.last_fresh = time.monotonic()
                    if healthy and stationary and servo == self.target and (self.ticks is None or ticks == self.ticks):
                        self.target_samples += 1
                    else:
                        self.target_samples = 0
                    self.ticks = ticks
            yield p

    def command(self, kind, servo, active=False):
        seq = self.seq
        self.seq = (seq+1) % 2**32
        self.port.write(encode(seq, kind, servo))
        for p in self.read(time.monotonic()+0.15, active):
            if p[:2] == ['ACK', '1'] and len(p) == 7 and int(p[2]) == seq:
                if int(p[4]) != 0 or int(p[3]) != int(kind != 'STOP'):
                    raise RuntimeError('Rejected command: '+','.join(p))
                if kind == 'STOP':
                    self.seq = (int(p[6])+1) % 2**32
                    self.stop_ack_ms = int(p[5])
                    self.last_tel = None
                elif int(p[6]) != seq:
                    raise RuntimeError('ACK last_accepted_seq mismatch')
                return
        raise AckTimeout('ACK timeout: '+kind)

    def stop(self):
        # Retry STOP only. Never retry an unacknowledged ARM or RUN.
        for attempt in range(1,4):
            try:
                self.command('STOP', 75)
                print(f'STOP ACK confirmed (attempt {attempt}/3)', flush=True)
                return
            except AckTimeout:
                print(f'STOP ACK timeout ({attempt}/3), invalid_rx={self.invalid_frames}, last_ack={self.last_ack}, last_tel={self.last_tel}', flush=True)
                if attempt == 3:
                    raise


    def settle(self):
        self.target = 75
        self.target_samples = 0
        self.ticks = None
        for _ in self.read(time.monotonic()+1.0):
            if self.target_samples >= 3:
                return
        raise RuntimeError('No three stationary neutral healthy TEL2 samples')

    def hold(self, target, seconds):
        self.stop()
        self.settle()
        print('Stationary neutral TEL2 confirmed; requesting ARM', flush=True)
        self.command('ARM', 75, True)
        self.target = target
        self.target_samples = 0
        self.last_fresh = time.monotonic()
        start = time.monotonic()
        print(f'Measuring servo {target} for {seconds:g} s; motor target stays zero.', flush=True)
        while time.monotonic()-start < seconds:
            cycle = time.monotonic()
            self.command('RUN', target, True)
            for _ in self.read(cycle+0.08, True):
                pass
            if time.monotonic()-self.last_fresh > 0.15:
                raise RuntimeError('Telemetry timeout')
            if time.monotonic()-start > 0.5 and self.target_samples < 3:
                raise RuntimeError('Requested servo not confirmed in telemetry')



def main():
    import serial
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device', default='/dev/ttyACM0')
    ap.add_argument('--servo', type=int, choices=[70,75,80], required=True)
    ap.add_argument('--hold', type=float, choices=[5.0,8.0,10.0], default=8.0)
    a = ap.parse_args()
    print('DISCONNECT drive motor power physically. Secure the chassis, keep fingers clear of steering, and stop all other UART programs.')
    if input('Type MOTOR DISCONNECTED to continue: ').strip() != 'MOTOR DISCONNECTED':
        raise SystemExit('Aborted')
    with serial.Serial(a.device, 115200, timeout=0.01, write_timeout=0.1, exclusive=True) as port:
        port.reset_input_buffer()
        c = Check(port)
        try:
            c.hold(a.servo, a.hold)
        finally:
            try:
                c.stop()
                c.settle()
            except Exception as exc:
                print('STOP not confirmed; keep motor disconnected:', exc)
                raise
        print(f'PASS: servo={a.servo}, motor target=0, STOP ACK and stationary neutral confirmed; measure physical angle separately.', flush=True)


if __name__ == '__main__':
    main()
