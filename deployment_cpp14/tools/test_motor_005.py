import serial
import time
import binascii

DEVICE = "/dev/ttyACM0"
BAUD = 115200
SPEED = 0.05
DURATION = 0.4
SERVO = 75

samples = []
acks = {}
seq = 0
buffer = bytearray()

input("Secure vehicle, prepare power cutoff, then press Enter: ")

with serial.Serial(
    DEVICE, BAUD, timeout=0, write_timeout=0.1
) as ser, open("motor_direct_005.log", "w") as log:

    def receive(duration):
        end = time.monotonic() + duration

        while time.monotonic() < end:
            buffer.extend(ser.read(ser.in_waiting or 1))

            while b"\n" in buffer:
                raw, _, rest = buffer.partition(b"\n")
                buffer[:] = rest
                raw = raw.strip()

                log.write(raw.decode(errors="replace") + "\n")

                try:
                    body, crc = raw.rsplit(b",", 1)

                    if binascii.crc_hqx(body, 0xffff) != int(crc, 16):
                        continue

                    p = raw.decode().split(",")

                    if p[:2] == ["ACK", "1"]:
                        acks[int(p[2])] = (
                            int(p[3]), int(p[4]), int(p[6])
                        )

                    elif p[:2] == ["TEL", "2"]:
                        samples.append({
                            "time": int(p[3]),
                            "ticks": int(p[6]),
                            "delta": int(p[7]),
                            "speed": float(p[8]),
                            "pwm": int(p[10]),
                            "status": int(p[26]),
                            "error": int(p[27])
                        })

                except (ValueError, IndexError):
                    pass

            time.sleep(0.002)

    def send(cmd, speed=0.0):
        global seq

        current = seq
        seq = (seq + 1) & 0xffffffff

        body = (
            f"CTL,1,{current},{cmd},{speed:.6f},{SERVO}"
        ).encode()

        crc = binascii.crc_hqx(body, 0xffff)
        packet = body + f",{crc:04X}\r\n".encode()

        acks.pop(current, None)
        ser.write(packet)

        deadline = time.monotonic() + 0.12

        while time.monotonic() < deadline:
            receive(0.005)

            if current in acks:
                armed, reason, last_seq = acks[current]

                if reason != 0 or armed != int(cmd != "STOP"):
                    raise RuntimeError(
                        f"{cmd} rejected: {acks[current]}"
                    )

                return last_seq

        raise RuntimeError(f"ACK timeout: {cmd}")

    try:
        ser.write(b"\r\n")
        receive(0.2)

        last_seq = send("STOP")
        seq = (last_seq + 1) & 0xffffffff

        samples.clear()
        receive(0.3)

        if len(samples) < 4:
            raise RuntimeError("Insufficient telemetry")

        if any(
            abs(s["speed"]) > 0.02 or
            s["pwm"] != 0 or
            s["status"] != 5 or s["error"] != 0
            for s in samples
        ):
            raise RuntimeError("Unsafe initial state")

        initial_ticks = samples[-1]["ticks"]

        send("ARM")
        start = time.monotonic()

        while time.monotonic() - start < DURATION:
            n = len(samples)

            send("RUN", SPEED)
            receive(0.05)

            if len(samples) == n:
                raise RuntimeError("Telemetry lost")

            s = samples[-1]

            if s["status"] != 5 or s["error"] != 0:
                raise RuntimeError("Sensor fault")

            for sample in samples[n:]:
                if sample["speed"] > 0.08 or sample["speed"] < -0.01:
                    raise RuntimeError(
                        f"Unexpected speed/direction: {sample['speed']} m/s"
                    )

            if (
                time.monotonic() - start > 0.3
                and s["ticks"] == initial_ticks
            ):
                print("NO ENCODER MOVEMENT - STOP")
                break

    finally:
        try:
            send("STOP")
            print("STOP ACK confirmed")
            receive(0.3)
        except Exception as e:
            print("STOP NOT CONFIRMED:", e)
            print("CUT MOTOR POWER IMMEDIATELY")

        print("\nTime_ms\tTicks\tDelta\tSpeed\tPWM")
        for s in samples:
            print(
                s["time"], s["ticks"], s["delta"],
                s["speed"], s["pwm"], sep="\t"
            )

        print("\nRaw log: motor_direct_005.log")
