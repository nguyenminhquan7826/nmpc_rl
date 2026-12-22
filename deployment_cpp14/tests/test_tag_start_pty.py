"""Pi startup contract. Uses only a PTY, a simulated keyboard and UDP loopback."""
import binascii
import csv
import math
import os
from pathlib import Path
import pty
import select
import socket
import struct
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXE = Path(os.environ.get("HARDWARE_RUNNER", ROOT / "build/hardware_runner")).resolve()


def frame(payload):
    return (payload + f",{binascii.crc_hqx(payload.encode(), 0xffff):04X}\r\n").encode()


class TestTagStart(unittest.TestCase):
    def test_tag_start(self):
        for case in ("manual", "valid", "lost", "moved", "wrong_tag"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                self.run_case(case, Path(tmp))

    def run_case(self, case, tmp):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        cfg = tmp / "tag.settings"
        cfg.write_text((ROOT / "config/tag_start_480x240.settings").read_text().replace(
            "port 1 5005", f"port 1 {port}"))
        master, slave = pty.openpty()
        keys, stdin = pty.openpty()
        out = tmp / "run"
        args = [str(EXE), "--model", "models/T02.model", "--settings",
                "hardware_inputs_v20_timing/hardware_sign_corrected.settings", "--reference",
                "examples/compact_refs_420x240_footprint_extended/references/A_figure_eight.csv",
                "--device", os.ttyname(slave), "--output", str(out), "--mode", "fixed",
                "--x0", "2.3464131852", "--y0", "1.0599982836", "--yaw0-deg", "133.78564516304723",
                "--tracking-pty-test", "--tracking-bench-rehearsal", "--tracking-ground-rehearsal",
                "--bench-velocity80", "--bench-steering", "--ground-steering-20deg",
                "--ground-servo25", "--ground-servo30-yaw2x", "--ground-arc-yaw015",
                "--ground-vmin025", "--ground-vref020", "--ground-vx-upper030",
                "--ground-open-racing", "--ground-figure-eight", "--ground-estimator", "cg",
                "--duration", "15", "--tag-start", "127.0.0.1", str(cfg)]
        if case == "manual":
            args[-3:] = ["--manual-start", "1.62131852", "-0.36617164",
                         str(math.degrees(2.335 - 2.3164))]
        proc = subprocess.Popen(args, cwd=ROOT, stdin=stdin, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True)
        try:
            seq, ticks, last, servo, speed = 0, 0, 0, 75, 0.
            actions, buf = [], b""
            due = None
            deadline = time.monotonic() + 18
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
                while proc.poll() is None and time.monotonic() < deadline:
                    if select.select([master], [], [], .002)[0]:
                        buf += os.read(master, 4096)
                    while b"\n" in buf:
                        msg, buf = buf.split(b"\n", 1)
                        f = msg.decode().strip().split(",")
                        if f[0] != "CTL":
                            continue
                        cmd, action = int(f[2]), f[3]
                        actions.append(action)
                        if action != "STOP":
                            last = cmd
                        speed, servo = float(f[4]), int(f[5])
                        os.write(master, frame(f"ACK,1,{cmd},{int(action!='STOP')},0,{1002+40*seq},{last}"))
                        if due is None:
                            due = time.monotonic()+.02
                    if due is None or time.monotonic() < due:
                        continue
                    due += .04
                    seq += 1
                    ms = 1000 + 40*seq
                    if case != "manual" and (case != "lost" or seq < 30):
                        # Send a contradictory pose after ARM. It must be ignored.
                        x = 2.8052 + (.02 if case == "moved" and seq >= 30 else 0)
                        if "ARM" in actions:
                            x = 0
                        udp.sendto(struct.pack("<dIdddddB", ms*.001, int(case=="wrong_tag"),
                                               x, 1.04866, 2.3164, 0, 0, 1), ("127.0.0.1", port))
                    if seq == 38:
                        os.write(keys, b"r")
                    if (case == "wrong_tag" and seq == 46) or actions.count("RUN") == 13:
                        os.write(keys, b"q")
                    d = math.pi*.065*(13/38)/(11*4*19)
                    delta = round(speed*.01/d)
                    ticks += round(speed*.04/d)
                    os.write(master, frame(f"TEL,2,{seq},{ms},{seq},{ms},{ticks},{delta},"
                        f"{delta*d/.01:.4f},{servo},0,{seq},{ms-2},0,0,0,0,34,3,0,0,0,0,{ms-7},{ms-2},10,5,0"))
            stdout, stderr = proc.communicate(timeout=2)
            self.assertTrue((out/"summary.txt").exists(), stdout+stderr)
            result = dict(line.split("=", 1) for line in (out/"summary.txt").read_text().splitlines())
            self.assertEqual(result["stop_ack"], "1", result)
            self.assertEqual(result["stationary_confirmed"], "1", result)
            if case in ("valid", "manual"):
                self.assertEqual(result["initial_pose_source"], "manual" if case == "manual" else "tag")
                self.assertEqual(actions.count("ARM"), 1, result)
                self.assertEqual(result["reason"], "operator_abort", result)
                self.assertGreater(int(result["tracking_transitions"]), 0)
                self.assertAlmostEqual(float(result["initial_x_m"]), 2.3302)
                self.assertAlmostEqual(float(result["initial_y_m"]), 1.06366)
                self.assertAlmostEqual(float(result["initial_yaw_rad"]), 2.3164)
                with (out/"tracking_control.csv").open() as f:
                    row = next(csv.DictReader(f))
                self.assertAlmostEqual(float(row["state2"]), 2.3164)
                with (out/"tracking_states.csv").open() as f:
                    states = list(csv.DictReader(f))
                self.assertEqual(states[0]["status"], "initialized")
                self.assertAlmostEqual(float(states[0]["physical_x"]), 2.3302)
                self.assertAlmostEqual(float(states[0]["physical_y"]), 1.06366)
                # Synthetic straight motion must continue from the tag, not CAD.
                elapsed_ms = int(row["enc_ms"])-int(states[0]["enc_ms"])
                self.assertGreater(elapsed_ms, 0)
                proposal = next(s for s in states if s["packet_seq"] == row["packet_seq"])
                ds = int(proposal["reported_ticks"])*math.pi*.065*(13/38)/(11*4*19)
                self.assertAlmostEqual(float(row["state4"]), 2.3302+ds*math.cos(2.3164))
                self.assertAlmostEqual(float(row["state5"]), 1.06366+ds*math.sin(2.3164))
            else:
                self.assertNotIn("ARM", actions)
                self.assertNotIn("RUN", actions)
                self.assertEqual(result["reason"], {"lost":"tag_start_stale_pose",
                    "moved":"tag_start_pose_changed","wrong_tag":"operator_abort"}[case], result)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            for fd in (master, slave, keys, stdin):
                os.close(fd)


if __name__ == "__main__":
    unittest.main()
