#!/usr/bin/env python3
# scripts/power_logger.py
"""Live desktop power/thermal logger: CPU package power (Intel RAPL) + CPU
package temperature (x86_pkg_temp thermal zone), GPU board power and GPU
temperature (nvidia-smi power.draw + temperature.gpu) + a fixed baseline for
everything else (motherboard, RAM, drives, fans, PSU losses). Writes one CSV
row per interval, the same passive-logging pattern as gpu_thermal_logger.sh.

ACCURACY — read this:
  No software sensor can measure a desktop's true wall power. RAPL covers the
  CPU package only (on this platform it does NOT include GPU or DRAM power),
  and nvidia-smi power.draw covers the GPU board only. est_total_w in the CSV
  is an ESTIMATE: cpu + gpu + POWER_BASELINE_W (default 50 W). Calibrate the
  baseline once against a hardware meter if you need better accuracy.
  For ground truth, use a power meter: a Kill A Watt style outlet meter or an
  energy-monitoring smart plug (e.g. TP-Link KP115) between desktop and wall.

RAPL note:
  Reading /sys/class/powercap/intel-rapl:*/energy_uj is root-only on some
  systems. If it is not readable, cpu_package_w stays empty, est_total_w
  becomes a lower bound (gpu + baseline only), and a warning is printed.
  For CPU package power, run with sudo:
      sudo -E python3 scripts/power_logger.py

Temperature sources (no root needed):
  cpu_temp_c  /sys/class/thermal zone with type 'x86_pkg_temp'; falls back to
              coretemp hwmon's 'Package id 0' sensor. Empty if neither exists.
  gpu_temp_c  nvidia-smi temperature.gpu of the first GPU. Empty if
              nvidia-smi is unavailable.

Start:  nohup python3 scripts/power_logger.py >/dev/null 2>&1 </dev/null &
Stop:   pkill -f power_logger.py
Log:    CSV at ${POWER_LOG:-/tmp/power_log.csv}, one row per
        ${POWER_INTERVAL:-5} seconds. Columns: timestamp,cpu_package_w,
        cpu_temp_c,gpu_w,gpu_temp_c,est_total_w.
        If an existing log has an older schema (e.g. from before the
        temperature columns were added), it is moved aside to
        ${POWER_LOG}.old[.N] and a fresh header is written, so each CSV
        stays single-schema for analysis.
"""
import glob
import os
import subprocess
import sys
import time
from datetime import datetime

LOG = os.environ.get("POWER_LOG", "/tmp/power_log.csv")
INTERVAL = float(os.environ.get("POWER_INTERVAL", "5"))
BASELINE_W = float(os.environ.get("POWER_BASELINE_W", "50"))


def find_rapl_zone():
    """Pick the package-level RAPL zone (name 'package-*'); fall back to the
    first zone that exposes an energy_uj counter. Returns a dict with paths,
    or None when /sys/class/powercap is absent."""
    zones = sorted(glob.glob("/sys/class/powercap/intel-rapl:*"))
    zones = [z for z in zones if os.path.isdir(z)]
    if not zones:
        return None
    chosen = None
    for z in zones:
        try:
            with open(os.path.join(z, "name")) as f:
                name = f.read().strip()
        except OSError:
            continue
        if name.startswith("package"):
            chosen = z
            break
    if chosen is None:
        chosen = zones[0]
    return {
        "name": os.path.basename(chosen),
        "energy": os.path.join(chosen, "energy_uj"),
        "max_range": os.path.join(chosen, "max_energy_range_uj"),
    }


def read_counter(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def cpu_temp_c():
    """CPU package temperature in °C. Prefers the kernel thermal zone whose
    type is 'x86_pkg_temp'; falls back to the coretemp hwmon sensor labeled
    'Package id 0'. Returns None when neither is available."""
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        try:
            with open(os.path.join(z, "type")) as f:
                if f.read().strip() != "x86_pkg_temp":
                    continue
            with open(os.path.join(z, "temp")) as f:
                return round(int(f.read().strip()) / 1000.0, 1)
        except (OSError, ValueError):
            continue
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            with open(os.path.join(h, "name")) as f:
                if f.read().strip() != "coretemp":
                    continue
            for lbl in sorted(glob.glob(os.path.join(h, "temp*_label"))):
                with open(lbl) as f:
                    if f.read().strip() != "Package id 0":
                        continue
                with open(lbl[:-len("_label")] + "_input") as f:
                    return round(int(f.read().strip()) / 1000.0, 1)
        except (OSError, ValueError):
            continue
    return None


def gpu_metrics():
    """(power_draw_w, temperature_c) of the first GPU in one nvidia-smi call.
    Either value is None when unavailable (no nvidia-smi, or '[N/A]' field)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw,temperature.gpu",
             "--format=csv,noheader,nounits"], text=True)
        power_s, temp_s = (p.strip() for p in
                           out.strip().splitlines()[0].split(","))
        def num(s):
            try:
                return float(s)
            except ValueError:
                return None
        return num(power_s), num(temp_s)
    except Exception:
        return None, None


HEADER = "timestamp,cpu_package_w,cpu_temp_c,gpu_w,gpu_temp_c,est_total_w"


def main():
    zone = find_rapl_zone()
    rapl_ok = False
    max_range = None
    if zone:
        # Probe readability once so the warning is clear, not spammed per row.
        rapl_ok = read_counter(zone["energy"]) is not None
        if rapl_ok:
            max_range = read_counter(zone["max_range"])
    print("[power] log: %s | interval %.0fs | baseline %.0f W" %
          (LOG, INTERVAL, BASELINE_W))
    if zone and rapl_ok:
        print("[power] CPU package power: RAPL zone %s" % zone["name"])
    else:
        print("[power] WARNING: RAPL energy counter not readable%s — "
              "cpu_package_w will be empty and est_total_w a lower bound."
              " Run with sudo for CPU power: sudo -E python3 "
              "scripts/power_logger.py"
              % ("" if zone else " (no /sys/class/powercap found)"),
              file=sys.stderr)
    gpu_w0, gpu_t0 = gpu_metrics()
    if gpu_w0 is None:
        print("[power] WARNING: nvidia-smi power.draw unavailable — "
              "gpu_w/gpu_temp_c will be empty.", file=sys.stderr)
    if cpu_temp_c() is None:
        print("[power] WARNING: no CPU temperature source found (no "
              "x86_pkg_temp thermal zone, no coretemp 'Package id 0') — "
              "cpu_temp_c will be empty.", file=sys.stderr)

    # Schema guard: never append new-schema rows onto an old-schema CSV.
    write_header = True
    if os.path.exists(LOG) and os.path.getsize(LOG) > 0:
        with open(LOG) as f:
            first = f.readline().strip()
        if first == HEADER:
            write_header = False
        else:
            old = LOG + ".old"
            n = 1
            while os.path.exists(old):
                old = "%s.old.%d" % (LOG, n)
                n += 1
            os.replace(LOG, old)
            print("[power] WARNING: existing log has an older schema; moved "
                  "to %s — starting a fresh log." % old, file=sys.stderr)
    with open(LOG, "a") as log:
        if write_header:
            log.write(HEADER + "\n")
            log.flush()
        prev_t = time.time()
        prev_e = read_counter(zone["energy"]) if rapl_ok else None
        samples = 0
        try:
            while True:
                time.sleep(INTERVAL)
                now = time.time()
                cpu_w = None
                if rapl_ok:
                    e = read_counter(zone["energy"])
                    if e is not None and prev_e is not None:
                        de = e - prev_e
                        if de < 0 and max_range:
                            de += max_range      # counter wrapped
                        dt = now - prev_t
                        if dt > 0:
                            cpu_w = round(de / 1e6 / dt, 1)  # uJ -> J -> W
                    prev_t, prev_e = now, e
                gpu_w, gpu_t = gpu_metrics()
                cpu_t = cpu_temp_c()
                parts = [p for p in (cpu_w, gpu_w) if p is not None]
                est = round(sum(parts) + BASELINE_W, 1) if parts else ""
                stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log.write("%s,%s,%s,%s,%s,%s\n" % (
                    stamp,
                    "" if cpu_w is None else cpu_w,
                    "" if cpu_t is None else cpu_t,
                    "" if gpu_w is None else gpu_w,
                    "" if gpu_t is None else gpu_t,
                    est))
                log.flush()
                samples += 1
        except KeyboardInterrupt:
            pass
    print("[power] stopped after %d sample(s); log: %s" % (samples, LOG))
    return 0


if __name__ == "__main__":
    sys.exit(main())