#!/usr/bin/env bash
# scripts/gpu_thermal_logger.sh
# Passive GPU temp/clock/power sampler for throttle diagnosis (Task 2 follow-up).
# Samples nvidia-smi every 5 s into /tmp/gpu_thermals.log. No GPU workload and
# no server interaction — safe to run alongside live sessions (~2 MB/day;
# /tmp is cleared on reboot).
# Start:  nohup ./scripts/gpu_thermal_logger.sh >/dev/null 2>&1 </dev/null &
# Stop:   pkill -f gpu_thermal_logger.sh
LOG="${GPU_THERMAL_LOG:-/tmp/gpu_thermals.log}"
INTERVAL="${GPU_THERMAL_INTERVAL:-5}"

# Prefer rich fields; skip whatever this driver version does not support.
FIELDS="temperature.gpu,utilization.gpu,power.draw"
for cf in clocks.current.sm clocks.sm; do
    if nvidia-smi --query-gpu="${cf}" --format=csv,noheader,nounits >/dev/null 2>&1; then
        FIELDS="${FIELDS},${cf}"
        break
    fi
done
# Throttle reasons last: the value may itself contain commas, so parse
# everything after the first four fields as the reason list.
if nvidia-smi --query-gpu=clocks_throttle_reasons.active --format=csv,noheader >/dev/null 2>&1; then
    FIELDS="${FIELDS},clocks_throttle_reasons.active"
fi

echo "# start $(date '+%F %T') | interval ${INTERVAL}s | fields: ${FIELDS}" >> "${LOG}"
while true; do
    printf '%s | ' "$(date '+%F %T')" >> "${LOG}"
    nvidia-smi --query-gpu="${FIELDS}" --format=csv,noheader,nounits >> "${LOG}" 2>/dev/null
    sleep "${INTERVAL}"
done