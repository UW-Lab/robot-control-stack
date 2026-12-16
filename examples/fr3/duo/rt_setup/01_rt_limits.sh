#!/usr/bin/env bash
# Step 1 of the realtime setup for libfranka: let the user run threads with SCHED_FIFO priority.
# Needed on any kernel (libfranka sets its control thread to the highest SCHED_FIFO priority and,
# with ignore_realtime=True, silently runs without it if not allowed). Follows the libfranka
# installation guide: group "realtime", rtprio 99, priority 99, memlock 102400.
#
# Run in a terminal:  sudo bash ~/rcs_duo/rt_setup/01_rt_limits.sh
# Takes effect after logging out and back in (or a reboot). Undo: remove
# /etc/security/limits.d/99-realtime.conf and `sudo gpasswd -d $SUDO_USER realtime`.
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "run with sudo" >&2
  exit 1
fi
USER_NAME="${SUDO_USER:?run via sudo from your user account}"

getent group realtime >/dev/null || groupadd realtime
usermod -a -G realtime "$USER_NAME"

cat >/etc/security/limits.d/99-realtime.conf <<'EOF'
# libfranka realtime limits (see ~/rcs_duo/rt_setup/01_rt_limits.sh)
@realtime soft rtprio 99
@realtime soft priority 99
@realtime soft memlock 102400
@realtime hard rtprio 99
@realtime hard priority 99
@realtime hard memlock 102400
EOF

echo "OK: $USER_NAME added to group 'realtime', limits in /etc/security/limits.d/99-realtime.conf"
echo "Log out and back in (or reboot), then check:  ulimit -r   (should print 99)"
