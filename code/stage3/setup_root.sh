#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
id tc >/dev/null 2>&1 || useradd -m -s /bin/bash tc
apt-get update -qq
apt-get install -y -qq --no-install-recommends python3-venv python3-dev build-essential cmake git curl ca-certificates ffmpeg libegl1 libgl1 libglvnd0 libgles2 libegl-mesa0 libgl1-mesa-dri libglib2.0-0t64 libosmesa6 fonts-noto-cjk >/tmp/apt.log 2>&1 || { tail -20 /tmp/apt.log; exit 1; }
echo apt ok
