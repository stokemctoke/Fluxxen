#!/bin/bash
# Paste this into a Vast.ai template's on-start script (plain Ubuntu or Vast.ai base image, CUDA 12.8 or higher,
# port 7860 opened with -p 7860:7860). It installs Fluxxen in /workspace/fluxxen and starts it.
# The address, user name and password are in /workspace/logs; or run: /workspace/fluxxen/setup.sh info
set -e

# Plain images may not include these
if ! command -v git >/dev/null || ! command -v curl >/dev/null; then
  apt-get update && apt-get install -y git curl ca-certificates
fi

mkdir -p /workspace/logs && cd /workspace
[ -d fluxxen ] || git clone https://github.com/stokemctoke/Fluxxen fluxxen
cd fluxxen
./setup.sh install
nohup ./setup.sh start > /workspace/logs/fluxxen_onstart.log 2>&1 &
echo "Fluxxen is starting. Follow it with: tail -f /workspace/logs/fluxxen_onstart.log"
