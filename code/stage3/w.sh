#!/bin/bash
# Run a bash script from stdin inside Ubuntu as user tc (avoids double shell expansion)
MSYS_NO_PATHCONV=1 exec wsl.exe -d Ubuntu-24.04 -u ${WUSER:-tc} --cd '~' -e bash -s
