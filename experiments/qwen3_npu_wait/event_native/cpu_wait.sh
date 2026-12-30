#!/bin/bash
set -eo pipefail
cd event_native
if [[ "$1" == build ]];then
  python3 -B compare_wait.py --generate
  c++ -O2 -std=c++17 -Wall -Wextra -Werror -pthread compare_wait.cpp -o compare_wait
  sha256sum RecordGate.h FutexOnly.h compare_wait.cpp compare_wait
else
  [[ "$1" == measure && ! -f wait_raw.csv ]]
  TORCH_NPU_RECORD_GATE=1 timeout 55 ./compare_wait >wait_raw.csv
  python3 -B compare_wait.py
fi
