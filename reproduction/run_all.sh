#!/bin/sh
set -eu
cd "$(dirname "$0")"
./setup_cpu.sh
exec .venv/bin/python run_reproduction.py
