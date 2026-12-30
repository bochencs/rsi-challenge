#!/bin/sh
set -eu
cd "$(dirname "$0")"
python -c 'from control import qualify_versions; qualify_versions()'
