#!/bin/sh
set -eu
umask 077
mkdir -p /logs/verifier
exec python3 -I /opt/verifier/grade.py /submission/model.json
