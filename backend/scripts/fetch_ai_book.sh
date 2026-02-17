#!/usr/bin/env bash
set -euo pipefail
mkdir -p ../data/raw
curl -L "http://diveintodeeplearning.org.s3-website-us-west-2.amazonaws.com/d2l-en.pdf" -o ../data/raw/dive-into-deep-learning.pdf
printf "Downloaded to backend/data/raw/dive-into-deep-learning.pdf\n"
