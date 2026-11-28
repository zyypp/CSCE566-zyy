#!/usr/bin/env bash
# Extract the raw LINQS Cora/Citeseer archives (the files used by https://keras.io/examples/graph/gnn_citations/).
# The archives are shipped in data/ because the original LINQS host currently fails TLS verification.
set -e
cd "$(dirname "$0")/../data"
for d in cora citeseer; do
  if [ ! -f "$d.tgz" ]; then
    curl -fL -o "$d.tgz" "https://linqs-data.soe.ucsc.edu/public/lbc/$d.tgz"
  fi
  tar xzf "$d.tgz"
done
ls cora citeseer
