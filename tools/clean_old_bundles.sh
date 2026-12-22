#!/bin/sh
# Removes the old web builds from allyolo/web/static/assets, keeping only the files index.html uses (and the fonts).
cd "$(dirname "$0")/../allyolo/web/static/assets" || exit 1
keep=$(grep -o 'index-[^"]*' ../index.html)
n=0
for f in index-*; do
  echo "$keep" | grep -qx "$f" || { rm "$f"; n=$((n + 1)); }
done
echo "Removed $n old files. Kept: $keep"
