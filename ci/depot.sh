#!/bin/bash
# Print the Julia depot that the CI jobs share: <base>.<period>, a new one every 3 weeks; usage: DEPOT=$(bash ci/depot.sh <base>).
# The depots of the periods before the previous one are removed (a job started before the change may still use the previous one).
# A CI depot must not get old: the scratch cleanup of CSCS removes the files that were not accessed for 30 days and leaves their
# directories, and Pkg takes a package or an artifact for installed when its directory exists. A depot that lost files which are needed
# again thus fails ("Missing source file") and does not recover.
set -u
base=${1:?usage: depot.sh <base path of the depot>}
period=$(( $(date +%s) / 86400 / 21 ))
for depot in "$base".*; do
    n=${depot##*.}
    [[ $n =~ ^[0-9]+$ ]] && [ "$n" -lt $((period - 1)) ] && rm -rf "$depot"
done
echo "$base.$period"
