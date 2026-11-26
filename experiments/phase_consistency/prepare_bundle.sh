#!/usr/bin/env bash
# Create local links for rsync -aL; never duplicate the dataset on this machine.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../.." && pwd)"

link_if_missing() {
  local source="$1" destination="$2"
  if [[ ! -e "$source" ]]; then
    echo "Required bundle input missing: $source" >&2
    exit 1
  fi
  if [[ ! -e "$destination" && ! -L "$destination" ]]; then
    ln -s "$source" "$destination"
  fi
}

link_if_missing "$root/EchoNet-Dynamic" "$here/EchoNet-Dynamic"
link_if_missing "$root/dynamic-master" "$here/dynamic-master"
link_if_missing "$root/src" "$here/src"
link_if_missing "$root/scripts" "$here/scripts"
mkdir -p "$here/echonet_ef_full" "$here/outputs/mamba_full"
link_if_missing "$root/echonet_ef_full/best.pt" "$here/echonet_ef_full/best.pt"
link_if_missing "$root/outputs/mamba_full/best.pt" "$here/outputs/mamba_full/best.pt"
echo "Bundle links ready. Use rsync -aL to copy their contents to the server."
