#!/usr/bin/env bash
# Small-file + throughput benchmark across candidate filesystems.
# conda envs are ~18k small files, so small-file create/stat/delete dominates.
set -u

bench() {
  local root="$1" label="$2"
  local dir="$root/.fsbench.$$"
  printf '\n=== %s  (%s) ===\n' "$label" "$root"
  if ! mkdir -p "$dir" 2>/dev/null; then echo "  NOT WRITABLE"; return; fi
  df -h "$root" | tail -1 | awk '{printf "  avail: %s\n", $4}'

  local t0 t1
  t0=$(date +%s.%N)
  for i in $(seq 1 500); do echo x > "$dir/f$i"; done
  t1=$(date +%s.%N)
  printf '  create 500 small files : %6.2f s\n' "$(echo "$t1 - $t0" | bc)"

  t0=$(date +%s.%N); ls -la "$dir" > /dev/null; t1=$(date +%s.%N)
  printf '  stat 500 files         : %6.2f s\n' "$(echo "$t1 - $t0" | bc)"

  t0=$(date +%s.%N); rm -rf "$dir"; t1=$(date +%s.%N)
  printf '  delete 500 files       : %6.2f s\n' "$(echo "$t1 - $t0" | bc)"

  mkdir -p "$dir"
  t0=$(date +%s.%N)
  dd if=/dev/zero of="$dir/big" bs=1M count=512 conv=fsync 2>/dev/null
  t1=$(date +%s.%N)
  printf '  write 512MB sequential : %6.2f s\n' "$(echo "$t1 - $t0" | bc)"
  rm -rf "$dir"
}

bench "$HOME"                      "home (helios NFS)"
bench "/mclellan_storage/cmm8727"  "mclellan (cryostormc NFS)"
bench "/tmp"                       "local disk /tmp"
echo
