#!/usr/bin/env bash
set -u

state_dir='/tmp/egoverse_migration_16'
watch_log='/tmp/egoverse_migration_watch.log'
runner='/path/to/workspace/Dex/scripts/run_egoverse_migration.sh'
finalizer='/path/to/workspace/Dex/scripts/finalize_egoverse_migration.sh'
destination='/media/anonymous/许晏景昊/EgoVerse_human_hybrid_384_video_v1'
source_bytes=1831788187288
interval=1800

exec 9>/tmp/egoverse_migration_watch.lock
flock -n 9 || exit 0

while true; do
  timestamp=$(date '+%F %T %z')
  alive=0
  successful=0
  failed=0

  for pid_file in "$state_dir"/*.pid; do
    [ -e "$pid_file" ] || continue
    pid=$(cat "$pid_file")
    if kill -0 "$pid" 2>/dev/null; then
      alive=$((alive + 1))
    fi
  done

  for status_file in "$state_dir"/*.status; do
    [ -e "$status_file" ] || continue
    status=$(cat "$status_file")
    if [ "$status" = 0 ]; then
      successful=$((successful + 1))
    else
      failed=$((failed + 1))
    fi
  done

  if [ -d "$destination" ]; then
    logical_bytes=$(find "$destination" -type f -printf '%s\n' 2>/dev/null | awk '{s += $1} END {printf "%.0f", s}')
    file_count=$(find "$destination" -type f -printf '.\n' 2>/dev/null | wc -l)
    available_bytes=$(df -B1 --output=avail "$destination" 2>/dev/null | tail -1 | tr -d ' ')
  else
    logical_bytes=0
    file_count=0
    available_bytes=0
  fi

  progress=$(awk -v done="$logical_bytes" -v total="$source_bytes" 'BEGIN {printf "%.3f", done / total * 100}')
  printf '%s alive=%d successful=%d failed=%d files=%d bytes=%s progress=%s%% available=%s\n' \
    "$timestamp" "$alive" "$successful" "$failed" "$file_count" \
    "$logical_bytes" "$progress" "$available_bytes" >> "$watch_log"

  if [ "$alive" -eq 0 ]; then
    if [ "$successful" -eq 16 ] && [ "$failed" -eq 0 ]; then
      printf '%s copy_workers_complete; launching_integrity_verification\n' "$timestamp" >> "$watch_log"
      nohup setsid "$finalizer" </dev/null >/dev/null 2>&1 &
      printf '%s\n' "$!" > /tmp/egoverse_migration_finalizer.pid
      exit 0
    fi

    printf '%s workers_not_running; restarting_safe_resume\n' "$timestamp" >> "$watch_log"
    "$runner" >> "$watch_log" 2>&1
  fi

  sleep "$interval"
done
