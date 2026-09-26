#!/usr/bin/env bash
set -u

source_root='/data/archive/anonymous/processed_data/EgoVerse_human_hybrid_384_video_v1'
destination_root='/media/anonymous/许晏景昊/EgoVerse_human_hybrid_384_video_v1'
task_list='/tmp/egoverse_migration_tasks.txt'
state_dir='/tmp/egoverse_migration_16'
workers=16

mkdir -p "$state_dir" "$destination_root"

for worker in $(seq 0 $((workers - 1))); do
  worker_list="$state_dir/worker_${worker}.txt"
  worker_log="$state_dir/worker_${worker}.log"
  worker_status="$state_dir/worker_${worker}.status"
  worker_pid="$state_dir/worker_${worker}.pid"

  awk -v n="$workers" -v i="$worker" '((NR - 1) % n) == i' \
    "$task_list" > "$worker_list"
  : > "$worker_log"
  rm -f "$worker_status"

  nohup setsid bash -c '
    list=$1
    log=$2
    status=$3
    source_root=$4
    destination_root=$5
    rsync -a -r --files-from="$list" --no-owner --no-group \
      --partial --whole-file --human-readable --info=stats2 \
      "$source_root/" "$destination_root/" >> "$log" 2>&1
    rc=$?
    printf "%s\n" "$rc" > "$status"
    exit "$rc"
  ' _ "$worker_list" "$worker_log" "$worker_status" \
    "$source_root" "$destination_root" \
    </dev/null >/dev/null 2>&1 &
  printf '%s\n' "$!" > "$worker_pid"
done

printf 'started_workers=%d state_dir=%s\n' "$workers" "$state_dir"
