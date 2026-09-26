#!/usr/bin/env bash
set -u

source_root='/data/archive/anonymous/processed_data/EgoVerse_human_hybrid_384_video_v1'
destination_root='/media/anonymous/许晏景昊/EgoVerse_human_hybrid_384_video_v1'
state_dir='/tmp/egoverse_migration_16'
final_dir='/tmp/egoverse_migration_final'
final_log="$final_dir/finalize.log"
expected_source='/data/archive/anonymous/processed_data/EgoVerse_human_hybrid_384_video_v1'
expected_destination='/media/anonymous/许晏景昊/EgoVerse_human_hybrid_384_video_v1'

mkdir -p "$final_dir"
exec 9>"$final_dir/finalize.lock"
flock -n 9 || exit 0
exec >>"$final_log" 2>&1

rm -f "$final_dir/FAILED" "$final_dir/VERIFIED"

printf '%s finalize_started\n' "$(date '+%F %T %z')"

source_resolved=$(readlink -f -- "$source_root")
destination_resolved=$(readlink -f -- "$destination_root")
if [ "$source_resolved" != "$expected_source" ] || \
   [ "$destination_resolved" != "$expected_destination" ]; then
  printf '%s unsafe_resolved_path source=%s destination=%s\n' \
    "$(date '+%F %T %z')" "$source_resolved" "$destination_resolved"
  touch "$final_dir/FAILED"
  exit 2
fi

if [ ! -d "$source_root" ] || [ ! -d "$destination_root" ]; then
  printf '%s missing_source_or_destination\n' "$(date '+%F %T %z')"
  touch "$final_dir/FAILED"
  exit 3
fi

successful=0
failed=0
for worker in $(seq 0 15); do
  status_file="$state_dir/worker_${worker}.status"
  if [ ! -f "$status_file" ]; then
    printf '%s missing_worker_status worker=%d\n' "$(date '+%F %T %z')" "$worker"
    touch "$final_dir/FAILED"
    exit 4
  fi
  status=$(cat "$status_file")
  if [ "$status" = 0 ]; then successful=$((successful + 1)); else failed=$((failed + 1)); fi
done
if [ "$successful" -ne 16 ] || [ "$failed" -ne 0 ]; then
  printf '%s worker_status_not_clean successful=%d failed=%d\n' \
    "$(date '+%F %T %z')" "$successful" "$failed"
  touch "$final_dir/FAILED"
  exit 5
fi

make_manifest() {
  root=$1
  output=$2
  (
    cd "$root" || exit 1
    find . -mindepth 1 -type d -printf 'd\t%P\n'
    find . -mindepth 1 -type f -printf 'f\t%P\t%s\n'
    find . -mindepth 1 -type l -printf 'l\t%P\t%l\n'
  ) | LC_ALL=C sort > "$output"
}

make_manifest "$source_root" "$final_dir/source.before.manifest"
make_manifest "$destination_root" "$final_dir/destination.before.manifest"
if ! cmp -s "$final_dir/source.before.manifest" "$final_dir/destination.before.manifest"; then
  printf '%s manifest_mismatch_before_checksum\n' "$(date '+%F %T %z')"
  diff -u "$final_dir/source.before.manifest" "$final_dir/destination.before.manifest" \
    > "$final_dir/manifest.before.diff" || true
  touch "$final_dir/FAILED"
  exit 6
fi
printf '%s manifest_match_before_checksum\n' "$(date '+%F %T %z')"

checksum_pids=''
for worker in $(seq 0 15); do
  checksum_log="$final_dir/checksum_worker_${worker}.log"
  checksum_status="$final_dir/checksum_worker_${worker}.status"
  rm -f "$checksum_log" "$checksum_status"
  (
    rsync -rci --dry-run --files-from="$state_dir/worker_${worker}.txt" \
      --no-owner --no-group --no-perms --omit-dir-times \
      "$source_root/" "$destination_root/" > "$checksum_log" 2>&1
    printf '%s\n' "$?" > "$checksum_status"
  ) &
  checksum_pids="$checksum_pids $!"
done

checksum_wait_rc=0
for checksum_pid in $checksum_pids; do
  wait "$checksum_pid" || checksum_wait_rc=$?
done

checksum_failed=0
checksum_differences=0
for worker in $(seq 0 15); do
  status=$(cat "$final_dir/checksum_worker_${worker}.status" 2>/dev/null || echo 255)
  [ "$status" = 0 ] || checksum_failed=$((checksum_failed + 1))
  if [ -s "$final_dir/checksum_worker_${worker}.log" ]; then
    checksum_differences=$((checksum_differences + 1))
  fi
done
if [ "$checksum_wait_rc" -ne 0 ] || [ "$checksum_failed" -ne 0 ] || \
   [ "$checksum_differences" -ne 0 ]; then
  printf '%s checksum_verification_failed wait_rc=%d failed=%d differences=%d\n' \
    "$(date '+%F %T %z')" "$checksum_wait_rc" "$checksum_failed" "$checksum_differences"
  touch "$final_dir/FAILED"
  exit 7
fi
printf '%s checksum_verification_passed\n' "$(date '+%F %T %z')"

make_manifest "$source_root" "$final_dir/source.after.manifest"
make_manifest "$destination_root" "$final_dir/destination.after.manifest"
if ! cmp -s "$final_dir/source.before.manifest" "$final_dir/source.after.manifest" || \
   ! cmp -s "$final_dir/source.after.manifest" "$final_dir/destination.after.manifest"; then
  printf '%s manifest_changed_during_checksum\n' "$(date '+%F %T %z')"
  touch "$final_dir/FAILED"
  exit 8
fi

touch "$final_dir/VERIFIED"
printf '%s migration_verified; source_preserved_awaiting_explicit_delete_approval=%s\n' \
  "$(date '+%F %T %z')" "$source_resolved"
