#!/usr/bin/env python3
"""一键把大文件分卷上传到 123 网盘，并生成分享链接。

使用前：
    1. 按 docs/123pan_large_file_transfer.md 安装 123pan-uploader-cli。
    2. 默认工具目录是 /tmp/123pan-uploader-cli；先运行其中的 app.py 登录一次。
    3. 不要把 123 网盘账号、密码或 123pan.txt 写进本脚本或提交到仓库。

最简单的用法（在仓库根目录执行）：
    python scripts/upload_to_123pan.py checkpoints/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_20260807_201039/ema_checkpoint_step_52000.pth
默认远端名称是“文件的上一级目录名 + 文件名（去掉扩展名）”。例如：
    /path/run_20260715/ema_final_checkpoint.pth
会使用：
    run_20260715_ema_final_checkpoint

如果上传中断，复用终端中提示的本地分卷目录：
python scripts/upload_to_123pan.py \
  checkpoints/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket/v2_stage2_encoded_state_latent_space_REPA_h50_randobj_pick_bucket_20260805_003451/ema_checkpoint_step_60000.pth \
  --resume

如有需要，也可以用 --remote-name 手动覆盖默认名称。

默认行为：
    - 将原文件切成 2 MiB 分卷，同时计算 SHA256。
    - 附带 Windows PowerShell 合并和校验脚本。
    - 上传时绕过代理，完成后核对远端文件并创建无提取码分享链接。
    - 成功后删除本地临时分卷；加 --keep-parts 可保留。
    - 可运行 ``python scripts/upload_to_123pan.py --help`` 查看全部参数。
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


PROXY_VARIABLES = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)

SHARE_CREATE_ATTEMPTS = 3
SHARE_RETRY_BASE_DELAY_SECONDS = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Upload a file to 123Pan as small parts, add a Windows merge script, "
            "verify the remote folder, and print a share link."
        )
    )
    parser.add_argument("file", type=Path, help="File to upload")
    parser.add_argument(
        "--cli-dir",
        type=Path,
        default=Path(os.environ.get("PAN123_CLI_DIR", "/tmp/123pan-uploader-cli")),
        help="123pan-uploader-cli directory (default: %(default)s)",
    )
    parser.add_argument(
        "--part-size-mib",
        type=int,
        default=2,
        help="Part size in MiB (default: %(default)s)",
    )
    parser.add_argument(
        "--remote-name",
        help=(
            "Remote folder/share name "
            "(default: <parent-directory>_<filename-without-extension>)"
        ),
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="Local parts directory (default: /tmp/<remote-name>)",
    )
    parser.add_argument(
        "--keep-parts",
        action="store_true",
        help="Keep the temporary local parts after a successful upload",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse and validate an existing --work-dir after an interrupted run",
    )
    return parser.parse_args()


def safe_remote_name(source: Path) -> str:
    raw_name = f"{source.parent.name}_{source.stem}"
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._")
    return safe_name or "upload"


def validate(args: argparse.Namespace) -> tuple[Path, Path, Path, str]:
    source = args.file.expanduser().resolve()
    cli_dir = args.cli_dir.expanduser().resolve()
    if not source.is_file():
        raise SystemExit(f"File does not exist: {source}")
    if args.part_size_mib <= 0:
        raise SystemExit("--part-size-mib must be positive")
    if not (cli_dir / "app.py").is_file():
        raise SystemExit(f"123Pan uploader is missing: {cli_dir / 'app.py'}")
    if not (cli_dir / "123pan.txt").is_file():
        raise SystemExit(
            f"Login cache is missing: {cli_dir / '123pan.txt'}\n"
            f"Log in first with: cd {cli_dir} && python app.py"
        )

    remote_name = args.remote_name or safe_remote_name(source)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", remote_name):
        raise SystemExit("--remote-name may contain only letters, digits, '.', '_', and '-'")
    work_dir = (args.work_dir or Path("/tmp") / remote_name).expanduser().resolve()
    if work_dir.exists() and not args.resume:
        raise SystemExit(f"Work directory already exists: {work_dir}")
    if args.resume and not work_dir.is_dir():
        raise SystemExit(f"Resume work directory does not exist: {work_dir}")
    return source, cli_dir, work_dir, remote_name


def split_and_hash(source: Path, work_dir: Path, part_size: int) -> tuple[str, int]:
    work_dir.mkdir(parents=True)
    digest = hashlib.sha256()
    part_count = 0
    total_size = source.stat().st_size

    print(f"Source: {source}", flush=True)
    print(f"Size: {total_size} bytes", flush=True)
    print(f"Creating {part_size // (1024 * 1024)} MiB parts in {work_dir}", flush=True)

    with source.open("rb") as input_file:
        while True:
            chunk = input_file.read(part_size)
            if not chunk:
                break
            digest.update(chunk)
            part_path = work_dir / f"{source.name}.part-{part_count:05d}"
            part_path.write_bytes(chunk)
            part_count += 1
            if part_count % 100 == 0:
                print(f"Created {part_count} parts...", flush=True)

    sha256 = digest.hexdigest()
    (work_dir / f"{source.name}.sha256.txt").write_text(
        f"{sha256}  {source.name}\n", encoding="utf-8"
    )
    return sha256, part_count


def write_merge_script(work_dir: Path, source: Path, sha256: str) -> None:
    filename = source.name.replace("'", "''")
    script = f'''$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$fileName = '{filename}'
$outputPath = Join-Path $scriptDir $fileName
$expectedSize = {source.stat().st_size}
$expectedSha256 = "{sha256}"

$parts = Get-ChildItem -Path $scriptDir -Filter "$fileName.part-*" | Sort-Object Name
if ($parts.Count -eq 0) {{ throw "No file parts found in $scriptDir" }}
if (Test-Path $outputPath) {{ Remove-Item $outputPath }}

$out = [System.IO.File]::Open($outputPath, [System.IO.FileMode]::CreateNew)
try {{
    foreach ($part in $parts) {{
        Write-Host "Merging $($part.Name)"
        $in = [System.IO.File]::OpenRead($part.FullName)
        try {{ $in.CopyTo($out) }} finally {{ $in.Dispose() }}
    }}
}} finally {{ $out.Dispose() }}

$actualSize = (Get-Item $outputPath).Length
if ($actualSize -ne $expectedSize) {{
    throw "Size mismatch: expected $expectedSize, got $actualSize"
}}
$actualSha256 = (Get-FileHash -Algorithm SHA256 $outputPath).Hash.ToLowerInvariant()
if ($actualSha256 -ne $expectedSha256) {{
    throw "SHA256 mismatch: expected $expectedSha256, got $actualSha256"
}}
Write-Host "Merged successfully: $outputPath"
Write-Host "SHA256: $actualSha256"
'''
    (work_dir / "merge_file.ps1").write_text(script, encoding="utf-8-sig")
    (work_dir / "README_download.txt").write_text(
        "Download this entire folder, then run in PowerShell:\n"
        "powershell -ExecutionPolicy Bypass -File .\\merge_file.ps1\n",
        encoding="utf-8",
    )


def validate_existing_parts(source: Path, work_dir: Path) -> tuple[str, int]:
    checksum_path = work_dir / f"{source.name}.sha256.txt"
    if not checksum_path.is_file():
        raise RuntimeError(f"Resume checksum file is missing: {checksum_path}")
    fields = checksum_path.read_text(encoding="utf-8").strip().split(maxsplit=1)
    if len(fields) != 2 or fields[1] != source.name:
        raise RuntimeError(f"Invalid resume checksum file: {checksum_path}")
    sha256 = fields[0]
    if not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise RuntimeError(f"Invalid SHA256 in {checksum_path}")

    parts = sorted(work_dir.glob(f"{source.name}.part-*"))
    if not parts:
        raise RuntimeError(f"No existing parts found in {work_dir}")
    expected_names = [f"{source.name}.part-{index:05d}" for index in range(len(parts))]
    if [part.name for part in parts] != expected_names:
        raise RuntimeError("Resume parts are not a contiguous zero-based sequence")
    total_part_size = sum(part.stat().st_size for part in parts)
    if total_part_size != source.stat().st_size:
        raise RuntimeError(
            f"Resume part size mismatch: expected {source.stat().st_size}, "
            f"got {total_part_size}"
        )
    print(f"Reusing {len(parts)} validated parts from {work_dir}", flush=True)
    return sha256, len(parts)


def upload(cli_dir: Path, work_dir: Path, resume: bool) -> int:
    env = os.environ.copy()
    for variable in PROXY_VARIABLES:
        env.pop(variable, None)

    command = [
        sys.executable,
        "app.py",
        str(work_dir),
        "-k",
    ]
    if not resume:
        command.append("--no-skip")
    print("Uploading to 123Pan without proxy...", flush=True)
    process = subprocess.Popen(
        command,
        cwd=cli_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    folder_id = None
    failed_count = None
    for line in process.stdout:
        print(line, end="", flush=True)
        folder_match = re.search(r"Directory created: .+, ID: (\d+)", line)
        if folder_match:
            folder_id = int(folder_match.group(1))
        failed_match = re.search(r"^\s*Failed:\s*(\d+)\s*$", line)
        if failed_match:
            failed_count = int(failed_match.group(1))
    return_code = process.wait()
    if return_code != 0 or failed_count != 0 or folder_id is None:
        raise RuntimeError(
            "Upload did not complete cleanly "
            f"(exit={return_code}, failed={failed_count}, folder_id={folder_id})"
        )
    return folder_id


def verify_and_share(
    cli_dir: Path, folder_id: int, work_dir: Path, share_name: str
) -> str:
    old_cwd = Path.cwd()
    sys.path.insert(0, str(cli_dir))
    os.chdir(cli_dir)
    try:
        import requests
        from tosasitill_123pan.class123 import Pan123
        from tosasitill_123pan import config

        pan = Pan123(readfile=True, input_pwd=False)
        pan.parentFileId = folder_id
        pan.parentFileList = [0, folder_id]
        if pan.get_dir() != 0:
            raise RuntimeError(f"Cannot list remote folder {folder_id}")

        local_names = {item.name for item in work_dir.iterdir() if item.is_file()}
        remote_names = {
            item["FileName"] for item in pan.list if item.get("Type") == 0
        }
        missing = sorted(local_names - remote_names)
        if missing:
            preview = ", ".join(missing[:10])
            raise RuntimeError(
                f"Remote verification failed: {len(missing)} files missing ({preview})"
            )
        if len(remote_names) != len(local_names):
            print(
                f"Warning: remote folder has {len(remote_names)} files; "
                f"local folder has {len(local_names)} files.",
                flush=True,
            )

        request_payload = {
            "driveId": 0,
            "expiration": "2030-12-31T23:59:59+08:00",
            "fileIdList": str(folder_id),
            "shareName": share_name,
            "sharePwd": "",
        }
        # Share creation can take longer than the CLI's 10-second "short"
        # timeout after a large directory upload. Use separate connect/read
        # timeouts and retry only transient transport/server failures.
        request_timeout = (config.TIMEOUT_SHORT, config.TIMEOUT_LONG)
        last_error: Exception | None = None
        for attempt in range(1, SHARE_CREATE_ATTEMPTS + 1):
            try:
                response = requests.post(
                    config.URL_SHARE_CREATE,
                    headers=pan.headerLogined,
                    json=request_payload,
                    timeout=request_timeout,
                )
                response.raise_for_status()
                payload = response.json()
            except (
                requests.exceptions.Timeout,
                requests.exceptions.ConnectionError,
            ) as error:
                last_error = error
            except requests.exceptions.HTTPError as error:
                status_code = (
                    error.response.status_code
                    if error.response is not None
                    else None
                )
                if status_code != 429 and (status_code is None or status_code < 500):
                    raise
                last_error = error
            except ValueError as error:
                # A proxy/CDN can occasionally return a truncated or non-JSON
                # response even though the HTTP request itself completed.
                last_error = error
            else:
                if payload.get("code") != 0:
                    raise RuntimeError(f"Share creation failed: {payload}")
                try:
                    share_key = payload["data"]["ShareKey"]
                except (KeyError, TypeError) as error:
                    raise RuntimeError(
                        f"Share creation returned an invalid response: {payload}"
                    ) from error
                return f"{config.BASE_URL}/s/{share_key}"

            if attempt < SHARE_CREATE_ATTEMPTS:
                delay = SHARE_RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1))
                print(
                    f"Share creation attempt {attempt}/{SHARE_CREATE_ATTEMPTS} "
                    f"failed: {last_error}. Retrying in {delay}s...",
                    flush=True,
                )
                time.sleep(delay)

        raise RuntimeError(
            f"Share creation failed after {SHARE_CREATE_ATTEMPTS} attempts"
        ) from last_error
    finally:
        os.chdir(old_cwd)


def main() -> None:
    args = parse_args()
    source, cli_dir, work_dir, remote_name = validate(args)
    try:
        if args.resume:
            sha256, part_count = validate_existing_parts(source, work_dir)
        else:
            sha256, part_count = split_and_hash(
                source, work_dir, args.part_size_mib * 1024 * 1024
            )
            write_merge_script(work_dir, source, sha256)
        print(f"SHA256: {sha256}", flush=True)
        print(f"Parts: {part_count}", flush=True)
        # The child process and the in-process verification/share requests should
        # both connect directly. This does not modify the calling shell's env.
        for variable in PROXY_VARIABLES:
            os.environ.pop(variable, None)
        folder_id = upload(cli_dir, work_dir, args.resume)
        share_url = verify_and_share(cli_dir, folder_id, work_dir, remote_name)
    except Exception:
        print(f"Local parts preserved for diagnosis/resume: {work_dir}", file=sys.stderr)
        raise

    print("\nTransfer completed", flush=True)
    print(f"Remote folder ID: {folder_id}", flush=True)
    print(f"Share URL: {share_url}", flush=True)
    print("Extraction code: none", flush=True)
    print(f"SHA256: {sha256}", flush=True)
    if args.keep_parts:
        print(f"Local parts kept: {work_dir}", flush=True)
    else:
        shutil.rmtree(work_dir)
        print(f"Removed temporary local parts: {work_dir}", flush=True)


if __name__ == "__main__":
    main()
