"""COS startup script and GCE instance JSON spec rendering (P0-8 hardened)."""

from __future__ import annotations

import shlex
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from ..resources.catalog import intraop_env_vars
from ..vertex_submit import VERTEX_BOOTSTRAP_CODE

if TYPE_CHECKING:
    from collections.abc import Sequence


from .plan import (
    COS_IMAGE as _COS_IMAGE,
)
from .plan import (
    GceInstancePlan,
)


def build_gce_startup_script(
    plan: GceInstancePlan,
    driver_args: Sequence[str] = (),
    *,
    project_id: str = "project",
    zone: str = "us-central1-a",
) -> str:
    """Render the Container-Optimized OS startup script with `trap cleanup EXIT` self-delete (pure).

    Uses only POSIX shell + `curl` + `sed` + `docker` so it has zero dependency on a host Python
    installation on Container-Optimized OS (`cos-stable`).
    """
    registry_host = (
        plan.image_uri.split("/", 1)[0] if "/" in plan.image_uri else "us-docker.pkg.dev"
    )
    threads = plan.resource_plan.slot.cores if plan.resource_plan is not None else 1
    env_flags = [
        "-e",
        "SF_VM_RUNTIME=gce",
        "-e",
        "SF_WORKER_RANK=0",
        "-e",
        "SF_WORKER_COUNT=1",
    ]
    for k, v in sorted(intraop_env_vars(threads, include_omp=True).items()):
        env_flags.extend(["-e", f"{k}={v}"])

    gpu_setup = ""
    gpu_docker_flags: list[str] = []
    if plan.accelerator_count > 0:
        gpu_setup = (
            "cos-extensions install gpu\n"
            "mount --bind /var/lib/nvidia /var/lib/nvidia\n"
            "mount -o remount,exec /var/lib/nvidia\n"
        )
        gpu_docker_flags = [
            "--volume",
            "/var/lib/nvidia/lib64:/usr/local/nvidia/lib64",
            "--volume",
            "/var/lib/nvidia/bin:/usr/local/nvidia/bin",
            *[
                tok
                for idx in range(max(1, int(plan.accelerator_count)))
                for tok in ("--device", f"/dev/nvidia{idx}:/dev/nvidia{idx}")
            ],
            "--device",
            "/dev/nvidiactl:/dev/nvidiactl",
            "--device",
            "/dev/nvidia-uvm:/dev/nvidia-uvm",
            "-e",
            "LD_LIBRARY_PATH=/usr/local/nvidia/lib64",
        ]

    cmd_tokens = [
        "docker",
        "run",
        "--rm",
        *env_flags,
        *gpu_docker_flags,
        plan.image_uri,
        "/opt/venv/bin/python",
        "-c",
        VERTEX_BOOTSTRAP_CODE,
        "--package-uri",
        plan.package_uri,
        *driver_args,
    ]
    docker_cmd = " ".join(shlex.quote(tok) for tok in cmd_tokens)
    encoded_obj = quote(plan.status_object, safe="")
    registry_url_q = shlex.quote("https://" + registry_host)

    return (
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        "export HOME=/tmp\n"
        "export DOCKER_CONFIG=/tmp/.docker\n"
        f"PROJECT_ID={shlex.quote(project_id)}\n"
        f"ZONE={shlex.quote(zone)}\n"
        f"INSTANCE_NAME={shlex.quote(plan.instance_name)}\n"
        f"STATUS_BUCKET={shlex.quote(plan.status_bucket)}\n"
        f"STATUS_OBJECT_ENC={shlex.quote(encoded_obj)}\n"
        "LOG_FILE=/tmp/sf_container.log\n"
        ': > "$LOG_FILE"\n'
        "BOOT_EPOCH=$(date +%s)\n"
        "EXEC_START_EPOCH=$BOOT_EPOCH\n"
        "\n"
        "get_token() {\n"
        "  curl -sf --connect-timeout 10 --max-time 30 --retry 3 -H 'Metadata-Flavor: Google' \\\n"
        "    'http://metadata.google.internal/computeMetadata/v1/"
        "instance/service-accounts/default/token' \\\n"
        '    | sed -n \'s/.*"access_token"[[:space:]]*:[[:space:]]*"\\([^"]*\\)".*/\\1/p\'\n'
        "}\n"
        "\n"
        "upload_status() {\n"
        '  local st="$1"\n'
        '  local rc="$2"\n'
        '  local detail="$3"\n'
        "  local end_epoch\n"
        "  end_epoch=$(date +%s)\n"
        "  local exec_s=$((end_epoch - EXEC_START_EPOCH))\n"
        '  if [ -n "$STATUS_BUCKET" ]; then\n'
        "    local tok\n"
        "    tok=$(get_token || true)\n"
        '    printf \'{"status":"%s","exit_code":%s,"instance":"%s",'
        '"zone":"%s","detail":"%s","boot_epoch":%s,"exec_start_epoch":%s,'
        '"end_epoch":%s,"execute_s":%s}\\n\' \\\n'
        '      "$st" "$rc" "$INSTANCE_NAME" "$ZONE" "$detail" \\\n'
        '      "$BOOT_EPOCH" "$EXEC_START_EPOCH" "$end_epoch" "$exec_s" \\\n'
        "      | curl -sf --connect-timeout 10 --max-time 30 --retry 3 \\\n"
        '        -X POST -H "Authorization: Bearer ${tok}" \\\n'
        "        -H 'Content-Type: application/json' --data-binary @- \\\n"
        '        "https://storage.googleapis.com/upload/storage/v1/b/'
        '${STATUS_BUCKET}/o?uploadType=media&name=${STATUS_OBJECT_ENC}" >/dev/null || true\n'
        "  fi\n"
        "}\n"
        "\n"
        "cleanup() {\n"
        "  local rc=$?\n"
        "  trap - EXIT\n"
        "  local st='FAILED'\n"
        '  if [ "$rc" -eq 0 ]; then\n'
        "    st='SUCCEEDED'\n"
        "  fi\n"
        "  local tail_msg=''\n"
        '  if [ -f "$LOG_FILE" ]; then\n'
        '    tail_msg=$(tail -n 25 "$LOG_FILE" | '
        "tr '\\000-\\037\"\\\\' ' ' | cut -c 1-800 || true)\n"
        "  fi\n"
        '  upload_status "$st" "$rc" "$tail_msg"\n'
        "  local tok\n"
        "  tok=$(get_token || true)\n"
        "  curl -sf --connect-timeout 10 --max-time 30 --retry 3 \\\n"
        '    -X DELETE -H "Authorization: Bearer ${tok}" \\\n'
        '    "https://compute.googleapis.com/compute/v1/projects/'
        '${PROJECT_ID}/zones/${ZONE}/instances/${INSTANCE_NAME}" >/dev/null || true\n'
        "  shutdown -h now >/dev/null 2>&1 || poweroff >/dev/null 2>&1 || true\n"
        "}\n"
        "trap cleanup EXIT\n"
        "\n"
        "upload_status 'RUNNING' 'null' ''\n"
        f"{gpu_setup}"
        "TOKEN=$(get_token)\n"
        'echo "$TOKEN" | docker login -u oauth2accesstoken '
        f'--password-stdin {registry_url_q} >>"$LOG_FILE" 2>&1\n'
        f'docker pull {shlex.quote(plan.image_uri)} >>"$LOG_FILE" 2>&1\n'
        "EXEC_START_EPOCH=$(date +%s)\n"
        f'{docker_cmd} >>"$LOG_FILE" 2>&1\n'
    )


def build_gce_instance_spec_dict(
    plan: GceInstancePlan,
    driver_args: Sequence[str] = (),
    *,
    project_id: str = "project",
    zone: str = "us-central1-a",
    labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build the Compute Engine ``instances.insert`` REST request body (pure).

    Enforces triple-redundant zero-orphan lifecycle guarantees:
    1. ``scheduling.maxRunDuration`` + ``scheduling.instanceTerminationAction = "DELETE"`` +
       ``scheduling.automaticRestart = False`` (hypervisor-level hard TTL deletion).
    2. ``metadata.items[startup-script]`` with ``trap cleanup EXIT`` self-deletion via GCE REST API.
    3. ``disks[0].autoDelete = True`` so the boot persistent disk never outlives the VM.
    """
    startup_script = build_gce_startup_script(plan, driver_args, project_id=project_id, zone=zone)
    on_host_maintenance = (
        "MIGRATE"
        if plan.accelerator_count == 0 and str(plan.machine_type).startswith("e2-")
        else "TERMINATE"
    )
    spec: dict[str, Any] = {
        "name": plan.instance_name,
        "machineType": f"zones/{zone}/machineTypes/{plan.machine_type}",
        "scheduling": {
            "automaticRestart": False,
            "onHostMaintenance": on_host_maintenance,
            "maxRunDuration": {"seconds": str(plan.max_run_duration_seconds)},
            "instanceTerminationAction": "DELETE",
        },
        "disks": [
            {
                "boot": True,
                "autoDelete": True,
                "initializeParams": {
                    "sourceImage": _COS_IMAGE,
                    "diskSizeGb": str(plan.boot_disk_gb),
                    "diskType": f"zones/{zone}/diskTypes/pd-balanced",
                },
            }
        ],
        "networkInterfaces": [
            {
                "subnetwork": plan.subnetwork_uri,
            }
        ],
        "metadata": {
            "items": [
                {"key": "startup-script", "value": startup_script},
                {"key": "google-logging-enabled", "value": "true"},
            ]
        },
    }
    if plan.service_account:
        spec["serviceAccounts"] = [
            {
                "email": plan.service_account,
                "scopes": ["https://www.googleapis.com/auth/cloud-platform"],
            }
        ]
    if plan.accelerator_count > 0 and plan.accelerator_type:
        spec["guestAccelerators"] = [
            {
                "acceleratorType": f"zones/{zone}/acceleratorTypes/{plan.accelerator_type}",
                "acceleratorCount": plan.accelerator_count,
            }
        ]
    if labels:
        spec["labels"] = dict(labels)
    return spec
