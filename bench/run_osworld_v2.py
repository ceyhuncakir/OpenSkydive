#!/usr/bin/env python3
"""Evaluate OpenSkydive (`OpenSkydiveOSWorldAgent`) on local OSWorld 2.1 tasks."""

from __future__ import annotations

import argparse
import atexit
import datetime
import json
import os
import re
import shlex
import signal
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OSWORLD_DIR = Path("/home/ceyhun/Documents/OSWorld-V2")
DEFAULT_LOCAL_TASKS = ["001", "012", "040", "044", "054"]

os.environ.setdefault("DOCKER_HOST", "unix:///var/run/docker.sock")

sys.path.insert(0, str(REPO_ROOT / "bench"))
from osworld_agent import OpenSkydiveOSWorldAgent  # noqa: E402


def _setup_osworld_env(osworld_dir: Path) -> None:
    osworld_str = str(osworld_dir)
    if osworld_str not in sys.path:
        sys.path.insert(0, osworld_str)
    assets_dir = osworld_dir / "cache" / "osworld_v2_assets_v2.1"
    os.environ.setdefault("OSWORLD_FILE_BASE_URL", str(assets_dir))
    os.environ.setdefault("OSWORLD_BENCHMARK_RELEASE", "osworld-v2.1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _patch_docker_provider(ram_gb: int, cpu_cores: int) -> None:
    """Use KVM + usermode port forwarding so Docker QEMU boots on nftables kernels without ip_tables."""
    from desktop_env.providers.docker.provider import DockerProvider

    orig_init = DockerProvider.__init__
    if getattr(orig_init, "_openskydive_patched", False):
        return

    def patched_init(self: DockerProvider, region: str) -> None:
        orig_init(self, region)
        self.environment.update(
            {
                "NETWORK": "user",
                "USER_PORTS": "5000,9222,8080",
                "RAM_SIZE": f"{ram_gb}G",
                "CPU_CORES": str(cpu_cores),
            }
        )

    patched_init._openskydive_patched = True  # type: ignore[attr-defined]
    DockerProvider.__init__ = patched_init


def classify_local_tasks(osworld_dir: Path) -> list[dict[str, Any]]:
    from task_loader import load_task_config

    results: list[dict[str, Any]] = []
    task_dir = osworld_dir / "evaluation_examples" / "task_class"
    for path in sorted(task_dir.glob("task_*.py")):
        tid = path.stem[5:]
        if tid == "029":
            continue
        src = path.read_text(encoding="utf-8")
        if re.search(
            r"WEBSITE_HOST_SUFFIX|website_host|site\.hku\.icu|mailhub|cloudcrm|overleaf|"
            r"aws_console|shopadmin|owncloud|redmine|GITLAB_URL|GITLAB_PRIVATE_TOKEN|gitlab|"
            r"streamview|Tripadvisor|tripadvisor|WEBSITE|user_simulator|phases\s*=|def get_phases|"
            r"\bproxy\s*=\s*True\b|['\"]proxy['\"]\s*:\s*True",
            src,
            re.I,
        ):
            continue
        if re.search(r"https?://(?!localhost|127\.0\.0\.1)", src):
            continue
        if re.search(r"localhost:\d+|127\.0\.0\.1:\d+|0\.0\.0\.0:\d+|requests\.get|urllib\.request", src):
            continue
        try:
            task = load_task_config(None, task_id=tid, base_dir=str(osworld_dir / "evaluation_examples"), domain="tasks", eval_version="v2")
        except Exception:  # noqa: BLE001
            continue
        if task.get("proxy", False):
            continue
        instr = " ".join(str(task["instruction"]).split())
        results.append({"id": tid, "apps": task.get("related_apps", []), "instruction": instr[:120]})
    return results


def _format_bash_result(res: dict[str, Any] | None) -> str:
    if not isinstance(res, dict):
        return "shell (error: controller returned None)"
    rc = res.get("returncode", -1)
    out = (res.get("output") or "").strip()
    err = (res.get("error") or "").strip()
    parts = [f"shell (exit {rc})"]
    if out:
        parts.append(f"stdout:\n{out[:4000]}")
    if err:
        parts.append(f"stderr:\n{err[:2000]}")
    return "\n".join(parts)


def _check_endpoint(url: str) -> str:
    req = urllib.request.Request(f"{url.rstrip('/')}/models")
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["id"]


def run_task(
    tid: str,
    mode: str,
    args: argparse.Namespace,
    osworld_dir: Path,
    active_envs: list[Any],
) -> dict[str, Any]:
    from desktop_env.desktop_env import DesktopEnv
    from task_loader import load_task_config

    example = load_task_config(
        None,
        task_id=tid,
        base_dir=str(osworld_dir / "evaluation_examples"),
        domain="tasks",
        eval_version="v2",
    )
    instruction = str(example["instruction"])
    task_dir = Path(args.result_dir) / f"task_{tid}"
    task_dir.mkdir(parents=True, exist_ok=True)
    traj_path = task_dir / "traj.jsonl"
    traj_path.write_text("", encoding="utf-8")

    env = DesktopEnv(
        path_to_vm=args.path_to_vm,
        action_space="pyautogui",
        provider_name="docker",
        screen_size=(1920, 1080),
        headless=True,
        os_type="Ubuntu",
        enable_proxy=False,
        client_password=args.client_password,
        force_disable_vnc=True,
        force_disable_recording=True,
    )
    active_envs.append(env)
    t_start = time.monotonic()
    shell_calls = 0
    gui_calls = 0
    step_idx = 0
    done = False
    error_msg: str | None = None
    eval_result: Any = 0.0

    try:
        env.reset(task_config=example)
        if args.settle_seconds > 0:
            time.sleep(args.settle_seconds)

        obs = env._get_obs()
        (task_dir / "step_000_init.png").write_bytes(obs["screenshot"])

        shell_log: list[dict[str, str]] = []

        def run_vm_shell(cmd: str) -> str:
            nonlocal shell_calls
            shell_calls += 1
            wrapped = (
                "python3 -c 'import subprocess, sys; "
                "p = subprocess.run([\"bash\", \"-lc\", sys.argv[1]], capture_output=True); "
                "out = p.stdout; "
                "sys.stdout.write(f\"[binary output suppressed: {len(out)} bytes; use python3/libreoffice/pdftotext instead of cat]\\n\" if b\"\\x00\" in out[:4096] else out[:12288].decode(\"utf-8\", \"replace\")); "
                "sys.stderr.write(p.stderr[:4096].decode(\"utf-8\", \"replace\")); "
                "sys.exit(p.returncode)' " + shlex.quote(cmd)
            )
            res = env.controller.run_bash_script(wrapped, timeout=30)
            formatted = _format_bash_result(res)
            shell_log.append({"command": cmd, "output": formatted[:2000]})
            return formatted

        agent = OpenSkydiveOSWorldAgent(
            endpoint=args.endpoint,
            grounder_endpoint=args.grounder_endpoint,
            planner_model=args.planner_model,
            grounder_model=args.grounder_model,
            allow_shell=(mode == "hybrid"),
            reflect_every=args.reflect_every,
            max_images=args.max_images,
            keep_images=args.keep_images,
            shell_executor=run_vm_shell if mode == "hybrid" else None,
            obs_refresher=env._get_obs,
            shell_as_step=True,
            client_password=args.client_password,
        )

        while not done and step_idx < args.max_steps:
            if (time.monotonic() - t_start) > args.task_timeout:
                error_msg = f"task timed out after {args.task_timeout}s"
                break
            response, actions = agent.predict(instruction, obs)
            if not actions:
                actions = ["DONE"]
            for action in actions:
                step_idx += 1
                if action != "DONE" and not action.startswith("import time; time.sleep(0.10)"):
                    gui_calls += 1
                obs, reward, step_done, info = env.step(action, args.sleep_after_execution)
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                shot_name = f"step_{step_idx:03d}.png"
                if obs and obs.get("screenshot"):
                    (task_dir / shot_name).write_bytes(obs["screenshot"])
                rec = {
                    "step_num": step_idx,
                    "timestamp": ts,
                    "response": response,
                    "action": action,
                    "reward": reward,
                    "done": step_done,
                    "screenshot_file": shot_name,
                }
                with traj_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if step_done:
                    done = True
                    break

        eval_result = env.evaluate()
    except Exception as exc:  # noqa: BLE001
        error_msg = f"{type(exc).__name__}: {exc}"
        try:
            eval_result = env.evaluate()
        except Exception:  # noqa: BLE001
            eval_result = 0.0
    finally:
        try:
            env.close()
        finally:
            if env in active_envs:
                active_envs.remove(env)

    score = float(eval_result.get("score", 0.0)) if isinstance(eval_result, dict) else float(eval_result)
    wall_s = round(time.monotonic() - t_start, 2)
    if shell_log:
        (task_dir / "shell_log.json").write_text(json.dumps(shell_log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (task_dir / "result.txt").write_text(f"{score}\n", encoding="utf-8")
    payload = {
        "task_id": tid,
        "mode": mode,
        "score": score,
        "steps": step_idx,
        "shell_calls": shell_calls,
        "gui_calls": gui_calls,
        "wall_s": wall_s,
        "error": error_msg,
        "eval_detail": eval_result,
    }
    (task_dir / "result.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(
        f"TASK {tid} [{mode}] score={score:.2f} steps={step_idx} shell={shell_calls} gui={gui_calls} "
        f"wall={wall_s:.1f}s" + (f" err={error_msg}" if error_msg else ""),
        flush=True,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--osworld-dir", type=Path, default=DEFAULT_OSWORLD_DIR)
    ap.add_argument("--path-to-vm", default=str(DEFAULT_OSWORLD_DIR / "docker_vm_data" / "osworld-v2-ubuntu-x86.qcow2"))
    ap.add_argument("--tasks", default=",".join(DEFAULT_LOCAL_TASKS))
    ap.add_argument("--list-local", action="store_true")
    ap.add_argument("--mode", choices=["hybrid", "gui"], default="hybrid")
    ap.add_argument("--endpoint", default="http://127.0.0.1:8021/v1")
    ap.add_argument("--grounder-endpoint", default="http://127.0.0.1:8023/v1")
    ap.add_argument("--planner-model", default=None)
    ap.add_argument("--grounder-model", default=None)
    ap.add_argument("--max-steps", type=int, default=40)
    ap.add_argument("--sleep-after-execution", type=float, default=0.5)
    ap.add_argument("--settle-seconds", type=float, default=15.0)
    ap.add_argument("--reflect-every", type=int, default=5)
    ap.add_argument("--max-images", type=int, default=2)
    ap.add_argument("--keep-images", type=int, default=1)
    ap.add_argument("--client-password", default="osworld-public-evaluation")
    ap.add_argument("--ram-gb", type=int, default=6)
    ap.add_argument("--cpu-cores", type=int, default=4)
    ap.add_argument("--task-timeout", type=int, default=420)
    ap.add_argument("--result-dir", default=None)
    args = ap.parse_args()

    _setup_osworld_env(args.osworld_dir)
    if args.list_local:
        rows = classify_local_tasks(args.osworld_dir)
        print(f"Found {len(rows)} pure-local tasks:")
        for row in rows:
            print(f"  {row['id']}  apps={row['apps']}  {row['instruction']}")
        return

    if not args.result_dir:
        args.result_dir = str(REPO_ROOT / "bench" / "results" / "osworld_v2.1" / args.mode)

    _patch_docker_provider(args.ram_gb, args.cpu_cores)
    planner_id = _check_endpoint(args.endpoint)
    grounder_id = _check_endpoint(args.grounder_endpoint) if args.grounder_endpoint else None
    print(f"Endpoints ready: planner={planner_id} ({args.endpoint}), grounder={grounder_id} ({args.grounder_endpoint})", flush=True)

    active_envs: list[Any] = []

    def cleanup_envs(*_a: Any) -> None:
        for env in list(active_envs):
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass

    atexit.register(cleanup_envs)
    signal.signal(signal.SIGINT, lambda *a: (cleanup_envs(), sys.exit(130)))
    signal.signal(signal.SIGTERM, lambda *a: (cleanup_envs(), sys.exit(143)))

    task_ids = [t.strip().zfill(3) for t in args.tasks.split(",") if t.strip()]
    results: list[dict[str, Any]] = []
    for tid in task_ids:
        results.append(run_task(tid, args.mode, args, args.osworld_dir, active_envs))

    n = max(1, len(results))
    summary = {
        "mode": args.mode,
        "planner_model": planner_id,
        "grounder_model": grounder_id,
        "tasks": results,
        "pass_count": sum(1 for r in results if r["score"] >= 1.0),
        "mean_score": round(sum(r["score"] for r in results) / n, 4),
        "avg_steps": round(sum(r["steps"] for r in results) / n, 2),
        "avg_wall_s": round(sum(r["wall_s"] for r in results) / n, 2),
    }
    Path(args.result_dir).mkdir(parents=True, exist_ok=True)
    summary_path = Path(args.result_dir) / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\nSUMMARY [{args.mode}]: pass={summary['pass_count']}/{len(results)} "
        f"mean_score={summary['mean_score']:.4f} avg_steps={summary['avg_steps']} avg_wall={summary['avg_wall_s']}s -> {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
