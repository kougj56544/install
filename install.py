#!/usr/bin/env python3
"""
Instabox AI Server Manager
- Installs/checks llama.cpp, SillyTavern and cloudflared
- Downloads and manages local GGUF models
- Always presents a model-selection menu before starting llama.cpp
- Can create systemd services for automatic startup
"""

import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from getpass import getpass
from pathlib import Path

BASE = Path("/data/ai")
MODELS = BASE / "models"
LOGS = BASE / "logs"
CONFIG = BASE / "config"
ST_DIR = BASE / "SillyTavern"
SETTINGS_FILE = CONFIG / "settings.json"
MODEL_PID = LOGS / "llama.pid"
ST_PID = LOGS / "sillytavern.pid"
DEFAULT_MODEL_PORT = 9931
DEFAULT_ST_PORT = 8000

for directory in (MODELS, LOGS, CONFIG):
    directory.mkdir(parents=True, exist_ok=True)


def load_settings():
    try:
        data = json.loads(SETTINGS_FILE.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


settings = load_settings()


def save_settings():
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2))
    SETTINGS_FILE.chmod(0o600)


def pause():
    try:
        input("\nPress Enter to return to menu...")
    except EOFError:
        pass


def run(cmd, check=True, **kwargs):
    print("\n$", " ".join(map(str, cmd)))
    return subprocess.run(cmd, check=check, text=True, **kwargs)


def have(name):
    return shutil.which(name) is not None


def output(cmd):
    return subprocess.run(
        cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ).stdout.strip()


def install_system_packages():
    if not have("apt-get"):
        print("This automatic installer currently supports Debian/Ubuntu (apt).")
        return
    run(["sudo", "apt-get", "update"])
    run([
        "sudo", "apt-get", "install", "-y",
        "git", "curl", "wget", "ca-certificates",
        "build-essential", "python3", "nodejs", "npm"
    ])


def install_llama():
    if have("llama"):
        print(output(["llama", "--version"]) or "llama command found.")
        return
    print("Installing llama.cpp using the llama.cpp installer...")
    run(["bash", "-lc", "curl -fsSL https://llama.app/install.sh | sh"])
    print("Installer finished. If `llama` is not found, open a new shell and retry.")


def install_sillytavern():
    if not have("git"):
        install_system_packages()
    if not have("node") or not have("npm"):
        install_system_packages()
    if not have("git") or not have("node") or not have("npm"):
        print("git, node and npm are required. Install them and retry.")
        return

    if not ST_DIR.exists():
        run([
            "git", "clone",
            "https://github.com/SillyTavern/SillyTavern.git",
            str(ST_DIR)
        ])
    else:
        print("SillyTavern directory already exists; not cloning again.")

    run(["npm", "install"], cwd=str(ST_DIR))
    print(f"SillyTavern installed at {ST_DIR}")
    print(f"Local web address: http://127.0.0.1:{DEFAULT_ST_PORT}")


def update_sillytavern():
    if not ST_DIR.exists():
        print("SillyTavern is not installed.")
        return
    run(["git", "pull", "--ff-only"], cwd=str(ST_DIR))
    run(["npm", "install"], cwd=str(ST_DIR))


def read_pid(pidfile):
    try:
        pid = int(pidfile.read_text().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def start_process(name, cmd, cwd, logfile, pidfile, env=None):
    existing = read_pid(pidfile)
    if existing:
        print(f"{name} is already running (PID {existing}).")
        return
    pidfile.unlink(missing_ok=True)
    with open(logfile, "a", buffering=1) as log:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    time.sleep(1)
    if proc.poll() is not None:
        print(f"{name} failed to start. Check {logfile}")
        return
    pidfile.write_text(str(proc.pid))
    pidfile.chmod(0o600)
    print(f"{name} started (PID {proc.pid}). Log: {logfile}")


def stop_process(name, pidfile):
    pid = read_pid(pidfile)
    if not pid:
        pidfile.unlink(missing_ok=True)
        print(f"{name} is not running.")
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    pidfile.unlink(missing_ok=True)
    print(f"Stop signal sent to {name} (PID {pid}).")


def list_models():
    files = sorted(
        f for f in MODELS.glob("*.gguf")
        if f.is_file() and not f.name.endswith(".part")
    )
    if not files:
        print(f"No GGUF models found in {MODELS}")
        return []
    print("\nAvailable GGUF models:")
    for index, model in enumerate(files, 1):
        size_gb = model.stat().st_size / (1024 ** 3)
        print(f"  {index}. {model.name} ({size_gb:.2f} GB)")
    return files


def choose_model():
    """Always show the model list and ask which model to start."""
    models = list_models()
    if not models:
        print("Download a GGUF model first (menu option 4).")
        return None

    last = settings.get("last_model")
    if last:
        print(f"\nLast used model: {last}")

    while True:
        answer = input(
            "\nEnter model number to START (or Enter to cancel): "
        ).strip()
        if not answer:
            return None
        try:
            index = int(answer)
            if 1 <= index <= len(models):
                selected = models[index - 1]
                settings["last_model"] = selected.name
                save_settings()
                return selected
        except ValueError:
            pass
        print(f"Enter a number from 1 to {len(models)}.")


def download_model():
    print("\nPaste a direct Hugging Face GGUF URL.")
    print("Example: https://huggingface.co/OWNER/REPO/resolve/main/model.gguf")
    url = input("GGUF URL: ").strip()
    if not url.startswith("https://huggingface.co/") or ".gguf" not in url.lower():
        print("Invalid URL. Use a direct Hugging Face URL ending in .gguf.")
        return

    default_name = url.split("/")[-1].split("?")[0]
    filename = input(f"Save filename [{default_name}]: ").strip() or default_name
    if (
        not filename.lower().endswith(".gguf")
        or "/" in filename or "\\" in filename
        or filename in (".gguf", "")
    ):
        print("Invalid filename.")
        return

    destination = MODELS / filename
    run(["wget", "-c", "--show-progress", "-O", str(destination), url], check=False)
    if destination.exists():
        print(f"Downloaded/current file size: {destination.stat().st_size / 1024**3:.2f} GB")
        print("If wget was interrupted, run the download again to resume it.")


def launch_model():
    if not have("llama"):
        print("llama is not installed. Use menu option 2 first.")
        return

    # This selection prompt is deliberately mandatory on every launch.
    model = choose_model()
    if model is None:
        return

    try:
        ctx = int(input("Context size [4096]: ").strip() or "4096")
        threads = int(input(f"CPU threads [{os.cpu_count() or 4}]: ").strip() or str(os.cpu_count() or 4))
        port = int(input(f"Server port [{DEFAULT_MODEL_PORT}]: ").strip() or str(DEFAULT_MODEL_PORT))
        if not (256 <= ctx <= 131072 and 1 <= threads <= 512 and 1024 <= port <= 65535):
            raise ValueError
    except ValueError:
        print("Invalid settings. Context: 256-131072, threads: 1-512, port: 1024-65535.")
        return

    if read_pid(MODEL_PID):
        print("A llama server is already running. Stop it with menu option 7 first.")
        return

    env = os.environ.copy()
    env["HF_HOME"] = "/data/ai/cache"
    cmd = [
        "llama", "serve", "-m", str(model),
        "-t", str(threads), "-tb", str(threads),
        "-c", str(ctx), "-np", "1",
        "--host", "127.0.0.1", "--port", str(port),
    ]
    settings["model_port"] = port
    save_settings()
    start_process("llama.cpp", cmd, BASE, LOGS / "llama.log", MODEL_PID, env)
    print(f"Model API (if startup succeeded): http://127.0.0.1:{port}")


def delete_model():
    models = list_models()
    if not models:
        return
    answer = input("Model number to delete (Enter cancels): ").strip()
    if not answer:
        return
    try:
        model = models[int(answer) - 1]
    except (ValueError, IndexError):
        print("Invalid selection.")
        return
    if input(f"Type DELETE to remove {model.name}: ").strip() == "DELETE":
        model.unlink()
        print("Deleted.")


def install_cloudflared():
    machine = platform.machine().lower()
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(machine)
    if not arch:
        print(f"Unsupported CPU architecture: {machine}")
        return
    url = (
        "https://github.com/cloudflare/cloudflared/releases/latest/download/"
        f"cloudflared-linux-{arch}.deb"
    )
    deb = "/tmp/cloudflared.deb"
    run(["wget", "-O", deb, url])
    run(["sudo", "dpkg", "-i", deb])
    print(output(["cloudflared", "--version"]))


def configure_cloudflare():
    if not have("cloudflared"):
        print("Install cloudflared first (menu option 10).")
        return

    print("\nCloudflare Tunnel setup")
    tunnel_id = input("Tunnel ID (for your records): ").strip()
    hostname = input("Public hostname (e.g. ai.example.com): ").strip()
    token = getpass("Tunnel token (input hidden): ").strip()
    if not tunnel_id or not hostname or not token:
        print("All fields are required.")
        return
    if "://" in hostname or "/" in hostname or " " in hostname:
        print("Enter hostname only, e.g. ai.example.com.")
        return

    # Write token via sudo so it is never stored in this script/settings file.
    token_tmp = Path("/tmp/cloudflared-token")
    token_tmp.write_text(token + "\n")
    try:
        run(["sudo", "install", "-d", "-m", "700", "/etc/cloudflared"])
        run(["sudo", "install", "-o", "root", "-g", "root", "-m", "600",
             str(token_tmp), "/etc/cloudflared/token"])
    finally:
        token_tmp.unlink(missing_ok=True)

    unit = """[Unit]
Description=Cloudflare Tunnel
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=/usr/bin/cloudflared tunnel --no-autoupdate run --token-file /etc/cloudflared/token
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""
    unit_tmp = Path("/tmp/cloudflared.service")
    unit_tmp.write_text(unit)
    try:
        run(["sudo", "install", "-m", "644", str(unit_tmp),
             "/etc/systemd/system/cloudflared.service"])
    finally:
        unit_tmp.unlink(missing_ok=True)

    settings["tunnel_id"] = tunnel_id
    settings["hostname"] = hostname
    save_settings()
    run(["sudo", "systemctl", "daemon-reload"])
    run(["sudo", "systemctl", "enable", "--now", "cloudflared"])
    print("\nTunnel service enabled.")
    print("In Cloudflare Zero Trust, set the tunnel Public Hostname route.")
    print(f"Hostname: {hostname}")
    print(f"Service URL for SillyTavern: http://127.0.0.1:{DEFAULT_ST_PORT}")
    print(f"Service URL for llama.cpp instead: http://127.0.0.1:{settings.get('model_port', DEFAULT_MODEL_PORT)}")
    print("Choose the service that you actually want exposed. Do not expose an unauthenticated model API publicly.")


def cloudflare_status():
    if not have("cloudflared"):
        print("cloudflared is not installed.")
        return
    print(output(["sudo", "systemctl", "status", "cloudflared", "--no-pager"]))
    print("\nRecent logs:")
    print(output(["sudo", "journalctl", "-u", "cloudflared", "-n", "40", "--no-pager"]))


def start_sillytavern():
    if not ST_DIR.exists():
        print("Install SillyTavern first (menu option 9).")
        return
    if not have("node"):
        print("Node.js is missing. Install system dependencies first.")
        return
    start_process(
        "SillyTavern", ["node", "server.js"], ST_DIR,
        LOGS / "sillytavern.log", ST_PID
    )
    print(f"Local address: http://127.0.0.1:{DEFAULT_ST_PORT}")


def system_status():
    print("\n===== CPU =====")
    print(output(["bash", "-lc", "nproc; lscpu | grep -E 'Model name|CPU\\(s\\)' | head -4"]))
    print("\n===== MEMORY =====")
    print(output(["free", "-h"]))
    print("\n===== DISK =====")
    print(output(["df", "-h", "/", "/data"]))
    print("\n===== SERVICES =====")
    print("llama.cpp:", f"running (PID {read_pid(MODEL_PID)})" if read_pid(MODEL_PID) else "stopped")
    print("SillyTavern:", f"running (PID {read_pid(ST_PID)})" if read_pid(ST_PID) else "stopped")
    if have("cloudflared"):
        print("cloudflared:", output(["systemctl", "is-active", "cloudflared"]))


def show_logs():
    print("\n1. llama.cpp\n2. SillyTavern\n3. Cloudflared")
    choice = input("Choose log: ").strip()
    if choice in ("1", "2"):
        logfile = LOGS / ("llama.log" if choice == "1" else "sillytavern.log")
        print(logfile.read_text(errors="replace")[-16000:] if logfile.exists() else "No log yet.")
    elif choice == "3":
        print(output(["sudo", "journalctl", "-u", "cloudflared", "-n", "80", "--no-pager"]))
    else:
        print("Invalid selection.")


def quick_setup():
    """Automate the basic installation; model download and Cloudflare token stay interactive."""
    print("\nQuick setup will install/check system packages, llama.cpp and SillyTavern.")
    if input("Continue? [y/N]: ").strip().lower() != "y":
        return
    install_system_packages()
    install_llama()
    install_sillytavern()
    print("\nQuick setup finished.")
    print("Next: download a GGUF model (option 4), then start it (option 6).")
    print("Cloudflared is optional; install/configure it with options 10 and 11.")


def main():
    while True:
        print("""
=================================================
             INSTABOX AI SERVER MANAGER
=================================================
 1. Quick setup (dependencies + llama + SillyTavern)
 2. Install system dependencies
 3. Install / check llama.cpp
 4. Download GGUF model by URL
 5. List downloaded models
 6. START llama.cpp (asks which model every time)
 7. Stop llama.cpp
 8. Delete a downloaded model
 9. Install SillyTavern
10. Install Cloudflared
11. Configure Cloudflare Tunnel + domain
12. Cloudflare tunnel status and logs
13. Start SillyTavern
14. Stop SillyTavern
15. Update SillyTavern
16. CPU / RAM / disk / service status
17. View application logs
 0. Exit
=================================================
""")
        try:
            choice = input("Select option: ").strip()
            actions = {
                "1": quick_setup,
                "2": install_system_packages,
                "3": install_llama,
                "4": download_model,
                "5": list_models,
                "6": launch_model,
                "7": lambda: stop_process("llama.cpp", MODEL_PID),
                "8": delete_model,
                "9": install_sillytavern,
                "10": install_cloudflared,
                "11": configure_cloudflare,
                "12": cloudflare_status,
                "13": start_sillytavern,
                "14": lambda: stop_process("SillyTavern", ST_PID),
                "15": update_sillytavern,
                "16": system_status,
                "17": show_logs,
            }
            if choice == "0":
                print("Goodbye.")
                break
            action = actions.get(choice)
            if action:
                action()
            else:
                print("Invalid option.")
        except KeyboardInterrupt:
            print("\nCancelled.")
        except subprocess.CalledProcessError as exc:
            print(f"\nCommand failed with exit code {exc.returncode}.")
        except Exception as exc:
            print(f"\nERROR: {exc}")
        pause()


if __name__ == "__main__":
    main()
