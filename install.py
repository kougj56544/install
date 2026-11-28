
mkdir -p /data/ai/models /data/ai/logs /data/ai/config

cat > /data/ai/instabox_manager.py <<'PY'
#!/usr/bin/env python3
import os
import sys
import json
import time
import signal
import shutil
import socket
import subprocess
import platform
import urllib.request
from pathlib import Path
from getpass import getpass

BASE = Path("/data/ai")
MODELS = BASE / "models"
LOGS = BASE / "logs"
CONFIG = BASE / "config"
ST_DIR = BASE / "SillyTavern"
CF_DIR = Path("/etc/cloudflared")
SETTINGS = CONFIG / "settings.json"
MODEL_PID = LOGS / "llama.pid"
ST_PID = LOGS / "sillytavern.pid"

for p in (MODELS, LOGS, CONFIG):
    p.mkdir(parents=True, exist_ok=True)

def load_settings():
    try:
        return json.loads(SETTINGS.read_text())
    except Exception:
        return {}

def save_settings(data):
    SETTINGS.write_text(json.dumps(data, indent=2))
    SETTINGS.chmod(0o600)

settings = load_settings()

def pause():
    input("\nPress Enter to continue...")

def command(cmd, check=True, **kwargs):
    print("\n$", " ".join(map(str, cmd)))
    return subprocess.run(cmd, check=check, **kwargs)

def have(name):
    return shutil.which(name) is not None

def install_system_packages():
    command(["sudo", "apt-get", "update"])
    command(["sudo", "apt-get", "install", "-y",
             "git", "curl", "wget", "ca-certificates",
             "build-essential", "python3", "nodejs", "npm"])

def install_llama():
    if have("llama"):
        print("llama is already installed.")
        print(subprocess.getoutput("llama --version"))
    else:
        print("Installing llama.cpp using the official llama installer...")
        command(["bash", "-lc",
                 "curl -fsSL https://llama.app/install.sh | sh"])
        print("Installation finished. Open a new shell if llama is not found.")

def install_sillytavern():
    if not have("git"):
        install_system_packages()
    if not have("node") or not have("npm"):
        print("Installing Node.js and npm...")
        install_system_packages()

    if not ST_DIR.exists():
        command(["git", "clone",
                 "https://github.com/SillyTavern/SillyTavern.git",
                 str(ST_DIR)])
    else:
        print("SillyTavern directory already exists.")

    command(["npm", "install"], cwd=str(ST_DIR))
    print("\nSillyTavern installed at", ST_DIR)
    print("Default local web port: 8000")
    print("Check config.yaml and keep it bound to 127.0.0.1.")

def update_sillytavern():
    if not ST_DIR.exists():
        print("SillyTavern is not installed.")
        return
    command(["git", "pull", "--ff-only"], cwd=str(ST_DIR))
    command(["npm", "install"], cwd=str(ST_DIR))

def process_running(pidfile):
    try:
        pid = int(pidfile.read_text().strip())
        os.kill(pid, 0)
        return pid
    except Exception:
        return None

def start_process(name, cmd, cwd, logfile, pidfile):
    old = process_running(pidfile)
    if old:
        print(name, "is already running. PID:", old)
        return

    log = open(logfile, "a")
    proc = subprocess.Popen(
        cmd, cwd=str(cwd), stdin=subprocess.DEVNULL,
        stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True
    )
    pidfile.write_text(str(proc.pid))
    print(name, "started. PID:", proc.pid)
    print("Log:", logfile)

def stop_process(name, pidfile):
    pid = process_running(pidfile)
    if not pid:
        print(name, "is not running.")
        pidfile.unlink(missing_ok=True)
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    pidfile.unlink(missing_ok=True)
    print(name, "stop signal sent.")

def list_models():
    files = sorted(MODELS.glob("*.gguf"))
    if not files:
        print("No local GGUF models found in", MODELS)
        return []
    print("\nDownloaded GGUF models:")
    for i, f in enumerate(files, 1):
        print(f"{i}. {f.name}  ({f.stat().st_size / 1024**3:.2f} GB)")
    return files

def download_model():
    print("\nPaste the direct Hugging Face GGUF download URL.")
    print("Example: https://huggingface.co/OWNER/REPO/resolve/main/model.gguf")
    url = input("GGUF URL: ").strip()
    if not url.startswith("https://huggingface.co/") or ".gguf" not in url.lower():
        print("Please enter a Hugging Face URL pointing to a GGUF file.")
        return
    filename = input("Save as filename (example: model.gguf): ").strip()
    if not filename.endswith(".gguf") or "/" in filename or filename in (".gguf", ""):
        print("Invalid filename.")
        return
    destination = MODELS / filename
    command(["wget", "-c", "-O", str(destination), url], check=False)
    if destination.exists():
        print("File size:", round(destination.stat().st_size / 1024**3, 2), "GB")
        print("Check that the download completed successfully.")

def delete_model():
    files = list_models()
    if not files:
        return
    choice = input("Enter model number to delete (or Enter to cancel): ").strip()
    if not choice:
        return
    try:
        f = files[int(choice) - 1]
        confirm = input(f"Delete {f.name}? Type DELETE: ")
        if confirm == "DELETE":
            f.unlink()
            print("Deleted.")
    except (ValueError, IndexError):
        print("Invalid selection.")

def launch_model():
    if not have("llama"):
        print("Install llama.cpp first.")
        return
    files = list_models()
    if not files:
        return
    try:
        model = files[int(input("Select model number: ")) - 1]
    except (ValueError, IndexError):
        print("Invalid selection.")
        return

    try:
        ctx = int(input("Context size [8192]: ") or "8192")
        threads = int(input("CPU threads [4]: ") or "4")
        port = int(input("Port [9931]: ") or "9931")
        if not (256 <= ctx <= 131072 and 1 <= threads <= 256 and 1024 <= port <= 65535):
            raise ValueError()
    except ValueError:
        print("Invalid setting.")
        return

    if process_running(MODEL_PID):
        print("Stop the current model server first.")
        return

    env = os.environ.copy()
    env["HF_HOME"] = "/data/ai/cache"
    cmd = [
        "llama", "serve", "-m", str(model),
        "-t", str(threads), "-tb", str(threads),
        "-c", str(ctx), "-np", "1",
        "--host", "127.0.0.1", "--port", str(port)
    ]
    start_process("llama.cpp", cmd, BASE,
                  LOGS / "llama.log", MODEL_PID)

def install_cloudflared():
    machine = platform.machine().lower()
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(machine)
    if not arch:
        print("Unsupported CPU architecture:", machine)
        return
    url = (
        "https://github.com/cloudflare/cloudflared/releases/latest/download/"
        f"cloudflared-linux-{arch}.deb"
    )
    deb = "/tmp/cloudflared.deb"
    command(["wget", "-O", deb, url])
    command(["sudo", "dpkg", "-i", deb])
    print(subprocess.getoutput("cloudflared --version"))

def configure_cloudflare():
    if not have("cloudflared"):
        print("Install cloudflared first.")
        return

    print("\nCloudflare Tunnel configuration")
    tunnel_id = input("Tunnel ID: ").strip()
    hostname = input("Public hostname (example: ai.example.com): ").strip()
    token = getpass("Tunnel token (hidden input): ").strip()

    if not tunnel_id or not hostname or not token:
        print("All fields are required.")
        return

    if "/" in hostname or " " in hostname:
        print("Enter a hostname only, without https:// or a path.")
        return

    # Keep token outside the repository, readable only by root.
    command(["sudo", "mkdir", "-p", str(CF_DIR)])
    token_file = CF_DIR / "token"
    tmp = Path("/tmp/cloudflared-token")
    tmp.write_text(token + "\n")
    command(["sudo", "install", "-o", "root", "-g", "root",
             "-m", "600", str(tmp), str(token_file)])
    tmp.unlink(missing_ok=True)

    service = """[Unit]
Description=Cloudflare Tunnel
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=/usr/bin/cloudflared tunnel --no-autoupdate run --token-file /etc/cloudflared/token
Restart=on-failure
RestartSec=5
User=root

[Install]
WantedBy=multi-user.target
"""
    unit_tmp = Path("/tmp/cloudflared.service")
    unit_tmp.write_text(service)
    command(["sudo", "install", "-m", "644", str(unit_tmp),
             "/etc/systemd/system/cloudflared.service"])
    unit_tmp.unlink(missing_ok=True)

    settings["tunnel_id"] = tunnel_id
    settings["hostname"] = hostname
    save_settings(settings)

    command(["sudo", "systemctl", "daemon-reload"])
    command(["sudo", "systemctl", "enable", "--now", "cloudflared"])
    print("\nTunnel service configured.")
    print("Hostname saved:", hostname)
    print("\nIMPORTANT: In Cloudflare Zero Trust > Networks > Tunnels,")
    print("open this tunnel and add a Public Hostname:")
    print("Hostname:", hostname)
    print("Service type: HTTP")
    print("Service URL: http://localhost:8000")
    print("\nThis routes the hostname to SillyTavern.")
    print("The tunnel ID is saved as configuration; the token authenticates it.")

def cloudflare_status():
    if not have("cloudflared"):
        print("cloudflared is not installed.")
        return
    print(subprocess.getoutput("sudo systemctl status cloudflared --no-pager"))
    print("\nRecent logs:")
    print(subprocess.getoutput("sudo journalctl -u cloudflared -n 30 --no-pager"))

def system_status():
    print("\n===== CPU =====")
    print(subprocess.getoutput("nproc"))
    print(subprocess.getoutput("lscpu | grep -E 'Model name|CPU\\(s\\)'"))
    print("\n===== MEMORY =====")
    print(subprocess.getoutput("free -h"))
    print("\n===== DISK =====")
    print(subprocess.getoutput("df -h / /data"))
    print("\n===== SERVICES =====")
    print("llama PID:", process_running(MODEL_PID) or "stopped")
    print("SillyTavern PID:", process_running(ST_PID) or "stopped")
    if have("cloudflared"):
        print("Cloudflared:", subprocess.getoutput(
            "systemctl is-active cloudflared 2>/dev/null"))

def show_logs():
    print("\n1. llama.cpp\n2. SillyTavern\n3. Cloudflared")
    c = input("Choose log: ").strip()
    if c == "1":
        path = LOGS / "llama.log"
        print(path.read_text(errors="replace")[-12000:] if path.exists() else "No log.")
    elif c == "2":
        path = LOGS / "sillytavern.log"
        print(path.read_text(errors="replace")[-12000:] if path.exists() else "No log.")
    elif c == "3":
        print(subprocess.getoutput(
            "sudo journalctl -u cloudflared -n 60 --no-pager"))

def main():
    while True:
        print("""
========================================
       INSTABOX AI SERVER MANAGER
========================================
 1. Install system dependencies
 2. Install / check llama.cpp
 3. Download GGUF model by URL
 4. List downloaded models
 5. Launch a local GGUF model
 6. Stop llama.cpp server
 7. Delete a downloaded model
 8. Install SillyTavern
 9. Update SillyTavern
10. Start SillyTavern
11. Stop SillyTavern
12. Install Cloudflared
13. Configure Cloudflare Tunnel + domain
14. Cloudflare tunnel status and logs
15. CPU / RAM / disk / service status
16. View application logs
 0. Exit
========================================
""")
        choice = input("Select: ").strip()
        try:
            if choice == "1":
                install_system_packages()
            elif choice == "2":
                install_llama()
            elif choice == "3":
                download_model()
            elif choice == "4":
                list_models()
            elif choice == "5":
                launch_model()
            elif choice == "6":
                stop_process("llama.cpp", MODEL_PID)
            elif choice == "7":
                delete_model()
            elif choice == "8":
                install_sillytavern()
            elif choice == "9":
                update_sillytavern()
            elif choice == "10":
                if ST_DIR.exists():
                    start_process("SillyTavern", ["node", "server.js"],
                                  ST_DIR, LOGS / "sillytavern.log", ST_PID)
                else:
                    print("Install SillyTavern first.")
            elif choice == "11":
                stop_process("SillyTavern", ST_PID)
            elif choice == "12":
                install_cloudflared()
            elif choice == "13":
                configure_cloudflare()
            elif choice == "14":
                cloudflare_status()
            elif choice == "15":
                system_status()
            elif choice == "16":
                show_logs()
            elif choice == "0":
                break
            else:
                print("Invalid choice.")
        except KeyboardInterrupt:
            print("\nCancelled.")
        except Exception as e:
            print("\nERROR:", e)
        pause()

if __name__ == "__main__":
    main()
PY

chmod +x /data/ai/instabox_manager.py
python3 /data/ai/instabox_manager.py
