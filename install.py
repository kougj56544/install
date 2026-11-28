#!/usr/bin/env python3
"""
Instabox AI Server Manager (automated)

One command sets up everything and keeps it running via systemd:
  llama.cpp (built from source) + GGUF model + SillyTavern + optional Cloudflare Tunnel

Usage:
  python3 instabox_ai.py                 # first run: asks everything ONCE, then installs it all
  python3 instabox_ai.py --auto          # unattended run using saved settings (idempotent)
  python3 instabox_ai.py --reconfigure   # re-ask the questions, then apply
  python3 instabox_ai.py --switch-model  # pick/download another model and restart llama
  python3 instabox_ai.py --update        # update llama.cpp + SillyTavern and restart
  python3 instabox_ai.py --status        # show service status, URLs, resources
"""

import argparse
import getpass
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = Path("/data/ai")
MODELS = BASE / "models"
LOGS = BASE / "logs"
CONFIG = BASE / "config"
ST_DIR = BASE / "SillyTavern"
LLAMA_SRC = BASE / "llama.cpp"
SETTINGS_FILE = CONFIG / "settings.json"
CREDS_FILE = CONFIG / "sillytavern_login.txt"
LLAMA_BIN = "/usr/local/bin/llama-server"
TOKEN_FILE = "/etc/cloudflared/token"

# Used only if you press Enter at the model prompt. Change it to any direct HF .gguf URL.
DEFAULT_MODEL_URL = (
    "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/"
    "Llama-3.2-3B-Instruct-Q4_K_M.gguf"
)

IS_ROOT = os.geteuid() == 0
SUDO = [] if IS_ROOT else ["sudo"]
USER = os.environ.get("SUDO_USER") or getpass.getuser()

settings = {}


# --------------------------------------------------------------------------- helpers
def run(cmd, check=True, **kwargs):
    print("\n$", " ".join(map(str, cmd)))
    return subprocess.run(cmd, check=check, text=True, **kwargs)


def output(cmd, **kwargs):
    r = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, **kwargs)
    return r.stdout.strip()


def have(name):
    return shutil.which(name) is not None


def sudo_write(path, content, private=False):
    """Write a root-owned file without ever exposing content in a world-readable temp file."""
    umask = "077" if private else "022"
    subprocess.run(SUDO + ["sh", "-c", f'umask {umask}; cat > "$1"', "sh", str(path)],
                   input=content, text=True, check=True)


def ensure_dirs():
    try:
        for d in (MODELS, LOGS, CONFIG):
            d.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        run(SUDO + ["mkdir", "-p", str(MODELS), str(LOGS), str(CONFIG)])
        run(SUDO + ["chown", "-R", f"{USER}:{USER}", str(BASE)])


def load_settings():
    global settings
    try:
        data = json.loads(SETTINGS_FILE.read_text())
        settings = data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        settings = {}


def save_settings():
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2))
    SETTINGS_FILE.chmod(0o600)


def ask(prompt, default=""):
    ans = input(f"{prompt} [{default}]: " if default != "" else f"{prompt}: ").strip()
    return ans or str(default)


def ask_int(prompt, default, lo, hi):
    while True:
        try:
            v = int(ask(prompt, default))
            if lo <= v <= hi:
                return v
        except ValueError:
            pass
        print(f"  Enter a number from {lo} to {hi}.")


def mem_gb():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return 0


# --------------------------------------------------------------------------- installers
def install_packages():
    if not have("apt-get"):
        sys.exit("This installer supports Debian/Ubuntu (apt) only.")
    run(SUDO + ["apt-get", "update"])
    run(SUDO + ["env", "DEBIAN_FRONTEND=noninteractive", "apt-get", "install", "-y",
                "git", "curl", "wget", "ca-certificates", "build-essential", "cmake"])


def node_major():
    if not have("node"):
        return 0
    m = re.match(r"v(\d+)", output(["node", "--version"]))
    return int(m.group(1)) if m else 0


def install_node():
    # Ubuntu's apt nodejs is often too old for SillyTavern; use NodeSource 20.x.
    if node_major() >= 20:
        return
    pipe = "bash -" if IS_ROOT else "sudo -E bash -"
    run(["bash", "-c", f"curl -fsSL https://deb.nodesource.com/setup_20.x | {pipe}"])
    run(SUDO + ["apt-get", "install", "-y", "nodejs"])


def install_llama(update=False):
    """llama.cpp has no official install script; build llama-server from source."""
    if not LLAMA_SRC.exists():
        run(["git", "clone", "--depth", "1",
             "https://github.com/ggml-org/llama.cpp.git", str(LLAMA_SRC)])
    elif update:
        run(["git", "pull", "--ff-only"], cwd=str(LLAMA_SRC))

    head = output(["git", "rev-parse", "HEAD"], cwd=str(LLAMA_SRC))
    if Path(LLAMA_BIN).exists() and settings.get("llama_commit") == head:
        print("llama-server already built and up to date.")
        return

    build = LLAMA_SRC / "build"
    run(["cmake", "-S", str(LLAMA_SRC), "-B", str(build),
         "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_CURL=OFF"])
    run(["cmake", "--build", str(build), "--config", "Release",
         "-j", str(os.cpu_count() or 2), "--target", "llama-server"])
    run(SUDO + ["install", "-m", "755", str(build / "bin" / "llama-server"), LLAMA_BIN])
    settings["llama_commit"] = head
    save_settings()


def install_sillytavern(update=False):
    if not ST_DIR.exists():
        run(["git", "clone", "--depth", "1", "--branch", "release",
             "https://github.com/SillyTavern/SillyTavern.git", str(ST_DIR)])
    elif update:
        run(["git", "pull", "--ff-only"], cwd=str(ST_DIR))
    else:
        print("SillyTavern already installed.")
        if (ST_DIR / "node_modules").exists():
            return
    run(["npm", "install", "--no-audit", "--no-fund", "--omit=dev"], cwd=str(ST_DIR))


def configure_st(port, protect):
    """Set the port and, when exposed publicly, enable basic auth with generated credentials."""
    cfg = ST_DIR / "config.yaml"
    if not cfg.exists():
        default = ST_DIR / "default" / "config.yaml"
        if default.exists():
            shutil.copy(default, cfg)
        else:
            print("SillyTavern config.yaml not found; skipping port/auth configuration.")
            return
    text = cfg.read_text()
    text = re.sub(r"^port:.*$", f"port: {port}", text, flags=re.M)
    if protect and not CREDS_FILE.exists():
        user, pw = "instabox", secrets.token_urlsafe(14)
        text = re.sub(r"^basicAuthMode:.*$", "basicAuthMode: true", text, flags=re.M)
        text = re.sub(
            r"(basicAuthUser:\s*\n\s*username:).*(\n\s*password:).*",
            lambda m: f'{m.group(1)} "{user}"{m.group(2)} "{pw}"', text)
        CREDS_FILE.write_text(f"username: {user}\npassword: {pw}\n")
        CREDS_FILE.chmod(0o600)
        print(f"\nSillyTavern login (saved in {CREDS_FILE}):\n  user: {user}\n  pass: {pw}")
    cfg.write_text(text)


# --------------------------------------------------------------------------- models
def list_models():
    files = sorted(f for f in MODELS.glob("*.gguf") if f.is_file())
    if not files:
        print(f"No GGUF models in {MODELS}")
        return []
    print("\nDownloaded models:")
    for i, m in enumerate(files, 1):
        print(f"  {i}. {m.name} ({m.stat().st_size / 1024 ** 3:.2f} GB)")
    return files


def download_model(url):
    url = url.strip().replace("/blob/", "/resolve/")
    if not re.match(r"^https://(huggingface\.co|hf\.co)/", url) or ".gguf" not in url.lower():
        raise ValueError("Use a direct Hugging Face URL that points to a .gguf file.")
    name = url.split("?")[0].split("/")[-1]
    if not name.lower().endswith(".gguf") or name in (".gguf", ""):
        raise ValueError("Could not determine a valid .gguf filename from the URL.")
    dest = MODELS / name
    if dest.exists():
        print(f"Model already downloaded: {dest.name}")
        return dest
    part = dest.with_name(name + ".part")  # never shows up as a usable model until complete
    cmd = ["wget", "-c", "--show-progress", "-O", str(part)]
    token = os.environ.get("HF_TOKEN")
    if token:
        cmd += ["--header", f"Authorization: Bearer {token}"]
    run(cmd + [url])
    part.rename(dest)
    size = dest.stat().st_size / 1024 ** 3
    print(f"Downloaded {dest.name} ({size:.2f} GB)")
    if mem_gb() and size > mem_gb() * 0.9:
        print(f"WARNING: model is {size:.1f} GB but this machine has {mem_gb():.1f} GB RAM.")
    return dest


def resolve_model():
    """Use the saved model if present, else download the configured URL."""
    saved = settings.get("model_file")
    if saved and (MODELS / saved).exists():
        return MODELS / saved
    existing = sorted(MODELS.glob("*.gguf"))
    if existing and not settings.get("model_url"):
        return existing[0]
    model = download_model(settings.get("model_url") or DEFAULT_MODEL_URL)
    settings["model_file"] = model.name
    save_settings()
    return model


# --------------------------------------------------------------------------- services
def systemctl(*args, check=True):
    return run(SUDO + ["systemctl", *args], check=check)


def write_llama_unit(model):
    threads = settings["threads"]
    unit = f"""[Unit]
Description=llama.cpp server
After=network.target

[Service]
User={USER}
WorkingDirectory={BASE}
ExecStart={LLAMA_BIN} -m {model} -t {threads} -tb {threads} -c {settings['ctx']} -np 1 --host 127.0.0.1 --port {settings['model_port']}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""
    sudo_write("/etc/systemd/system/instabox-llama.service", unit)


def write_st_unit():
    unit = f"""[Unit]
Description=SillyTavern
After=network.target

[Service]
User={USER}
WorkingDirectory={ST_DIR}
Environment=NODE_ENV=production
ExecStart={shutil.which('node')} server.js
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""
    sudo_write("/etc/systemd/system/instabox-sillytavern.service", unit)


def install_cloudflared():
    if have("cloudflared"):
        return
    arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(platform.machine().lower())
    if not arch:
        raise RuntimeError(f"Unsupported CPU architecture: {platform.machine()}")
    url = ("https://github.com/cloudflare/cloudflared/releases/latest/download/"
           f"cloudflared-linux-{arch}.deb")
    with tempfile.TemporaryDirectory() as tmp:
        deb = os.path.join(tmp, "cloudflared.deb")
        run(["wget", "-O", deb, url])
        run(SUDO + ["dpkg", "-i", deb])


def setup_tunnel(token):
    install_cloudflared()
    run(SUDO + ["mkdir", "-p", "-m", "700", "/etc/cloudflared"])
    if token:
        sudo_write(TOKEN_FILE, token + "\n", private=True)
    elif not Path(TOKEN_FILE).exists() and subprocess.run(
            SUDO + ["test", "-f", TOKEN_FILE]).returncode != 0:
        print("No tunnel token available; skipping Cloudflare Tunnel.")
        return
    unit = f"""[Unit]
Description=Cloudflare Tunnel
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart={shutil.which('cloudflared')} tunnel --no-autoupdate run --token-file {TOKEN_FILE}
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
"""
    sudo_write("/etc/systemd/system/instabox-cloudflared.service", unit)
    systemctl("daemon-reload")
    systemctl("enable", "--now", "instabox-cloudflared")
    systemctl("restart", "instabox-cloudflared")


def wait_http(url, service, timeout=240):
    """Wait until the service answers HTTP (any status below 500) or the unit fails."""
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=3)
            return True
        except urllib.error.HTTPError as e:
            if e.code < 500:  # e.g. 401 from basic auth = up
                return True
        except (urllib.error.URLError, OSError):
            pass
        if output(["systemctl", "is-active", service]) == "failed":
            return False
        time.sleep(3)
    return False


# --------------------------------------------------------------------------- workflows
def wizard():
    print("\nAnswer once; everything after this runs unattended.\n")
    settings["model_url"] = ask("Hugging Face .gguf URL (Enter = default 3B model)",
                                settings.get("model_url", DEFAULT_MODEL_URL))
    settings["ctx"] = ask_int("Context size", settings.get("ctx", 4096), 256, 131072)
    settings["threads"] = ask_int("CPU threads", settings.get("threads", os.cpu_count() or 4), 1, 512)
    settings["model_port"] = ask_int("llama.cpp port", settings.get("model_port", 9931), 1024, 65535)
    settings["st_port"] = ask_int("SillyTavern port", settings.get("st_port", 8000), 1024, 65535)
    token = None
    expose = input("Expose SillyTavern via Cloudflare Tunnel? [y/N]: ").strip().lower() == "y"
    settings["tunnel"] = expose
    if expose:
        settings["hostname"] = ask("Public hostname (e.g. ai.example.com)", settings.get("hostname", ""))
        token = getpass.getpass("Tunnel token (hidden, Enter to keep existing): ").strip() or None
    settings.pop("model_file", None) if settings.get("_last_url") != settings["model_url"] else None
    settings["_last_url"] = settings["model_url"]
    save_settings()
    return token


def setup_all(token=None):
    print("\n[1/7] System packages");   install_packages(); install_node()
    print("\n[2/7] llama.cpp");         install_llama()
    print("\n[3/7] SillyTavern");       install_sillytavern()
    print("\n[4/7] Model");             model = resolve_model()
    print("\n[5/7] Configuration");     configure_st(settings["st_port"], settings.get("tunnel", False))
    print("\n[6/7] Services")
    write_llama_unit(model)
    write_st_unit()
    run(SUDO + ["chown", "-R", f"{USER}:{USER}", str(BASE)], check=False)
    systemctl("daemon-reload")
    systemctl("enable", "--now", "instabox-llama", "instabox-sillytavern")
    systemctl("restart", "instabox-llama", "instabox-sillytavern")
    if settings.get("tunnel"):
        setup_tunnel(token)

    print("\n[7/7] Health checks (large models can take a minute to load)...")
    llama_ok = wait_http(f"http://127.0.0.1:{settings['model_port']}/health", "instabox-llama")
    st_ok = wait_http(f"http://127.0.0.1:{settings['st_port']}/", "instabox-sillytavern", 90)
    print(f"  llama.cpp   : {'OK' if llama_ok else 'FAILED  (journalctl -u instabox-llama -n 50)'}")
    print(f"  SillyTavern : {'OK' if st_ok else 'FAILED  (journalctl -u instabox-sillytavern -n 50)'}")

    print(f"""
Done. Services start automatically on boot.
  Model API   : http://127.0.0.1:{settings['model_port']}
  SillyTavern : http://127.0.0.1:{settings['st_port']}
In SillyTavern: API -> Text Completion -> llama.cpp -> URL http://127.0.0.1:{settings['model_port']}""")
    if settings.get("tunnel"):
        print(f"In Cloudflare Zero Trust, point Public Hostname {settings.get('hostname')} to "
              f"http://127.0.0.1:{settings['st_port']}\n(do NOT expose the llama.cpp port: it has no authentication).")


def switch_model():
    models = list_models()
    ans = input("\nModel number to use, or paste a Hugging Face .gguf URL (Enter cancels): ").strip()
    if not ans:
        return
    try:
        if ans.startswith("http"):
            model = download_model(ans)
            settings["model_url"] = ans
        else:
            model = models[int(ans) - 1]
    except (ValueError, IndexError) as exc:
        print(f"Invalid selection: {exc}")
        return
    settings["model_file"] = model.name
    save_settings()
    write_llama_unit(model)
    systemctl("daemon-reload")
    systemctl("restart", "instabox-llama")
    print(f"Switched to {model.name}")


def update_all():
    install_llama(update=True)
    install_sillytavern(update=True)
    systemctl("restart", "instabox-llama", "instabox-sillytavern")


def status():
    print("\n== Services ==")
    for svc in ("instabox-llama", "instabox-sillytavern", "instabox-cloudflared"):
        print(f"  {svc:24s}", output(["systemctl", "is-active", svc]))
    print(f"\nModel      : {settings.get('model_file', '-')}")
    print(f"Model API  : http://127.0.0.1:{settings.get('model_port', 9931)}")
    print(f"SillyTavern: http://127.0.0.1:{settings.get('st_port', 8000)}")
    if settings.get("hostname"):
        print(f"Public     : https://{settings['hostname']}")
    print("\n== Memory ==\n" + output(["free", "-h"]))
    print("\n== Disk ==\n" + output(["df", "-h", str(BASE)]))


def logs():
    print("\n1. llama.cpp  2. SillyTavern  3. Cloudflared")
    svc = {"1": "instabox-llama", "2": "instabox-sillytavern", "3": "instabox-cloudflared"}.get(
        input("Choose: ").strip())
    if svc:
        print(output(SUDO + ["journalctl", "-u", svc, "-n", "80", "--no-pager"]))


def menu():
    actions = {
        "1": ("Run full automatic setup / repair (saved settings)", lambda: setup_all()),
        "2": ("Reconfigure, then run setup", lambda: setup_all(wizard())),
        "3": ("Switch / download model", switch_model),
        "4": ("Status", status),
        "5": ("Restart services", lambda: systemctl("restart", "instabox-llama", "instabox-sillytavern")),
        "6": ("View logs", logs),
        "7": ("Update llama.cpp + SillyTavern", update_all),
    }
    while True:
        print("\n=== INSTABOX AI SERVER MANAGER ===")
        for k, (label, _) in actions.items():
            print(f" {k}. {label}")
        print(" 0. Exit")
        choice = input("Select: ").strip()
        if choice == "0":
            return
        if choice in actions:
            try:
                actions[choice][1]()
            except KeyboardInterrupt:
                print("\nCancelled.")
            except subprocess.CalledProcessError as exc:
                print(f"\nCommand failed (exit {exc.returncode}).")
            except Exception as exc:  # noqa: BLE001
                print(f"\nERROR: {exc}")
        else:
            print("Invalid option.")


def main():
    p = argparse.ArgumentParser(description="Instabox AI Server Manager")
    p.add_argument("--auto", action="store_true", help="unattended setup using saved settings")
    p.add_argument("--reconfigure", action="store_true")
    p.add_argument("--switch-model", action="store_true")
    p.add_argument("--update", action="store_true")
    p.add_argument("--status", action="store_true")
    args = p.parse_args()

    ensure_dirs()
    load_settings()
    configured = "model_port" in settings

    try:
        if args.status:
            status()
        elif args.switch_model:
            switch_model()
        elif args.update:
            update_all()
        elif args.reconfigure or (not configured and not args.auto):
            setup_all(wizard())
        elif args.auto:
            if not configured:
                sys.exit("No saved settings. Run without --auto first.")
            setup_all()
        else:
            menu()
    except KeyboardInterrupt:
        print("\nCancelled.")
    except subprocess.CalledProcessError as exc:
        sys.exit(f"\nCommand failed (exit {exc.returncode}): {exc.cmd}")


if __name__ == "__main__":
    main()
