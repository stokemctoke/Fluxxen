"""Start Fluxxen on your own or a rented GPU."""

import argparse
import ctypes
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # the repo; this file lives in scripts/
sys.path.insert(0, str(ROOT))
TOKEN_FILE = ROOT / "hf_token.txt"


def save_memory():
    """Keep normal memory (RAM) for the models. Without this, a 64 GB machine ran out after a few model switches.

    Low-memory mode copies the models back from the GPU after every image. Linux would keep much of the memory of
    the old copies, so large blocks are set to go straight back to the system. Downloads also wait in memory to be
    written, by default up to several GB.
    """
    if sys.platform == "linux":
        large_block, size = -3, 1024 * 1024  # M_MMAP_THRESHOLD in malloc.h
        try:
            ctypes.CDLL(None).mallopt(large_block, size)
        except (OSError, AttributeError):
            pass  # not the usual C library
    os.environ.setdefault("HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_SIZE", "512mb")
    os.environ.setdefault("HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_PERFILE_SIZE", "128mb")
    os.environ.setdefault("HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT", "1gb")


def check_port(host, port):
    """Stop before the slow model loading if the page couldn't open anyway."""
    with socket.socket() as sock:
        if os.name != "nt":  # on Windows this would allow a port that is in use
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            raise SystemExit(
                f"Can't use port {port}. Fluxxen may already be running: stop that copy first, "
                "as it is also using GPU memory.\n"
                f"If it's another program, choose a different port: --port {port + 1}"
            ) from None


def vast_address(port):
    """The page's address on a Vast.ai machine, which gives each port a different number on the internet."""
    ip, outside_port = os.getenv("PUBLIC_IPADDR"), os.getenv(f"VAST_TCP_PORT_{port}")
    return f"http://{ip}:{outside_port}" if ip and outside_port else None


def read_token():
    """Use the Hugging Face token in hf_token.txt, unless HF_TOKEN is already set."""
    if not os.getenv("HF_TOKEN") and TOKEN_FILE.exists():
        if token := TOKEN_FILE.read_text(encoding="utf-8-sig").strip():
            os.environ["HF_TOKEN"] = token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--listen", action="store_true", help="let other devices on your network connect")
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    parser.add_argument(
        "--lowvram", action=argparse.BooleanOptionalAction, help="use less GPU memory, more slowly (default: automatic)"
    )
    parser.add_argument("--copy", choices=["Q8", "Q6", "Q5"], help="model copy, largest to smallest (default: automatic)")
    parser.add_argument("--open", action="store_true", help="open the page in your browser")
    parser.add_argument(
        "--password", default=os.getenv("FLUXXEN_PASSWORD"),
        help="ask for this password, with the user name fluxxen (or set FLUXXEN_PASSWORD, which keeps it out of sight)",
    )
    parser.add_argument("--models-dir", type=Path, help="folder for models and LoRAs, such as the one Forge uses (default: models)")
    parser.add_argument("--dry-run", action="store_true", help="placeholder images, no GPU or downloads")
    args = parser.parse_args()

    if args.lowvram is not None:
        os.environ["FLUXXEN_LOWVRAM"] = "1" if args.lowvram else "0"
    if args.copy:
        os.environ["FLUXXEN_COPY"] = args.copy
    if args.dry_run:
        os.environ["FLUXXEN_DRY_RUN"] = "1"

    if args.share or (args.listen and not args.password):
        os.environ["FLUXXEN_MANAGE_MODELS"] = "0"  # others could fill the disk, or delete your models
    if args.models_dir:
        os.environ["FLUXXEN_MODELS_DIR"] = str(args.models_dir.expanduser().resolve())
    read_token()
    save_memory()

    host = "0.0.0.0" if args.listen else "127.0.0.1"
    check_port(host, args.port)

    from app import LAUNCH, demo  # starts loading the models, so the settings above must come first

    demo.launch(
        server_name=host,
        server_port=args.port,
        share=args.share,
        inbrowser=args.open,
        auth=("fluxxen", args.password) if args.password else None,
        prevent_thread_lock=True,
        **LAUNCH,
    )
    if args.listen and (address := vast_address(args.port)):
        print(f"\n* Open Fluxxen in your browser: {address}\n  Use http, not https.", flush=True)
        if args.password:
            print(f"  User name: fluxxen   Password: {args.password}", flush=True)
        print(flush=True)
    demo.block_thread()


if __name__ == "__main__":
    main()
