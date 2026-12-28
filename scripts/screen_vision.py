#!/usr/bin/env python3
# scripts/screen_vision.py
"""Screen capture -> vision LLM analysis tool for the local llama-server.

Captures the X11 screen (full desktop, a region, or a single window) with
ImageMagick's `import` (gnome-screenshot / ffmpeg fallbacks), sends the image
to the OpenAI-compatible /v1/chat/completions endpoint as a base64 data URI,
and prints the model's answer (streamed by default).

Requires a vision-enabled server: restart with
    LLM_VISION=1 LLM_MODEL=qwen4 ./scripts/start_server.sh
which attaches --mmproj to llama-server. A server started without mmproj
will reject image requests; this script detects that and prints the hint.

Python 3.8+, stdlib only.

Usage:
  python3 scripts/screen_vision.py                      # describe the screen
  python3 scripts/screen_vision.py -q "What error is shown?"
  python3 scripts/screen_vision.py --region 800x600+100+50
  python3 scripts/screen_vision.py --window 0x1234567   # xdotool/xwininfo id
  python3 scripts/screen_vision.py --image shot.png -q "summarize this"
  python3 scripts/screen_vision.py --dry-run           # capture only, no request
  python3 scripts/screen_vision.py --format jpeg --max-width 1024
"""
import argparse
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime

DEFAULT_ENDPOINT = os.environ.get("LOCAL_LLM_API_BASE", "http://127.0.0.1:8080/v1")
DEFAULT_MODEL = os.environ.get("LOCAL_LLM_VISION_MODEL", "qwen4")
DEFAULT_QUERY = "Describe what is on the screen in detail."
DEFAULT_SYSTEM = ("You are a precise vision assistant. Answer strictly based on "
                  "the provided screenshot; if something is unreadable, say so.")
DEFAULT_SAVE_DIR = os.path.expanduser("~/hdd/local-llm/screenshots")


# --------------------------------------------------------------------------
# Screen capture (X11)
# --------------------------------------------------------------------------

def _screen_size():
    """Best-effort screen resolution via xrandr (for the ffmpeg fallback)."""
    try:
        out = subprocess.run(["xrandr", "--current"], capture_output=True,
                             text=True, timeout=5).stdout
        for line in out.splitlines():
            if "*" in line:  # e.g. "1920x1080*+0+0 ..."
                return line.split()[0].rstrip("*+0123456789")
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def capture_screen(out_png, region=None, window=None):
    """Capture the X11 screen into out_png. Returns the capture tool name."""
    if shutil.which("import"):  # ImageMagick — primary path
        cmd = ["import", "-window", window or "root"]
        if region and not window:
            cmd += ["-crop", region]
        cmd.append(out_png)
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
        return "import"
    if not window and shutil.which("gnome-screenshot"):
        if region:
            sys.exit("gnome-screenshot cannot crop; install ImageMagick "
                     "(sudo apt install imagemagick) for --region support.")
        subprocess.run(["gnome-screenshot", "-f", out_png], check=True,
                       capture_output=True, timeout=30)
        return "gnome-screenshot"
    if shutil.which("ffmpeg"):
        size = _screen_size()
        if not size:
            sys.exit("ffmpeg fallback needs a resolution; install ImageMagick "
                     "or xrandr.")
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "x11grab",
               "-video_size", size, "-i", os.environ.get("DISPLAY", ":0")]
        if region:  # WxH+X+Y -> crop=W:H:X:Y
            cmd += ["-vf", "crop=" + region.replace("+", ":")]
        cmd += ["-frames:v", "1", out_png]
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)
        return "ffmpeg"
    sys.exit("No screen capture tool found. Install one of: imagemagick "
             "(import), gnome-screenshot, ffmpeg.")


def prepare_image(src, dst, max_width, fmt):
    """Resize (only shrink) and/or convert format via ImageMagick `convert`.

    Returns (dst, width, height). Without `convert`, returns src unchanged.
    """
    if not shutil.which("convert"):
        return src, None, None
    # +repage strips the virtual-canvas page geometry that `import -crop`
    # leaves behind (full-screen canvas + offset); without it, -flatten
    # would materialize the whole screen size instead of the crop.
    cmd = ["convert", src, "+repage"]
    if max_width:
        cmd += ["-resize", "%dx>" % max_width]  # '>' = never enlarge
    if fmt == "jpeg":
        cmd += ["-quality", "90", "-background", "white", "-flatten"]
    cmd.append(dst)
    subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    return dst, *_identify(dst)


def _identify(path):
    if not shutil.which("identify"):
        return None, None
    try:
        out = subprocess.run(["identify", "-format", "%w %h", path],
                             capture_output=True, text=True, timeout=10).stdout
        w, h = out.split()
        return int(w), int(h)
    except (ValueError, subprocess.SubprocessError):
        return None, None


# --------------------------------------------------------------------------
# llama-server request
# --------------------------------------------------------------------------

def build_payload(model, query, image_bytes, mime, system,
                  max_tokens, temperature, stream):
    data_uri = "data:%s;base64,%s" % (
        mime, base64.b64encode(image_bytes).decode("ascii"))
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": data_uri}},
        {"type": "text", "text": query},
    ]})
    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }


_VISION_HINT = (
    "\nHint: the running llama-server was started WITHOUT --mmproj, so it "
    "cannot accept images.\nRestart it with vision enabled:\n"
    "    LLM_VISION=1 LLM_MODEL=qwen4 ./scripts/start_server.sh\n"
)


def _handle_http_error(exc):
    body = ""
    try:
        body = exc.read().decode("utf-8", "replace")
    except Exception:
        pass
    sys.stderr.write("HTTP %s error from server:\n%s\n" % (exc.code, body[:2000]))
    lowered = body.lower()
    if exc.code in (400, 415, 501) or any(
            k in lowered for k in ("mmproj", "multimodal", "image", "vision")):
        sys.stderr.write(_VISION_HINT)
    sys.exit(1)


def send_request(url, payload, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        _handle_http_error(exc)
    except urllib.error.URLError as exc:
        sys.stderr.write("Cannot reach server at %s (%s).\n"
                         "Start it with ./scripts/start_server.sh first.\n"
                         % (url, exc.reason))
        sys.exit(1)


def stream_answer(resp):
    """Read SSE chunks, print deltas as they arrive. Returns (text, usage)."""
    chunks_text, usage = [], None
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if chunk.get("usage"):
            usage = chunk["usage"]
        for choice in chunk.get("choices", []):
            delta = (choice.get("delta") or {}).get("content")
            if delta:
                chunks_text.append(delta)
                sys.stdout.write(delta)
                sys.stdout.flush()
    sys.stdout.write("\n")
    return "".join(chunks_text), usage


def read_answer(resp):
    """Read a non-streaming JSON response. Returns (text, usage)."""
    out = json.loads(resp.read().decode("utf-8"))
    text = out["choices"][0]["message"].get("content", "")
    return text, out.get("usage")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Capture the screen and have the local vision LLM "
                    "analyze it.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("-q", "--query", default=DEFAULT_QUERY,
                    help="question/instruction for the model")
    ap.add_argument("--system", default=DEFAULT_SYSTEM,
                    help="system prompt (empty string to disable)")
    ap.add_argument("--image", metavar="FILE",
                    help="analyze an existing image instead of capturing")
    ap.add_argument("--region", metavar="WxH+X+Y",
                    help="capture only this region of the root window")
    ap.add_argument("--window", metavar="SPEC",
                    help="capture one window (ImageMagick window spec, e.g. "
                         "'0x1234567' from xdotool search --name TERM)")
    ap.add_argument("--max-width", type=int, default=1280,
                    help="downscale images wider than this (0 = keep native)")
    ap.add_argument("--format", choices=["png", "jpeg"], default="png",
                    help="image format sent to the model")
    ap.add_argument("--save-dir", default=DEFAULT_SAVE_DIR,
                    help="where to save a copy of the analyzed image")
    ap.add_argument("--no-save", action="store_true",
                    help="do not save a copy of the image")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="model alias")
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT,
                    help="OpenAI-compatible base URL")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--timeout", type=int, default=600,
                    help="request timeout in seconds (vision prefill is slow)")
    ap.add_argument("--no-stream", action="store_true",
                    help="wait for the full answer instead of streaming")
    ap.add_argument("--dry-run", action="store_true",
                    help="capture and prepare the image, but do not query")
    args = ap.parse_args()

    # 1) Obtain the image ---------------------------------------------------
    tmpdir = tempfile.mkdtemp(prefix="screen_vision_")
    if args.image:
        src = args.image
        if not os.path.isfile(src):
            sys.exit("No such file: %s" % src)
        mime = "image/jpeg" if src.lower().endswith((".jpg", ".jpeg")) \
            else "image/png"
        tool = "file"
    else:
        src = os.path.join(tmpdir, "capture.png")
        tool = capture_screen(src, region=args.region, window=args.window)

    ext = ".jpg" if args.format == "jpeg" else ".png"
    prepared = os.path.join(tmpdir, "prepared" + ext)
    prepared, width, height = prepare_image(
        src, prepared, args.max_width or None, args.format)
    mime = "image/jpeg" if args.format == "jpeg" else "image/png"
    with open(prepared, "rb") as fh:
        image_bytes = fh.read()

    if not args.no_save and not args.image:
        os.makedirs(args.save_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        saved = os.path.join(args.save_dir, "screen-%s%s" % (stamp, ext))
        shutil.copyfile(prepared, saved)
    else:
        saved = None

    size_mib = len(image_bytes) / 1048576.0
    dims = "%dx%d" % (width, height) if width else "unknown"
    print("[capture] tool=%s dims=%s size=%.2f MiB (%s)%s"
          % (tool, dims, size_mib, args.format,
             (" saved=%s" % saved) if saved else ""), file=sys.stderr)

    payload = build_payload(args.model, args.query, image_bytes, mime,
                            args.system, args.max_tokens, args.temperature,
                            not args.no_stream)
    if args.dry_run:
        print("[dry-run] payload would be %.2f MiB (image %.2f MiB); "
              "query=%r" % ((len(json.dumps(payload)) / 1048576.0),
                            size_mib, args.query), file=sys.stderr)
        return

    # 2) Query the server ---------------------------------------------------
    url = args.endpoint.rstrip("/") + "/chat/completions"
    t0 = time.time()
    resp = send_request(url, payload, args.timeout)
    if args.no_stream:
        text, usage = read_answer(resp)
        sys.stdout.write(text + "\n")
    else:
        text, usage = stream_answer(resp)
    elapsed = time.time() - t0

    if usage:
        print("\n[stats] %.1fs  prompt_tokens=%s completion_tokens=%s"
              % (elapsed, usage.get("prompt_tokens"),
                 usage.get("completion_tokens")), file=sys.stderr)
    else:
        print("\n[stats] %.1fs" % elapsed, file=sys.stderr)


if __name__ == "__main__":
    main()