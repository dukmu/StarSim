#!/usr/bin/env python
"""Local browser viewer for StarSim video frame directories."""

import argparse
import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse


HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>StarSim Video Viewer</title>
  <style>
    :root {
      color-scheme: dark;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #101113;
      color: #f4f4f5;
    }
    body {
      margin: 0;
      min-height: 100vh;
      display: grid;
      grid-template-rows: auto 1fr;
      background: #101113;
    }
    .toolbar {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 10px 12px;
      background: #181a1f;
      border-bottom: 1px solid #30333a;
      flex-wrap: wrap;
    }
    button, input {
      color: #f4f4f5;
      background: #24272f;
      border: 1px solid #3b3f49;
      border-radius: 6px;
      padding: 7px 10px;
      font: inherit;
    }
    button { cursor: pointer; min-width: 42px; }
    button:hover { background: #30343e; }
    label {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      white-space: nowrap;
    }
    input[type="range"] { width: 150px; padding: 0; }
    .stage {
      min-height: 0;
      overflow: auto;
      display: grid;
      place-items: center;
      background: #0b0c0e;
    }
    canvas {
      image-rendering: auto;
      background: #000;
      box-shadow: 0 0 0 1px #30333a;
    }
    .meta {
      color: #c7c9d1;
      min-width: 260px;
      font-variant-numeric: tabular-nums;
    }
  </style>
</head>
<body>
  <div class="toolbar">
    <button id="play">Play</button>
    <button id="prev">Prev</button>
    <button id="next">Next</button>
    <label>Frame <input id="frame" type="range" min="0" value="0"></label>
    <label>FPS <input id="fps" type="number" min="1" max="120" value="12"></label>
    <label>Zoom <input id="zoom" type="range" min="0.1" max="8" step="0.1" value="1"></label>
    <label><input id="annotate" type="checkbox" checked> Stars</label>
    <span id="meta" class="meta"></span>
  </div>
  <div class="stage">
    <canvas id="canvas"></canvas>
  </div>
  <script>
    const state = {
      frames: [],
      index: 0,
      playing: false,
      timer: null,
      playToken: 0,
      loading: false,
      image: new Image(),
      json: null,
      zoom: 1,
      annotate: true,
    };

    const canvas = document.getElementById('canvas');
    const ctx = canvas.getContext('2d');
    const playBtn = document.getElementById('play');
    const frameInput = document.getElementById('frame');
    const fpsInput = document.getElementById('fps');
    const zoomInput = document.getElementById('zoom');
    const annotateInput = document.getElementById('annotate');
    const meta = document.getElementById('meta');

    async function loadManifest() {
      const res = await fetch('/api/frames');
      const data = await res.json();
      state.frames = data.frames;
      frameInput.max = Math.max(0, state.frames.length - 1);
      await loadFrame(0);
    }

    async function loadFrame(index) {
      if (!state.frames.length) return;
      state.loading = true;
      state.index = (index + state.frames.length) % state.frames.length;
      frameInput.value = state.index;
      const frame = state.frames[state.index];
      const jsonRes = await fetch(frame.json);
      state.json = await jsonRes.json();
      const image = new Image();
      await new Promise((resolve, reject) => {
        image.onload = resolve;
        image.onerror = reject;
        image.src = frame.image;
      });
      state.image = image;
      state.loading = false;
      draw();
    }

    async function loadFrameSafe(index) {
      try {
        await loadFrame(index);
      } catch (err) {
        state.loading = false;
        meta.textContent = String(err);
        console.error(err);
      }
    }

    function draw() {
      const w = Math.max(1, Math.round(state.image.naturalWidth * state.zoom));
      const h = Math.max(1, Math.round(state.image.naturalHeight * state.zoom));
      canvas.width = w;
      canvas.height = h;
      ctx.imageSmoothingEnabled = state.zoom < 3;
      ctx.drawImage(state.image, 0, 0, w, h);

      if (state.annotate && state.json && Array.isArray(state.json.stars)) {
        ctx.save();
        ctx.scale(state.zoom, state.zoom);
        ctx.lineWidth = Math.max(1 / state.zoom, 0.25);
        ctx.strokeStyle = '#42f5b3';
        ctx.fillStyle = '#42f5b3';
        for (const star of state.json.stars) {
          ctx.beginPath();
          ctx.arc(star.x, star.y, 5, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.restore();
      }

      const pose = state.json?.camera_pose || {};
      meta.textContent =
        `${state.index + 1}/${state.frames.length}  ` +
        `t=${Number(state.json?.time_s || 0).toFixed(3)}s  ` +
        `RA=${Number(pose.ra_deg || 0).toFixed(4)}  ` +
        `Dec=${Number(pose.dec_deg || 0).toFixed(4)}  ` +
        `Roll=${Number(pose.roll_deg || 0).toFixed(4)}`;
    }

    function setPlaying(value) {
      state.playing = value;
      state.playToken += 1;
      playBtn.textContent = value ? 'Pause' : 'Play';
      if (state.timer) clearTimeout(state.timer);
      state.timer = null;
      if (value) {
        const token = state.playToken;
        const tick = async () => {
          if (!state.playing || token !== state.playToken) return;
          const started = performance.now();
          await loadFrameSafe(state.index + 1);
          if (!state.playing || token !== state.playToken) return;
          const delay = Math.max(1, 1000 / Number(fpsInput.value || 12));
          const elapsed = performance.now() - started;
          state.timer = setTimeout(tick, Math.max(1, delay - elapsed));
        };
        state.timer = setTimeout(tick, 0);
      }
    }

    playBtn.onclick = () => setPlaying(!state.playing);
    document.getElementById('prev').onclick = () => loadFrameSafe(state.index - 1);
    document.getElementById('next').onclick = () => loadFrameSafe(state.index + 1);
    frameInput.oninput = () => loadFrameSafe(Number(frameInput.value));
    fpsInput.onchange = () => { if (state.playing) setPlaying(true); };
    zoomInput.oninput = () => { state.zoom = Number(zoomInput.value); draw(); };
    annotateInput.onchange = () => { state.annotate = annotateInput.checked; draw(); };
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space') { e.preventDefault(); setPlaying(!state.playing); }
      if (e.code === 'ArrowLeft') loadFrameSafe(state.index - 1);
      if (e.code === 'ArrowRight') loadFrameSafe(state.index + 1);
    });

    loadManifest().catch(err => {
      meta.textContent = String(err);
      console.error(err);
    });
  </script>
</body>
</html>
"""


class ViewerHandler(BaseHTTPRequestHandler):
    output_dir: Path = Path('.')

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def send_bytes(self, data: bytes, content_type: str):
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, data):
        self.send_bytes(json.dumps(data).encode('utf-8'), 'application/json')

    def send_404(self):
        self.send_error(404, 'Not found')

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == '/':
            self.send_bytes(HTML.encode('utf-8'), 'text/html; charset=utf-8')
            return

        if path == '/api/frames':
            images_dir = self.output_dir / 'images'
            jsons_dir = self.output_dir / 'jsons'
            frames = []
            for image_path in sorted(images_dir.glob('*.png')):
                stem = image_path.stem
                json_path = jsons_dir / f'{stem}.json'
                if json_path.exists():
                    frames.append({
                        'image': f'/frame/image/{stem}.png',
                        'json': f'/frame/json/{stem}.json',
                    })
            self.send_json({'frames': frames})
            return

        if path.startswith('/frame/image/'):
            name = unquote(path.rsplit('/', 1)[-1])
            self.serve_file(self.output_dir / 'images' / name)
            return

        if path.startswith('/frame/json/'):
            name = unquote(path.rsplit('/', 1)[-1])
            self.serve_file(self.output_dir / 'jsons' / name)
            return

        self.send_404()

    def serve_file(self, path: Path):
        root = self.output_dir.resolve()
        target = path.resolve()
        if root not in target.parents and target != root:
            self.send_404()
            return
        if not target.exists() or not target.is_file():
            self.send_404()
            return
        content_type = mimetypes.guess_type(str(target))[0] or 'application/octet-stream'
        self.send_bytes(target.read_bytes(), content_type)


def main():
    parser = argparse.ArgumentParser(description='Serve a StarSim video_output directory')
    parser.add_argument('output_dir', nargs='?', default='video_output_simple',
                        help='Directory containing images/ and jsons/')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    if not (output_dir / 'images').is_dir() or not (output_dir / 'jsons').is_dir():
        print(f"Error: expected images/ and jsons/ under {output_dir}")
        sys.exit(1)

    ViewerHandler.output_dir = output_dir
    server = ThreadingHTTPServer((args.host, args.port), ViewerHandler)
    print(f"Serving {output_dir}")
    print(f"Open http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
