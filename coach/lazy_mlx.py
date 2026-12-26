"""On-demand local inference for headless, rule-driven matches."""
import atexit
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlparse


class ManagedMLX:
    def __init__(self, command, healthy):
        self.command = command
        self.healthy = healthy
        self.child = None
        self.timer = None
        self.lock = threading.RLock()

    def running(self):
        child = self.child
        return child is not None and child.poll() is None

    def close(self):
        with self.lock:
            if self.timer:
                self.timer.cancel()
                self.timer = None
            if self.running():
                self.child.terminate()
                try:
                    self.child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.child.kill()
                    self.child.wait()
            self.child = None

    def _start(self):
        self.child = subprocess.Popen(
            self.command, env=dict(os.environ, HF_HUB_OFFLINE='1'),
            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 45
            while self.running() and time.monotonic() < deadline:
                if self.healthy() and self.running():
                    return
                time.sleep(.25)
            raise RuntimeError('MLX failed to start within 45 seconds')
        except BaseException:
            self.close()
            raise

    @contextmanager
    def request(self):
        with self.lock:
            if self.timer:
                self.timer.cancel()
                self.timer = None
            if not self.running():
                self._start()
            try:
                yield
            finally:
                # A cancelled timer may already be waiting on the lock.
                def expire():
                    with self.lock:
                        if self.timer is timer:
                            self.close()
                timer = threading.Timer(120, expire)
                timer.daemon = True
                self.timer = timer
                timer.start()


def configured_server(url, healthy):
    if os.getenv('TFT_LAZY_MLX') != '1':
        return None
    root = Path(__file__).resolve().parents[1]
    port = urlparse(url).port
    if not port or urlparse(url).hostname != '127.0.0.1':
        raise ValueError('Expected local MLX endpoint')
    server = ManagedMLX([
        str(root/'.venv/bin/mlx_lm.server'), '--model', 'Qwen/Qwen3-0.6B',
        '--adapter-path', os.environ['TFT_SERVING_ADAPTER'],
        '--host', '127.0.0.1', '--port', str(port),
    ], healthy)
    atexit.register(server.close)
    return server
