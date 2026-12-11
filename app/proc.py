"""Proses anak server ASR (asr_server di eval_cs/.venv-live): start, cek siap, cek hidup, matikan seluruh pohon.

Di Windows proses anak dimasukkan ke Job Object dengan KILL_ON_JOB_CLOSE: bila proses aplikasi mati dengan cara apa
pun (termasuk dibunuh paksa), Windows ikut mematikan server. Penghentian normal: taskkill /T /F (seluruh pohon).
"""
from __future__ import annotations

import ctypes
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE_PY = ROOT / "eval_cs" / ".venv-live" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
HOST = "127.0.0.1"


def port_open(port: int, host: str = HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


class _WinJob:
    """Job Object Windows: semua proses di dalamnya mati saat handle terakhir ditutup (proses ini berakhir)."""

    JobObjectExtendedLimitInformation = 9
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000

    def __init__(self):
        from ctypes import wintypes

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO_COUNTERS),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.OpenProcess.restype = wintypes.HANDLE
        self.k32 = k32
        self.handle = k32.CreateJobObjectW(None, None)
        if not self.handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW")
        info = EXTENDED()
        info.BasicLimitInformation.LimitFlags = self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(wintypes.HANDLE(self.handle), self.JobObjectExtendedLimitInformation,
                                           ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError(ctypes.get_last_error(), "SetInformationJobObject")

    def add(self, pid: int) -> None:
        from ctypes import wintypes

        PROCESS_SET_QUOTA, PROCESS_TERMINATE = 0x0100, 0x0001
        h = self.k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
        if not h:
            raise OSError(ctypes.get_last_error(), "OpenProcess")
        try:
            if not self.k32.AssignProcessToJobObject(wintypes.HANDLE(self.handle), wintypes.HANDLE(h)):
                raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject")
        finally:
            self.k32.CloseHandle(wintypes.HANDLE(h))


class AsrServerProcess:
    """`python -m asr_server.server` di .venv-live sebagai proses anak; stdout -> log_path."""

    def __init__(self, model: str, preset: str, port: int, log_path: Path, cpu_threads: int | None = None,
                 python: Path = LIVE_PY):
        self.model, self.preset, self.port = model, preset, port
        self.log_path, self.cpu_threads, self.python = Path(log_path), cpu_threads, Path(python)
        self.proc: subprocess.Popen | None = None
        self._logf = None
        self.t_spawn: float | None = None
        self.t_ready: float | None = None
        self.job = None
        self.job_error = ""

    @property
    def cmd(self) -> list[str]:
        c = [str(self.python), "-u", "-m", "asr_server.server", "--model", self.model, "--port", str(self.port),
             "--preset", self.preset]
        if self.cpu_threads is not None:
            c += ["--cpu-threads", str(self.cpu_threads)]
        return c

    def start(self) -> None:
        if not self.python.is_file():
            raise RuntimeError(f"python .venv-live tidak ditemukan: {self.python}")
        if port_open(self.port):
            raise RuntimeError(f"port {self.port} sudah dipakai; hentikan proses itu dulu atau pakai --asr-port lain")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._logf = open(self.log_path, "a", encoding="utf-8")  # noqa: SIM115
        self._logf.write(f"===== app: start {' '.join(self.cmd)} {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        self._logf.flush()
        # Grup proses baru: Ctrl+C di konsol tidak langsung mengenai server; aplikasi yang mematikannya.
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH")}
        self.t_spawn = time.perf_counter()
        self.proc = subprocess.Popen(self.cmd, stdout=self._logf, stderr=subprocess.STDOUT, cwd=str(ROOT),
                                     creationflags=flags, env=env)
        if sys.platform == "win32":
            try:
                self.job = _WinJob()
                self.job.add(self.proc.pid)
            except OSError as e:  # tetap jalan; pembersihan normal tetap lewat taskkill
                self.job, self.job_error = None, str(e)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def returncode(self):
        return None if self.proc is None else self.proc.poll()

    def is_ready(self) -> bool:
        """Siap = proses hidup dan port terbuka (asr_server memuat model SEBELUM membuka port)."""
        ok = self.alive() and port_open(self.port)
        if ok and self.t_ready is None:
            self.t_ready = time.perf_counter()
        return ok

    def wait_ready(self, timeout: float = 180.0) -> float:
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            if not self.alive():
                raise RuntimeError(f"server ASR berhenti saat loading (kode {self.returncode()}); lihat {self.log_path}")
            if self.is_ready():
                return self.t_ready - self.t_spawn
            time.sleep(0.25)
        raise TimeoutError(f"server ASR tidak siap dalam {timeout:.0f} s; lihat {self.log_path}")

    def tail_log(self, n: int = 15) -> str:
        try:
            return "\n".join(self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
        except OSError:
            return ""

    def stop(self, timeout: float = 8.0) -> dict:
        """Matikan pohon proses server. Return bukti: pid, masih ada?, port bebas?"""
        out = {"pid": None, "was_alive": False}
        if self.proc is not None:
            pid = self.proc.pid
            out.update(pid=pid, was_alive=self.alive())
            if self.alive():
                if sys.platform == "win32":
                    # Server tanpa jendela tidak merespons taskkill tanpa /F; tidak ada state yang perlu di-flush
                    # (sama dengan eval_streaming: psutil.terminate = TerminateProcess di Windows).
                    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
                else:
                    self.proc.terminate()
                try:
                    self.proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=timeout)
            out["returncode"] = self.proc.poll()
        end = time.perf_counter() + 10
        while port_open(self.port) and time.perf_counter() < end:
            time.sleep(0.2)
        out["port_free"] = not port_open(self.port)
        if self._logf is not None:
            try:
                self._logf.close()
            except OSError:
                pass
            self._logf = None
        return out


def find_processes(pattern: str = "asr_server.server") -> list[dict]:
    """Proses python yang command line-nya memuat pattern (Windows, lewat CIM). Catatan: python.exe di venv
    Windows adalah peluncur yang menjalankan python dasar sebagai proses ANAK, jadi satu server = dua PID."""
    if sys.platform != "win32":
        return []
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          f"Where-Object {{ $_.CommandLine -like '*{pattern}*' }} | "
          "Select-Object ProcessId,ParentProcessId | ConvertTo-Json -Compress")
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60,
                       check=False)
    s = r.stdout.strip()
    if not s:
        return []
    data = json.loads(s)
    return data if isinstance(data, list) else [data]


def live_versions(python: Path = LIVE_PY) -> dict:
    """Versi paket di .venv-live (subprocess singkat, tanpa memuat model)."""
    code = (
        "import json,sys\nfrom importlib import metadata as m\nd={'python':sys.version.split()[0]}\n"
        "for p in ('faster-whisper','ctranslate2','whisper-live','websockets'):\n"
        "    try: d[p]=m.version(p)\n    except Exception: d[p]=None\n"
        "try: d['whisper-live-commit']=json.loads(m.distribution('whisper-live').read_text('direct_url.json'))"
        "['vcs_info']['commit_id']\nexcept Exception: d['whisper-live-commit']=None\nprint(json.dumps(d))\n")
    try:
        r = subprocess.run([str(python), "-c", code], capture_output=True, text=True, timeout=60, check=False)
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
