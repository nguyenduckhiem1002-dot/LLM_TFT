"""macOS footprint checks between TFT matches. RSS omits compressed memory."""
import re
import subprocess
import sys


def footprint_mib(output, pid):
    column = None
    for line in output.splitlines():
        parts = line.split()
        if parts[:1] == ['PID'] and 'MEM' in parts:
            column = parts.index('MEM')
        if column is None or len(parts) <= column or parts[0] != str(pid):
            continue
        match = re.fullmatch(r'(\d+(?:\.\d+)?)([BKMG])[+-]?', parts[column])
        if match:
            return float(match[1]) * {'B': 2**-20, 'K': 2**-10, 'M': 1, 'G': 1024}[match[2]]
    return None


def over_budget(game_mib, ram_mib, pressure):
    return pressure in (2, 4) or game_mib >= ram_mib * .60


def _read(*args):
    return subprocess.check_output(args, text=True, timeout=3).strip()


def memory_sample():
    if sys.platform != 'darwin':
        return dict(blocked=False, unavailable=True)
    try:
        pid = int(_read('/usr/bin/pgrep', '-x', 'TFTClient-Mac-Shipping'))
        ram = int(_read('/usr/sbin/sysctl', '-n', 'hw.memsize')) // 2**20
        pressure = int(_read('/usr/sbin/sysctl', '-n', 'kern.memorystatus_vm_pressure_level'))
        mem = footprint_mib(_read('/usr/bin/top', '-l', '1', '-pid', str(pid), '-stats', 'pid,mem'), pid)
        if mem is None or mem <= 0 or ram <= 0:
            raise ValueError('Missing memory reading')
        return dict(pid=pid, game_mib=mem, ram_mib=ram, pressure=pressure,
                    blocked=over_budget(mem, ram, pressure))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(blocked=True, unavailable=True, error=type(exc).__name__)
