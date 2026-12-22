"""Review completed rounds in a process isolated from controls and post-game reviews."""
import os
import time
from coach.round_learning import STORE, live_tick


def main():
    STORE.mkdir(parents=True, exist_ok=True)
    parent = os.getppid()
    while os.getppid() == parent:
        try:
            if (STORE/"since").exists():
                live_tick()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print("Live review error", type(exc).__name__, flush=True)
        time.sleep(3)


if __name__ == "__main__":
    main()
