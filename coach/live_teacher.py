"""Review completed rounds in a process isolated from controls and post-game reviews."""
import os
import time
from coach.round_learning import STORE, live_tick


def main():
    STORE.mkdir(parents=True, exist_ok=True)
    parent = os.getppid()
    if os.getenv("TFT_FIELD_ARCHIVE")=="1" and os.getenv("TFT_FORMATION_WATCH","1")=="1":
        from threading import Thread
        from coach.formation_teacher import watch
        Thread(target=watch,args=(parent,),daemon=True,name="formation-review").start()
    while os.getppid() == parent:
        try:
            if (STORE/"since").exists():
                live_tick()
        except (OSError, ValueError, TypeError, KeyError) as exc:
            print("Live review error", type(exc).__name__, flush=True)
        time.sleep(3)


if __name__ == "__main__":
    main()
