"""Zero-GPU live tqdm progress bar watcher for detached scripts/run_all_gpu.py.
Streams live progress bars on stderr (shown above the Qualia chat composer) without touching the training process.
"""

import json
import os
import re
import sys
import time
from tqdm import tqdm


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main():
    pid = int(sys.argv[1]) if len(sys.argv) > 1 else 2210
    total_sec = 9000  # 2.5h pivot budget ($7.18)
    bar_time = tqdm(total=total_sec, desc="A100 2.5h Pivot", unit="s", dynamic_ncols=True, position=0)
    bar_steps = tqdm(total=100, desc="Total Plan %", unit="%", dynamic_ncols=True, position=1)

    last_t = 0
    last_pct = 0
    last_log_line = ""
    t_watch_start = time.time()

    try:
        while True:
            alive = pid_alive(pid)
            stage = "running"
            spend = 0.0
            best_str = ""
            pct = last_pct

            if os.path.exists("status.json"):
                try:
                    with open("status.json") as f:
                        st = json.load(f)
                    stage = st.get("stage", "running")
                    spend = float(st.get("est_spend_usd", 0.0))
                    # Compute approximate total-plan step completion across arms
                    plan = st.get("arm_step_plan", {})
                    tot_plan = sum(sum(v) for v in plan.values()) if plan else 1
                    prog = st.get("arms_progress", {})
                    done_steps = sum(int(v.get("env_steps", 0)) for v in prog.values())
                    pct = min(100, int(round(100.0 * done_steps / max(tot_plan, 1))))
                    bc = st.get("best_checkpoints", {})
                    if "arm_c" in bc:
                        c = bc["arm_c"]
                        best_str = f"C:K={c['killaura_wr']*100:.0f}%/H={c['hybrid_wr']*100:.0f}%"
                    elif "arm_b" in bc:
                        b = bc["arm_b"]
                        best_str = f"B:K={b['killaura_wr']*100:.0f}%"
                except Exception:
                    pass

            if os.path.exists("run_all.log"):
                try:
                    with open("run_all.log", "rb") as f:
                        f.seek(max(0, os.path.getsize("run_all.log") - 4096))
                        lines = f.read().decode("utf-8", errors="ignore").strip().splitlines()
                    if lines:
                        last_log_line = lines[-1]
                        if len(last_log_line) > 90:
                            last_log_line = last_log_line[:87] + "..."
                except Exception:
                    pass

            # Estimate elapsed from run_all.log mtime / start timestamp
            if os.path.exists("run_all.log"):
                try:
                    with open("run_all.log") as f:
                        first = f.readline()
                    m = re.search(r"\[(\d\d):(\d\d):(\d\d)\]", first)
                    if m:
                        now_gm = time.gmtime()
                        start_sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
                        cur_sec = now_gm.tm_hour * 3600 + now_gm.tm_min * 60 + now_gm.tm_sec
                        elapsed = (cur_sec - start_sec) % 86400
                    else:
                        elapsed = int(time.time() - t_watch_start)
                except Exception:
                    elapsed = int(time.time() - t_watch_start)
            else:
                elapsed = int(time.time() - t_watch_start)

            elapsed = min(total_sec, max(last_t, elapsed))
            if elapsed > last_t:
                bar_time.update(elapsed - last_t)
                last_t = elapsed
            if pct > last_pct:
                bar_steps.update(pct - last_pct)
                last_pct = pct

            bar_time.set_description(f"A100 [{stage}] ${spend:.2f}/$7.18")
            bar_steps.set_description(f"Steps ({best_str or 'warming up'})")
            bar_time.refresh()
            bar_steps.refresh()

            if stage == "completed" or not alive:
                if stage == "completed":
                    bar_steps.update(100 - last_pct)
                    bar_time.set_description(f"A100 [DONE] ${spend:.2f}")
                else:
                    bar_time.set_description(f"A100 [EXITED] {stage}")
                bar_time.refresh()
                bar_steps.refresh()
                print(f"\nWatcher finished: stage={stage}, alive={alive}, last={last_log_line}", flush=True)
                break

            time.sleep(5)
    finally:
        bar_time.close()
        bar_steps.close()


if __name__ == "__main__":
    main()
