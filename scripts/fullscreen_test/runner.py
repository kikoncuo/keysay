#!/usr/bin/env python3
"""Run ONE overlay variant through the fullscreen-Space experiment.

Usage: runner.py <variant>
Appends a result record to /tmp/fsx/results.json (a JSON list).

Protocol:
 1. spawn overlay_variant.py <variant>; wait for overlay_info.json
 2. sanity: overlay windowNumber present in on-screen list on normal Space
 3. open TextEdit (fallback Notes), AX-set its window AXFullScreen=True
    -> macOS switches active Space to the new fullscreen Space
 4. sample on-screen window list at t=3,4,5,6s: overlay present? layer?
    plus guard: target still fullscreen (AX readback) + frontmost
 5. cleanup: AXFullScreen=False, wait, record post-exit recovery, kill all
"""
import json, os, signal, subprocess, sys, time

import Quartz
from ApplicationServices import (AXUIElementCreateApplication,
                                 AXUIElementCopyAttributeValue,
                                 AXUIElementSetAttributeValue)
from AppKit import NSWorkspace
from CoreFoundation import kCFBooleanTrue, kCFBooleanFalse

FSX = "/tmp/fsx"
INFO = f"{FSX}/overlay_info.json"
RESULTS = f"{FSX}/results.json"
LOGS = f"{FSX}/logs"
PY = sys.executable
os.makedirs(LOGS, exist_ok=True)

# ------------------------------------------------------------------ CG helpers

def onscreen():
    return Quartz.CGWindowListCopyWindowInfo(
        Quartz.kCGWindowListOptionOnScreenOnly, Quartz.kCGNullWindowID) or []


def find_win(num):
    for w in onscreen():
        if w.get("kCGWindowNumber") == num:
            return dict(w)
    return None


def frontmost_pid():
    app = NSWorkspace.sharedWorkspace().frontmostApplication()
    return int(app.processIdentifier()) if app else None

# ------------------------------------------------------------------ AX helpers

def ax_first_window(pid, timeout=15):
    """Pick the first window whose AXFullScreen attribute is SETTABLE
    (a real AXStandardWindow, not fullscreen-toolbar/proxy windows)."""
    from ApplicationServices import AXUIElementIsAttributeSettable
    el = AXUIElementCreateApplication(pid)
    deadline = time.time() + timeout
    while time.time() < deadline:
        err, wins = AXUIElementCopyAttributeValue(el, "AXWindows", None)
        if err == 0 and wins:
            for w in wins:
                e, settable = AXUIElementIsAttributeSettable(w, "AXFullScreen", None)
                if e == 0 and settable:
                    return w
        time.sleep(0.5)
    return None


def ax_get_fullscreen(win):
    err, val = AXUIElementCopyAttributeValue(win, "AXFullScreen", None)
    if err != 0:
        return None
    return bool(val)


def ax_set_fullscreen(win, flag):
    return AXUIElementSetAttributeValue(
        win, "AXFullScreen", kCFBooleanTrue if flag else kCFBooleanFalse)

# ------------------------------------------------------------------ target app

TARGETS = [("TextEdit", "com.apple.TextEdit"), ("Notes", "com.apple.Notes"),
           ("Freeform", "com.apple.freeform")]


def launch_target():
    """Returns (name, pid, ax_window) or (None, None, None)."""
    dummy = f"{FSX}/dummy.txt"
    if not os.path.exists(dummy):
        with open(dummy, "w") as f:
            f.write("fsx fullscreen target\n")
    for name, _bid in TARGETS:
        if name == "TextEdit":
            subprocess.run(["open", "-a", name, dummy], capture_output=True)
        else:
            subprocess.run(["open", "-a", name], capture_output=True)
        pid = None
        for _ in range(20):
            p = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True)
            if p.stdout.strip():
                pid = int(p.stdout.split()[0])
                break
            time.sleep(0.5)
        if pid is None:
            continue
        win = ax_first_window(pid)
        if win is not None and ax_get_fullscreen(win) is not None:
            return name, pid, win
        subprocess.run(["kill", str(pid)], capture_output=True)
        time.sleep(1)
    return None, None, None


def kill_target(name, pid):
    if pid:
        subprocess.run(["kill", str(pid)], capture_output=True)
        time.sleep(0.5)
        subprocess.run(["pkill", "-9", "-x", name], capture_output=True)

# ------------------------------------------------------------------ main run

def run_variant(variant):
    rec = {"variant": variant, "valid": False, "samples": [], "notes": []}
    # fresh info file
    if os.path.exists(INFO):
        os.remove(INFO)
    errlog = open(f"{LOGS}/{variant}.stderr", "w")
    proc = subprocess.Popen([PY, f"{FSX}/real_pill.py" if variant=="V13_realpill" else f"{FSX}/overlay_variant.py", variant],
                            stdout=errlog, stderr=errlog)
    rec["overlay_pid"] = proc.pid

    info = None
    deadline = time.time() + 20
    while time.time() < deadline:
        if proc.poll() is not None:
            rec["notes"].append(f"CRASH: overlay exited early rc={proc.returncode}")
            rec["crash"] = True
            _finish(rec)
            return rec
        if os.path.exists(INFO):
            try:
                with open(INFO) as f:
                    info = json.load(f)
                if info.get("variant") == variant:
                    break
            except Exception:
                pass
        time.sleep(0.25)
    if not info:
        rec["notes"].append("overlay never wrote info file")
        proc.kill()
        _finish(rec)
        return rec
    rec["overlay_info"] = info
    wnum = info["windowNumber"]

    # step 2: sanity on normal Space
    time.sleep(1.0)
    sanity = None
    for _ in range(10):
        sanity = find_win(wnum)
        if sanity:
            break
        time.sleep(0.5)
    if not sanity:
        rec["notes"].append("SANITY FAIL: overlay not on-screen on normal Space")
        proc.kill()
        _finish(rec)
        return rec
    rec["sanity_layer"] = int(sanity.get("kCGWindowLayer"))
    rec["sanity_bounds"] = {k: float(v) for k, v in dict(sanity.get("kCGWindowBounds") or {}).items()}

    # step 3: fullscreen target app
    tname, tpid, twin = launch_target()
    rec["target"] = {"app": tname, "pid": tpid}
    if twin is None:
        rec["notes"].append("INVALID: no target app window with AXFullScreen attr")
        proc.kill()
        _finish(rec)
        return rec

    err = ax_set_fullscreen(twin, True)
    if err != 0:
        rec["notes"].append(f"INVALID: AXFullScreen set failed err={err}")
        kill_target(tname, tpid)
        proc.kill()
        _finish(rec)
        return rec

    t0 = time.time()
    time.sleep(3.0)  # Space transition animation

    # confirm fullscreen actually engaged
    fs_ok = False
    for _ in range(8):
        if ax_get_fullscreen(twin):
            fs_ok = True
            break
        time.sleep(0.5)
    if not fs_ok:
        rec["notes"].append("INVALID: AXFullScreen readback never true")
    else:
        rec["valid"] = True

    # step 4: samples at t=3,4,5,6
    if fs_ok:
        while time.time() - t0 < 3.0:
            time.sleep(0.05)
        for _i in range(4):
            t = round(time.time() - t0, 1)
            if proc.poll() is not None:
                rec["samples"].append({"t": t, "overlay": "CRASH"})
                rec["crash"] = True
                break
            ow = find_win(wnum)
            te_fs = ax_get_fullscreen(twin)
            te_front = frontmost_pid() == tpid
            # target window on-screen bounds (fullscreen space is active?)
            te_bounds = None
            for w in onscreen():
                if w.get("kCGWindowOwnerPID") == tpid and w.get("kCGWindowLayer") == 0:
                    te_bounds = {k: float(v) for k, v in dict(w.get("kCGWindowBounds") or {}).items()}
                    break
            rec["samples"].append({
                "t": t,
                "overlay_present": ow is not None,
                "overlay_layer": int(ow.get("kCGWindowLayer")) if ow else None,
                "target_fullscreen": te_fs,
                "target_frontmost": te_front,
                "target_bounds": te_bounds,
            })
            time.sleep(1.0)

    # step 5: cleanup + recovery check
    ax_set_fullscreen(twin, False)
    time.sleep(2.5)
    if proc.poll() is None:
        rw = find_win(wnum)
        rec["recovered_on_normal_space"] = rw is not None
    kill_target(tname, tpid)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    time.sleep(1.0)
    _finish(rec)
    return rec


def _finish(rec):
    results = []
    if os.path.exists(RESULTS):
        with open(RESULTS) as f:
            results = json.load(f)
    results.append(rec)
    with open(RESULTS, "w") as f:
        json.dump(results, f, indent=2, default=str)


if __name__ == "__main__":
    rec = run_variant(sys.argv[1])
    print(json.dumps(rec, indent=2, default=str))
