"""Run the REAL FloatingPill through the fullscreen experiment."""
import sys, os, json
sys.path.insert(0, "/Users/enriquealcazar/enrique/keysay")
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer
import objc
from ctypes import c_void_p

qapp = QApplication(sys.argv)
from keysay.ui.pill import FloatingPill
pill = FloatingPill()
pill.show()
qapp.processEvents()

def report():
    view = objc.objc_object(c_void_p=c_void_p(int(pill.winId())))
    win = view.window()
    info = {"windowNumber": int(win.windowNumber()), "pid": os.getpid(),
            "variant": "V13_realpill",
            "cb": int(win.collectionBehavior()), "styleMask": int(win.styleMask()),
            "level": int(win.level())}
    with open("/tmp/fsx/overlay_info.json.tmp", "w") as f:
        json.dump(info, f)
    os.rename("/tmp/fsx/overlay_info.json.tmp", "/tmp/fsx/overlay_info.json")

QTimer.singleShot(800, report)   # after showEvent has applied native flags
qapp.exec()
