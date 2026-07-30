#!/usr/bin/env python3
"""Overlay test harness: create a small always-on-top overlay per variant config,
write its NSWindow windowNumber + PID to /tmp/fsx/overlay_info.json, run event loop.

Usage: overlay_variant.py <variant>[+obs]
Variants: V0_current V1_accessory V2_nonact V3_qtfocus V4_acc_nonact V5_native
"+obs" suffix adds an NSWorkspace activeSpaceDidChange observer that calls
orderFrontRegardless() 0.5s after each space change.
"""
import sys, os, json, traceback

INFO = "/tmp/fsx/overlay_info.json"
NS_STATUS_WINDOW_LEVEL = 25
NS_SCREEN_SAVER_LEVEL = 1000
CB_ELECTRON = 265  # CanJoinAllSpaces(1)|Transient(8)|FullScreenAuxiliary(256) — Electron recipe
CB = 262417  # CanJoinAllSpaces|Stationary|FullScreenAuxiliary|CanJoinAllApplications
NONACTIVATING = 1 << 7


def write_info(win_num, extra=None):
    d = {"windowNumber": int(win_num), "pid": os.getpid(), "variant": VARIANT_FULL}
    if extra:
        d.update(extra)
    with open(INFO + ".tmp", "w") as f:
        json.dump(d, f)
    os.rename(INFO + ".tmp", INFO)


VARIANT_FULL = sys.argv[1]
WANT_OBS = VARIANT_FULL.endswith("+obs")
VARIANT = VARIANT_FULL[:-4] if WANT_OBS else VARIANT_FULL

# ---------------------------------------------------------------- native variant
if VARIANT == "V5_native":
    from AppKit import (NSApplication, NSPanel, NSColor, NSMakeRect, NSScreen,
                        NSApplicationActivationPolicyAccessory, NSBackingStoreBuffered,
                        NSTextField, NSWorkspace)
    from Foundation import NSObject
    from PyObjCTools import AppHelper

    app = NSApplication.sharedApplication()
    app.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

    sf = NSScreen.mainScreen().frame()
    rect = NSMakeRect(sf.size.width - 220, sf.size.height - 110, 200, 60)
    style = 0 | NONACTIVATING  # Borderless | NonactivatingPanel
    panel = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
        rect, style, NSBackingStoreBuffered, False)
    panel.setLevel_(NS_STATUS_WINDOW_LEVEL)
    panel.setCollectionBehavior_(CB)
    panel.setHidesOnDeactivate_(False)
    panel.setBackgroundColor_(NSColor.systemRedColor())
    label = NSTextField.labelWithString_("FSX " + VARIANT_FULL)
    label.setFrame_(NSMakeRect(10, 20, 180, 20))
    panel.contentView().addSubview_(label)
    panel.orderFrontRegardless()

    observer = None
    if WANT_OBS:
        class SpaceObs(NSObject):
            def spaceChanged_(self, note):
                from Foundation import NSTimer
                NSTimer.scheduledTimerWithTimeInterval_repeats_block_(
                    0.5, False, lambda t: panel.orderFrontRegardless())
        observer = SpaceObs.alloc().init()
        NSWorkspace.sharedWorkspace().notificationCenter(
            ).addObserver_selector_name_object_(
            observer, b"spaceChanged:",
            "NSWorkspaceActiveSpaceDidChangeNotification", None)

    write_info(panel.windowNumber(), {
        "styleMask": int(panel.styleMask()),
        "level": int(panel.level()),
        "cb": int(panel.collectionBehavior()),
        "policy": int(app.activationPolicy()),
    })
    AppHelper.runEventLoop()
    sys.exit(0)

# ---------------------------------------------------------------- Qt variants
from PyQt6.QtWidgets import QApplication, QWidget, QLabel, QVBoxLayout
from PyQt6.QtCore import Qt, QTimer
import objc
from ctypes import c_void_p
from AppKit import NSApp, NSApplicationActivationPolicyAccessory, NSWorkspace
from Foundation import NSObject

qapp = QApplication(sys.argv)

if VARIANT in ("V1_accessory", "V4_acc_nonact"):
    # BEFORE creating the widget
    NSApp.setActivationPolicy_(NSApplicationActivationPolicyAccessory)

flags = (Qt.WindowType.Tool
         | Qt.WindowType.FramelessWindowHint
         | Qt.WindowType.WindowStaysOnTopHint)
if VARIANT == "V3_qtfocus":
    flags |= Qt.WindowType.WindowDoesNotAcceptFocus

w = QWidget()
w.setWindowFlags(flags)
w.setStyleSheet("background: #cc2222; color: white; font-weight: bold;")
lay = QVBoxLayout(w)
lay.addWidget(QLabel("FSX " + VARIANT_FULL))
geo = qapp.primaryScreen().geometry()
w.setGeometry(geo.x() + geo.width() - 220, geo.y() + 50, 200, 60)
w.show()
qapp.processEvents()

view = objc.objc_object(c_void_p=c_void_p(int(w.winId())))
nswin = view.window()


def apply_native():
    # V7 family: Regular policy + Electron's exact recipe (level 1000, cb 265,
    # nonactivating). Tests whether Granola/Wispr's observed Regular-policy
    # overlays work because of level/cb rather than activation policy.
    if VARIANT == "V7_electron":
        nswin.setLevel_(NS_SCREEN_SAVER_LEVEL)
        nswin.setCollectionBehavior_(CB_ELECTRON)
        nswin.setStyleMask_(nswin.styleMask() | NONACTIVATING)
    elif VARIANT == "V9_no_nonact":
        nswin.setLevel_(NS_SCREEN_SAVER_LEVEL)
        nswin.setCollectionBehavior_(CB_ELECTRON)
    elif VARIANT == "V10_lvl25":
        nswin.setLevel_(NS_STATUS_WINDOW_LEVEL)
        nswin.setCollectionBehavior_(CB_ELECTRON)
        nswin.setStyleMask_(nswin.styleMask() | NONACTIVATING)
    elif VARIANT == "V12_stationary":
        nswin.setLevel_(NS_STATUS_WINDOW_LEVEL)
        nswin.setCollectionBehavior_(1 | 16 | 256)  # CanJoinAllSpaces|Stationary|FSAux
        nswin.setStyleMask_(nswin.styleMask() | NONACTIVATING)
    elif VARIANT == "V11_cb_cjaa":
        nswin.setLevel_(NS_SCREEN_SAVER_LEVEL)
        nswin.setCollectionBehavior_(CB_ELECTRON | 262144)
        nswin.setStyleMask_(nswin.styleMask() | NONACTIVATING)
    elif VARIANT == "V8_lvl1000":
        nswin.setLevel_(NS_SCREEN_SAVER_LEVEL)
        nswin.setCollectionBehavior_(CB)
    else:
        nswin.setLevel_(NS_STATUS_WINDOW_LEVEL)
        nswin.setCollectionBehavior_(CB)
    nswin.setHidesOnDeactivate_(False)
    nswin.setIgnoresMouseEvents_(False)
    if VARIANT in ("V2_nonact", "V4_acc_nonact"):
        nswin.setStyleMask_(nswin.styleMask() | NONACTIVATING)


apply_native()

# mirror the real app: re-apply level/cb periodically (never re-orders)
reapply = QTimer()
reapply.timeout.connect(apply_native)
reapply.start(2000)

observer = None
if WANT_OBS:
    class SpaceObs(NSObject):
        def spaceChanged_(self, note):
            QTimer.singleShot(500, lambda: nswin.orderFrontRegardless())
    observer = SpaceObs.alloc().init()
    NSWorkspace.sharedWorkspace().notificationCenter(
        ).addObserver_selector_name_object_(
        observer, b"spaceChanged:",
        "NSWorkspaceActiveSpaceDidChangeNotification", None)

write_info(nswin.windowNumber(), {
    "styleMask": int(nswin.styleMask()),
    "level": int(nswin.level()),
    "cb": int(nswin.collectionBehavior()),
    "policy": int(NSApp.activationPolicy()),
    "class": nswin.className(),
})

sys.exit(qapp.exec())
