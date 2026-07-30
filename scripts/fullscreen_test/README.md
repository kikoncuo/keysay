# Full-screen Space visibility harness

Measures whether an overlay window is actually visible on another app's
full-screen Space — the condition a 3-finger swipe creates and that nothing
else in the toolchain can test. It full-screens TextEdit via the Accessibility
API (macOS switches the active Space exactly as a swipe does) and samples
`CGWindowListCopyWindowInfo(kCGWindowListOptionOnScreenOnly)` for the overlay's
window number.

    python3 runner.py V13_realpill      # test the real FloatingPill
    python3 runner.py V0_current        # any variant from overlay_variant.py

Requires Accessibility for the invoking terminal. Results append to results.json.

## Measured findings (macOS 26.5, Qt 6.10 — results.json holds the raw runs)

For a Regular-activation-policy app, visibility on another app's full-screen
Space requires ALL of:
- collectionBehavior: CanJoinAllSpaces | FullScreenAuxiliary
  (Stationary or Transient both fine)
- styleMask: NSWindowStyleMaskNonactivatingPanel (1 << 7) — without it the
  window server refuses the window even with a correct collectionBehavior
- collectionBehavior must NOT include CanJoinAllApplications (1 << 18):
  Apple's header recommends it for "floating windows and system overlays",
  but it was measured to disqualify the window at every sample

Irrelevant: window level (25 and 1000 both pass), accessory activation policy
(sufficient but not necessary — Granola and Wispr Flow both run Regular).
An orderFrontRegardless() space-change observer cannot rescue a config that
fails on the above.
