"""Tests for the Settings "Learned automatically" section.

The dialog's one dangerous property is that _read_config rebuilds the WHOLE
Config from widgets: any field a widget forgets is silently reset. These tests
therefore go through the real SettingsWindow, not a mocked one — populating a
Config, driving the widgets, and reading the Config back out — so a regression
that drops learned rules on the floor fails here rather than in the field.

Run: python3 tests/test_settings_learned.py
"""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtWidgets import QApplication

from keysay.config import Config
from keysay.ui.settings_window import SettingsWindow, _LearnedRulesView

_app = QApplication.instance() or QApplication([])

RULES = [["Luis", "Lluis"], ["jose", "José"]]


def make_dialog(**overrides) -> SettingsWindow:
    cfg = Config(**overrides)
    return SettingsWindow(cfg)


passed = 0
failed = []


def check(name, fn):
    global passed
    try:
        fn()
        passed += 1
    except Exception as exc:  # noqa: BLE001
        failed.append((name, exc))


# ---------------------------------------------------------------------------
# _LearnedRulesView in isolation
# ---------------------------------------------------------------------------

def test_view_round_trip():
    v = _LearnedRulesView()
    v.set_pairs(RULES)
    assert v.get_pairs() == RULES
    # get_pairs returns copies — mutating them must not touch the view.
    v.get_pairs()[0][0] = "corrupted"
    assert v.get_pairs() == RULES


def test_view_empty_hint_visibility():
    v = _LearnedRulesView()
    v.set_pairs([])
    assert v._empty_hint.isVisibleTo(v)
    v.set_pairs(RULES)
    assert not v._empty_hint.isVisibleTo(v)
    v.clear_all()
    assert v._empty_hint.isVisibleTo(v)


def test_view_remove_emits_changed():
    v = _LearnedRulesView()
    v.set_pairs(RULES)
    fired = []
    v.changed.connect(lambda: fired.append(1))
    v._remove(0)
    assert v.get_pairs() == [["jose", "José"]]
    assert fired == [1]


def test_view_clear_all_on_empty_is_silent():
    v = _LearnedRulesView()
    fired = []
    v.changed.connect(lambda: fired.append(1))
    v.clear_all()
    assert fired == []


def test_view_drops_malformed_pairs():
    v = _LearnedRulesView()
    v.set_pairs([["a", "b"], ["only-one"], ["x", "y", "z"]])
    assert v.get_pairs() == [["a", "b"]]


# ---------------------------------------------------------------------------
# Through the real dialog
# ---------------------------------------------------------------------------

def test_populate_and_read_back():
    dlg = make_dialog(learned_replacements=[list(p) for p in RULES],
                      autolearn_enabled=True)
    cfg = dlg._read_config()
    assert cfg.learned_replacements == RULES
    assert cfg.autolearn_enabled is True
    assert dlg._learned_clear_btn.isEnabled()


def test_toggle_off_survives_read():
    dlg = make_dialog(autolearn_enabled=False)
    cfg = dlg._read_config()
    assert cfg.autolearn_enabled is False
    assert not dlg._learned_clear_btn.isEnabled()


def test_row_delete_reaches_config_and_saves():
    dlg = make_dialog(learned_replacements=[list(p) for p in RULES])
    saved = []
    dlg.settings_changed.connect(lambda c: saved.append(c))
    dlg._learned_rules._remove(0)
    assert dlg._read_config().learned_replacements == [["jose", "José"]]
    # The delete auto-saved, and the emitted config already lacks the rule.
    assert len(saved) == 1
    assert saved[0].learned_replacements == [["jose", "José"]]


def test_clear_all_reaches_config_and_disables_button():
    dlg = make_dialog(learned_replacements=[list(p) for p in RULES])
    saved = []
    dlg.settings_changed.connect(lambda c: saved.append(c))
    dlg._learned_rules.clear_all()
    assert dlg._read_config().learned_replacements == []
    assert not dlg._learned_clear_btn.isEnabled()
    assert len(saved) == 1


def test_refresh_learned_absorbs_committed_rule():
    dlg = make_dialog(learned_replacements=[["Luis", "Lluis"]],
                      context_words=["keysay"])
    saved = []
    dlg.settings_changed.connect(lambda c: saved.append(c))
    dlg.refresh_learned([["Luis", "Lluis"], ["mara", "Mara"]],
                        ["keysay", "Lluis"])
    # refresh must not itself auto-save — it is absorbing, not editing.
    assert saved == []
    # But the next rebuild-from-widgets keeps what the app committed.
    cfg = dlg._read_config()
    assert cfg.learned_replacements == [["Luis", "Lluis"], ["mara", "Mara"]]
    assert cfg.context_words == ["keysay", "Lluis"]
    assert dlg._learned_clear_btn.isEnabled()


def test_unrelated_edit_after_refresh_keeps_learned():
    # The original hazard: rule committed while the dialog is open, user then
    # touches ANY other control, dialog rebuilds Config from widgets.
    dlg = make_dialog()
    dlg.refresh_learned([["Luis", "Lluis"]], ["Lluis"])
    dlg._preserve_clipboard_toggle.set_on(True)
    dlg._auto_save()
    assert dlg._config.learned_replacements == [["Luis", "Lluis"]]
    assert "Lluis" in dlg._config.context_words


TESTS = [
    test_view_round_trip,
    test_view_empty_hint_visibility,
    test_view_remove_emits_changed,
    test_view_clear_all_on_empty_is_silent,
    test_view_drops_malformed_pairs,
    test_populate_and_read_back,
    test_toggle_off_survives_read,
    test_row_delete_reaches_config_and_saves,
    test_clear_all_reaches_config_and_disables_button,
    test_refresh_learned_absorbs_committed_rule,
    test_unrelated_edit_after_refresh_keeps_learned,
]

for t in TESTS:
    check(t.__name__, t)

if failed:
    for name, exc in failed:
        print(f"FAIL {name}: {exc!r}")
    print(f"\n{passed}/{len(TESTS)} passed")
    sys.exit(1)
print(f"\n{passed}/{len(TESTS)} passed")
