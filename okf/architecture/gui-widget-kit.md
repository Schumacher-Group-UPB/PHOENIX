---
type: Architecture
title: GUI widget kit
description: The shared building blocks of the redesigned GUI: sections, property rows and their states, fields, buttons, lists, callouts and the sidebar row helpers.
resource: include/gui/widgets/kit.hpp
tags: [gui, imgui, widgets]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-12-05T00:00:00Z }
---

# What

`include/gui/widgets/kit.hpp` (implementation `kit.cpp`) is the one set of widgets that the Properties tabs, the
editor settings sidebars are built from. Sizes and colours come from the tokens described in
[the design system](/architecture/gui-design-system.md); the older helpers (`collapsibleSection()`,
`ghostButton()`, `accentButton()`, `switchControl()`, `segmentedSingle()`, `emptyState()`) forward to the kit or
share its styling. The Developer tab **Widgets** shows every element in every state.

# How

* **Sections.** `sectionBegin( id, icon, title, SectionOpts )` / `sectionEnd()` draw a bordered card with chevron,
  accent icon and bold title; the open state lives in the parent window's state storage under `id`, and
  `sectionEnd()` must be called whether or not the body is open. `SectionOpts` carries the initial state, a badge pill,
  a header tooltip and `greyed` (muted: the section does not apply now). `subSectionBegin()` / `subSectionEnd()` is a
  flat small-caps title with a hairline, no card.
* **Property rows.** `propertyRow( label, RowOpts, body )` lays out label, value, unit and a decorator slot, with a
  hairline underneath. `RowState` is Normal, Staged (warning ring and dot), Locked (dimmed, lock glyph, default
  tooltip "Applies at next launch. Stop the run to change it.") or Disabled (dimmed, ban glyph). `RowOpts` adds the
  unit, a description, a `why` line (the tooltip's "why disabled / how to enable") and `span` for controls that
  cover value and unit. `CompactRows` is an RAII scope that switches rows to the narrow metrics of a sidebar.
* **Fields.** `numberField()` (drag, click to type, increment arrows, clamped, optional typed-unit parsing; see
  [Number fields](#number-fields)), `intField()`,
  `pairField()` (X/Y with a link toggle that mirrors an edit to the other axis) and `choice()` (a segmented bar for up
  to three options, otherwise a dropdown) and `comboBegin( id, preview, width, fit_preview )`, the same dropdown with
  custom items (Selectable rows, greyed entries; close with `ImGui::EndCombo()`): a framed field with a chevron instead
  of the arrow box. Every dropdown of the GUI (matrix picker, colormap, display mode, snapshot fields) is built on it;
  bare `ImGui::BeginCombo` / `Combo`, `CollapsingHeader`, `DragFloat` and `InputInt` do not appear next to kit widgets.
  `switchControl()` is the on/off pill; it reserves its full width, so the next `SameLine()` item (or a label unit) never overlaps it. `sameLineOrWrapWidth( w )` continues the row only while an item `w` wide still fits.
* **Buttons.** `buttonPrimary()` (one per area), `buttonSecondary()`, `buttonDanger()`, `buttonGhost()` and the square
  `buttonIcon( id, icon, tooltip, active, ghost )`. `drawIconCentered()` draws a glyph centred on its visible outline
  inside a rectangle (used by the rail and the editor header).
* **Lists and feedback.** `listBegin()` / `listRow()` / `listEnd()` (icon tile, title, subtitle, badge, selection)
  with `listButtons()` for the add, remove and duplicate bar; `callout()` (Info, Warning, Success); `tagPill()`;
  `tooltipRich( title, desc, why )`; every tooltip (rich, plain `showTooltip()` / `attachTooltip()` and drag previews)
  goes through `beginTooltipFrame()` / `endTooltipFrame()`, which give it the one padding `Layout::kTooltipPad` (12 px
  on all sides, the mockup's `--s3`); `emptyState()` (icon, sentence, optional primary action) for a list or window with
  nothing to show.
* **Sidebar rows** (`include/gui/widgets/sidebar_rows.hpp`): one-line label + control rows for editor sidebars,
  `switchRow()`, `choiceRow()`, `numberRow()`, `floatRow()`, `intRow()`, `autoscaleRow()` and `actionButton()`, built on
  `propertyRow()`; use them inside `addSidebarSection()` bodies (see
  [GUI windows](/architecture/gui-windows.md#editor-frame-and-settings-sidebar)).

## Number fields

`numberField()` and `intField()` drag through `dragOrEditDouble()` / `dragOrEditInt()`
(`source/gui/widgets/plot_controls.cpp`, shared with `dragOrEditFloat()` by one template), and the value math is the
pure `include/gui/widgets/drag_step.hpp` (`dragValue()`, `nudgeValue()`, pinned by `tests/gui/drag_step_test.cpp`).

* **Drag.** The value at the press `v0` is kept for the whole drag, and every frame the value is recomputed from
  `v0`, the horizontal travel `dx` from the press point and the modifiers held now, never accumulated: plain
  `v0 + dx * 1 % |v0|` (a constant per-pixel step, so one drag grows linearly; larger changes take repeated drags).
  Integer fields move at least 0.05 per pixel and round. When `v0` is zero the caller's step (`NumberOpts::speed`,
  the registry `step`) is used per pixel, else 0.01.
* **Modifiers**, evaluated live with snap steps of 40 design pixels (`Layout::px`, so they follow the UI scale):
  Shift a tenth of the step; Ctrl integer multiples of `v0` (`v0 + k v0`, k = round(dx / 40 px): v0, 2 v0, 0, -v0;
  the fallback step as the unit when `v0` is zero); Alt decades (`v0 * 10^k`, sign kept, nothing for zero). Ctrl wins
  over Alt, Alt over Shift. Ctrl held at the press opens text editing (ImGui's Ctrl+click).
* **Escape** while dragging restores `v0` exactly and ends the drag. The field takes ImGui ownership of the key
  while the drag runs, which keeps ImGui's own Escape handling (keyboard navigation, off in PHOENIX) from also acting
  on it; PHOENIX binds no Escape shortcut of its own. The field returns true when the restore changed the value, and
  `dragCancelled()` reports the cancel for that frame in any case. `paramRow()` routes every cancel, also one where the
  value was dragged back to `v0` first, through `ParameterEditor::cancel()`, which re-applies `v0` if needed and drops
  the drag's coalesced timeline event (`TimelineRecorder::cancelGesture()`, which removes only the event that gesture
  appended), or resets the staged entry, so a cancelled drag leaves no change behind. `paramRow()` ends the gesture
  whenever no item is active, in every mode.
* **Bounds.** A field is unbounded when `min >= max` (equal, or reversed as in ImGui); `paramRow()` passes a
  one-sided registry range (only `min`, such as `--threads`) with the type's limit on the open side.
* **Typing.** A click without moving or a double-click edits the text, clamped to the bounds; `ImGui::DragScalar`
  draws the field and handles typing but is passed `ImGuiSliderFlags_ReadOnly`, so its own drag never moves the value.
* **Arrows.** While the field is hovered, chevrons at its left and right edges (inside the frame, in the dimmed text
  colour, the hovered one in the text colour) step it once per click: integers by 1, other values by 1 % of the
  current value (the zero fallback above), clamped. The hit zones are submitted before the field, so a click on an
  arrow neither starts a drag nor enters text editing, and the change returns like any other edit. The typed-unit
  (`parse`) field has them too; they are not submitted while the field is being dragged or typed in, but until the
  text field is focused a click at its edges hits an arrow instead of placing the caret there.

# Why

A drag that depends only on the press value and the current mouse position has no per-frame drift, so modifier
switches mid-drag and Escape are exact. A per-frame step proportional to the current value made one drag grow
exponentially (0.1 could reach 1e125).

A single kit keeps every window on one set of metrics and states, so a Locked or Staged value looks the same in the
Properties column and in a sidebar, and a restyle changes one file.

# Related

- [GUI design system](/architecture/gui-design-system.md) - tokens, fonts, scale and window classes.
- [GUI shell and Properties](/architecture/gui-shell.md) - where the rows and states are used.
- [GUI windows](/architecture/gui-windows.md) - the editors and their sidebars.
