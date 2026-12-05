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
* **Fields.** `numberField()` (drag, click to type, clamped, optional typed-unit parsing), `intField()`,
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

# Why

A single kit keeps every window on one set of metrics and states, so a Locked or Staged value looks the same in the
Properties column and in a sidebar, and a restyle changes one file.

# Related

- [GUI design system](/architecture/gui-design-system.md) - tokens, fonts, scale and window classes.
- [GUI shell and Properties](/architecture/gui-shell.md) - where the rows and states are used.
- [GUI windows](/architecture/gui-windows.md) - the editors and their sidebars.
