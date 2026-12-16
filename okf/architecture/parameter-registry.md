---
type: Architecture
title: Parameter registry
description: The single descriptor table that drives CLI parsing, --help, the GUI parameter editor, config load and timeline replay.
resource: include/system/parameter_registry.hpp
tags: [cli, registry, help, gui, parameters]
status: stable
generated: { by: agent:phoenix-docs/1.0, at: 2026-11-10T00:00:00Z }
---

# What

The parameter registry is one table of `ParameterDescriptor` rows, declared in
`include/system/parameter_registry.hpp` and built in
`source/system/parameter_registry.cpp`. Every command-line flag — general or
declared by the active system document — is a row, and the row carries the flag's
name, type, getter, setter, range, unit, help text and GUI metadata. Four
consumers read the same rows: the argv parser, `--help`, the GUI parameter
editor, and the config/timeline paths. Adding a flag means adding one row.

The run-string syntax built on top of it is
[the command line](/usage/cli.md); this concept is the table and its wiring.

# How

## Where the rows come from

The table is assembled from two sources in `ParameterRegistry::all()`:

- `generalParameters()` — a function-local static vector literal covering help,
  files and paths, time control, solver, output, envelopes, random, hardware,
  benchmarking, runtime and project flags.
- `systemParameters(doc)` — one row per declared, non-derived parameter of the
  active `SystemDocument`, synthesized on demand.

`all()` caches the concatenation and rebuilds it when
`System::activeSystemVersion()` changes, so a system switch (or a `.phoenix`
import registering a different text) is reflected without a restart of the
process. Strings owned by synthesized rows are interned in a `std::deque`, because
`ParameterDescriptor` stores `const char*` and the pointers must outlive the
vector.

## The descriptor

| Field | Meaning |
| --- | --- |
| `cli_key`, `aliases` | Canonical flag and space-separated alternatives (`--path`, alias `workspace outputPath`) |
| `display_name`, `tooltip` | GUI label and hover text |
| `category` | `ParamCategory` — the GUI editor's grouping, titled by `categoryTitle()` |
| `type` | `Real`, `Int`, `Bool` or `String` |
| `get`, `set` | `std::function<ParamValue(SystemParameters&)>` / `(…, const ParamValue&)` |
| `runtime_updatable` | May be applied to a running solver |
| `requires_restart` | Editable, but only applied at start-up (e.g. `--solver`) |
| `structural` | Fixed at start-up; changes allocation shape or kernel feature flags |
| `launch_directive` | Describes how to start the process; never shown or re-emitted |
| `system_scoped` | Set through `--system <name> <p> <v>`, never as a top-level flag |
| `is_flag`, `multi_value` | No value token / consumes a keyword block |
| `cli_arg` | Whether the row is reachable from argv and listed in `--help` |
| `min`, `max`, `step`, `choices` | Validation bound, drag step for a zero value, enum combo |
| `unit`, `unit_dim` | Displayed unit and the `PHOENIX::Units::Dim` used to scale a value |
| `kernel_member` | Read-only annotation naming the raw `KernelParameters` field a snapshot captures |
| `arg_signature`, `unit`, `details`, `examples`, `sub_rows` | Documentation columns |
| `default_text`, `default_fn` | Static or computed default for the `--help` table |

General rows use the small factories `getK` / `setK` / `getS` / `setS` /
`getU` / `setU` / `getI` / `setI` / `getB` / `setB` / `getSt` / `setSt`, private to
`parameter_registry.cpp`, which build getter/setter lambdas over a member pointer. Rows without a `set` document without parsing; rows with a `get`
but no `set` print a live default but are not applied by the argv pass. Rows with
`cli_arg = false` (the end time, timestep, timestep schedule, history-matrix
switch, output format and noise type, among others) are the GUI and timeline keys for fields
whose command-line form is a grouped clause (`--time`, `--output`, `--noise`,
`--solver`); they are neither parsed from argv nor listed in `--help`.

## How a value reaches SystemParameters

`ParameterRegistry::applyParametersFromArgv(sys, argc, argv, include_restart_required)`
walks `all()` and, per row:

1. builds the match keys — the canonical key with its leading dashes stripped,
   plus every alias, matched with `CLIO::findInArgvLast` so the **last** occurrence
   wins;
2. skips rows with no setter, `multi_value` rows (they have dedicated parsers),
   `system_scoped` rows, `!cli_arg` rows, and `requires_restart` rows when the
   caller is a live config load rather than start-up;
3. parses the next token with `parseParamValue(type, token)` — or, when
   `unit_dim >= 0` and the type is `Real`, with
   `sys.parseQuantityArg(token, dim, key)`, so `--L 1mm` scales into the base
   length unit;
4. calls the setter.

`--backend` is applied first, because other setters validate against it;
`--noise engine` warns and keeps the current engine when the chosen backend
cannot build the requested one.

A setter that must tell an explicit value from the default records it in an
`*_explicit` flag of `SystemParameters` (`backend_explicit`, `ui_scale_explicit`).
`--ui-scale` uses it for its precedence: given on the command line it overrides the
UI scale persisted by the GUI's Preferences and the one stored in a loaded project;
without it the GUI resolves the scale itself (see
[UI scale](/architecture/gui-design-system.md#ui-scale)).

A declared system parameter's row routes through the generic store:
`get` calls `SystemParameters::systemValue(name)` and `set` calls
`setSystemValue(name, value)` (`source/system/system_values.cpp`). Both read and
write `SystemParameters::system_values`, the `unordered_map<string, ParamValue>`
that `KernelRuntime::scalarValue()` and the observable scalar lookup also read.
`setSystemValue` is transactional once the derived formulas have been evaluated:
it stores the new base value, re-runs `evaluateDerivedFormulas()`, and rolls the
whole map back with a printed error if a formula now fails.

System rows are never matched as top-level flags. They are applied by
`SystemParameters::applySystemParameterValues()` from the inline block after
`--system`:

```
--system <name|path> <param> <value> <param> <value> ...
```

That parser stops at the first dash-prefixed token, rejects unknown names,
rejects derived parameters (they are computed, not set), and validates the parsed
value against the declared `& range` / `& set` before storing it. The start-up
order in `SystemParameters::SystemParameters(argc, argv)` is: resolve the system
document and seed its defaults, build the unit table, apply the inline system
values, apply the general registry rows, build and parse the envelope slots, seed
the observable and tracker specs, compute the grid-dependent built-ins, evaluate
the formulas, resolve the timestep, evaluate the guards, build the envelope
`dt` schedule, then validate.

## Grouped-clause parsers

The rows with `cli_arg = false` and the multi-value flags are parsed by dedicated
clause parsers, not by the registry pass. `SystemParameters::init()`
(`source/system/system_initialization.cpp`) is only the driver: after the registry
pass it calls the parsers below in this order, and the order is load-bearing
(`--output` reads the end time from `--time`; the analysis parser reads the envelope
slots). Each parser is a `SystemParameters` member declared in
`include/system/system_parameters.hpp` and defined in `source/system/cli/`.

| Order | Clause | File |
| --- | --- | --- |
| 1 | `--time` | `parse_time.cpp` |
| 2 | `--output`, then `--fft` | `parse_output.cpp` (`--output` grammar in `OutputClauseParser`) |
| 3 | `--solver` | `parse_solver.cpp` |
| 4 | `--L`, `--N`, `--imagTime` | `system_initialization.cpp` |
| 5 | `--initRandom`, `--noise` | `parse_random.cpp` |
| 6 | `--boundary` | `parse_boundary.cpp` |
| 7 | envelope slots (`parseEnvelopeSlots`) | `source/system/system_registry.cpp` |
| 8 | `--trackPoint`, `--trackCut`, `--matrixStats`, `--trackTopology`, `--trackMode` | `parse_analysis.cpp` |
| 9 | `--benchmark` | `parse_benchmark.cpp` |
| 10 | `--jit`, `--autotune` | `parse_jit.cpp` |
| 11 | `--filehandler` | `parse_output.cpp` |
| 12 | `--harness`, `--runs` | `parse_runs.cpp` |
| 13 | `--timeline` | `parse_timeline.cpp` |

`parseCliPolicy()` (`cli_policy.cpp`) handles `--cli` and `-headless` before `init()`.
The token helpers they share (block separators, the cadence clause, byte sizes) are
declared in `include/system/cli_clause_helpers.hpp`.
`toRunstring()` is the inverse of these parsers and lives in `system_runstring.cpp`
beside the round-trip check, one emitter per clause group, so a parser change and its
emitter change are made together. An unknown token in an envelope `type`, `behaviour`,
`time` or `ads` clause throws a `std::runtime_error` that names the token and lists the
valid ones.

## `--help` and `--help markdown`

`SystemParameters::printHelp(HelpOptions)` in `source/system/system_print_output.cpp`
renders the table. `HelpOptions` is `{verbose, markdown, json, filters}`; the
constructor sets it from `--help`/`-h`, `--helpVerbose`/`-hv`,
`--markdown`/`-mk`, and from the topic tokens, where the words `verbose`,
`markdown` and `json` are flags rather than filters. So `--help markdown`,
`--help --markdown` and `-mk` all produce the same table.

The renderer takes every row with `cli_arg` and a key, deduplicates by key, and
groups by `helpSectionOf(row)` — a separate mapping from `ParamCategory`, so the
help sections can be reordered without moving a GUI widget. Sections print in
`helpSectionOrder()`; the system section's title is `System: <document name>`.
Each row prints `flagNames()` (key plus aliases), `inputSignature()`, the tooltip
or display name, `flagNotes()` (restart/live/structural annotations) and the
default from `defaultText()` — `default_fn` first, then the live getter, then
`default_text`.

Three output forms share that row set. Aligned text goes to stdout through
`print::raw` (no log gutter, so `--help > ref.txt` is clean) and carries a USAGE
block, a QUICK START (`kQuickStartRunstring`, run by the example test) and a
`(--help <topic>)` pointer per section; `--helpVerbose` switches to long
descriptions, examples and keyword sub-rows. Markdown is one
`| Option | Inputs | Description | Default |` table per section; every cell is
escaped with character references (`|`, `<`, `>`, `&`, `*`) and `<br>`, backtick
spans become `<code>`, so each row has the same number of `|`. With `verbose` each
option also gets a `###` section with its details, keyword list and examples. JSON
(schema 2) is always complete whatever the verbosity: `schema`, `usage`, `system`,
`topics`, `suggestions`, then one object per descriptor, hidden ones included
(`"hidden": true`), with `key`, `display_name`, `section`, `hidden`, `signature`,
`type`, `unit`, `default` (display text), `default_value` (a number, boolean, array of numbers or string; `null` for a machine-dependent default whose text is in `default_note`), `repeat`,
`runtime_updatable`, `requires_restart`, `structural`, `launch_directive`,
`aliases`, `choices`, `range` (`{min, max}` or null), `description`, `details`,
`examples` and `sub_rows` (`{keyword, description}`). A topic that matches nothing
prints no banner or device list, only close topic names. Filters match a
section key or title, a flag name without dashes, an alias, or the active
system's name/stem — literal or glob — and a filter naming the system selects
the whole System section. Rows that are parsed by dedicated code rather than by a
setter — `--benchmark`, `--envelope` — are still listed so `--help` is a complete
reference; the observable grammar lives in the `--system` details. Defaults print
as shortest round-trip text with the unit inside the quotes (`Default is
'3e-06 eV*mum^2'`).

## Unknown flags

`cli::rejectUnknownFlags()` (`source/system/cli/cli_unknown_flags.cpp`) runs at the
start of the `SystemParameters` constructor, after the help and device-query exits.
Every dash-prefixed token (as `keywordBlockEnd` defines it, so negative numbers are
values) must be a registry key or alias with one or two dashes, or an internal flag
(`-h`, `-hv`, `-mk`, `--debug`, `--device`, `--hm`, `--test-*`). Otherwise it throws
`UsageError`, which `main()` maps to exit status 2 and the GUI launch path reports as
a rejected configuration. The message carries a "did you mean" from `closestMatch()`
(edit distance) or a small table of common mistakes (`--tend` suggests
`--time <END>`). System parameters after `--system <name>`, keyword-block contents
and values are not dash-prefixed and never reach the check. `--threads 0` and other
values below a descriptor's `min` are rejected by `applyParametersFromArgv`; solver
scheme names are matched case-insensitively and an unknown one lists the schemes;
tracker matrix names are checked against the active system in `validateInputs()`.

## Example test

`PHOENIX_cli_help_test` (`tests/system/cli_help_test.cpp`) checks that every
example of every registry row (and the QUICK START) uses only known flags, and, when
the executable is built, that it parses (`--test-parse-only`: construct and validate
`SystemParameters`, exit 0, run nothing). It also checks Markdown row field counts,
the JSON keys, `--bogus` and `--tend` exits and the no-match output. Examples that
name an input file are skipped; an example that needs another system says so with
`--system` in the line.

## GUI binding

The GUI does not keep a second table. `include/gui/core/parameter_registry.hpp`
re-exports `ParameterRegistry::all`, `findParameter`, `ParamValue`,
`parseParamValue`, `paramValueToString` and the schedule encoders, and adds one
predicate:

```cpp
inline bool editableIn( const ParameterDescriptor& d, ParamEditContext c ) {
    return c == ParamEditContext::Running ? d.runtime_updatable : d.set != nullptr;
}
```

The Properties window lays the registry out through the declarative spec in
`include/gui/core/property_spec.hpp`: a row names a registry key (`paramRow()` in
`source/gui/windows/properties_rows.cpp` takes the label, unit, range and tooltip from the descriptor and
renders a widget per `type`: a segmented bar or dropdown for `choices`, a number field, a switch for a bool) or a
custom widget. A number field drags by 1 % of the value at the press per pixel; `step` is only the per-pixel step
while that value is zero (see [the widget kit](/architecture/gui-widget-kit.md#number-fields)). Edits go through
`ParameterEditor` (`include/gui/core/parameter_editor.hpp`), which writes the same `d.set(sys, v)`: directly before a
launch, live (timeline-recorded) or staged while running. The "Revert to default" action replays the captured
`d.get(sys)` values. `tests/gui/property_spec_test.cpp` fails when a GUI-editable key (`isGuiEditable()`) is in no
row, in two rows or not in `hiddenKeys()`. Structural rows have no setter on purpose, so they are never
written into a live `SystemParameters`: the Properties rows stage them as run-string
text and relaunch, and `launch_directive` rows are never offered.

Because a relaunch serializes the configuration with
`SystemParameters::toRunstring()` and re-parses it, the registry's `default_fn`
for a composite flag (`--time`, `--solver`, `--fft`) is what keeps the emitted
text a faithful description of what ran. `--test-runstring-roundtrip` checks this: it
serialises, re-parses, serialises again, and fails on a differing line or on any
warning the re-parse raised (`print::warningCount()`), so a clause parser that does
not skip the block-separator tokens of an emitted runstring is caught.

# Why

One table, because the alternative is four lists that disagree: the parser
accepts a flag the help does not document, the GUI edits a field the CLI never
sets, and a config file replays a value into the wrong member. Routing every path
through `get`/`set` also means the GUI and the timeline cannot bypass the
validation a CLI value gets, and last-wins matching is what makes
`--config base.txt --config override.txt` need no separate precedence rule.

# Examples

```bash
PHOENIX --system gpscalar --help             # general + gpscalar parameters
PHOENIX --system ./my.system --help markdown # the same as a table
PHOENIX --help json                          # the machine-readable form
PHOENIX --help solver envelope               # two sections
```

What the solver does with the values it receives is
[the solver](/architecture/solver.md); how the declared parameters are authored
is [system definition](/architecture/system-definition.md).
