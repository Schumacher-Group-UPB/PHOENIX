---
type: Convention
title: Documentation standard
description: How repository knowledge is organised in okf/ and how C/C++ code is documented.
tags: [meta, documentation, doxygen, okf]
status: stable
generated: { by: human:david, at: 2026-11-10T00:00:00Z }
---

# What

This concept is the single source of truth for how PHOENIX documents itself. It
covers two things that are easy to conflate: the **knowledge base** in `okf/`
and the **in-code documentation** of the C/C++ sources. This file states the rules
and how to satisfy them in this repository.

# How

## Knowledge base

`okf/` is an [Open Knowledge Format](https://okf.md/spec/) v0.2 bundle.

- One concept per markdown file, YAML frontmatter, `type` mandatory.
- Reserved filenames: `index.md` (directory listing, no frontmatter except in
  the bundle root) and `log.md` (dated entries, `## YYYY-MM-DD`, newest first).
- Cross-links are bundle-absolute: `[the solver](/architecture/solver.md)`.
- Concepts describe the implementation as it is. Intent, roadmaps, and open
  questions belong in an issue, not in the knowledge base.
- 2,500 words is the ceiling for a concept; split instead of exceeding it.

### Body sections

| Section | Contents |
| --- | --- |
| `# What` | One paragraph: what the thing is and where it sits. |
| `# How` | How it works, naming real files, types, flags, and commands. |
| `# Why` | Only constraints that explain the design. No history, no decisions, no people. |
| `# Examples` | Copy-pasteable and verified against the current build. |
| `# Citations` | Required when the body repeats claims from outside the repository. |

`# What` and `# How` are mandatory; the rest are used when they apply.

### Type vocabulary

- `Architecture` — how a subsystem is built and how it composes with its neighbours.
- `Guide` — a task the reader performs: build, install, run, author a system file.
- `Reference` — an enumerated interface: flags, options, file formats, API surface.
- `Workflow` — a sequence of steps with a defined outcome.
- `Example` — how a shipped example is structured and what it demonstrates.
- `Benchmark` — measurement procedure, harness, and how to read its output.
- `Convention` — a rule the project imposes on itself.

## C/C++ documentation

Doxygen, in the shapes below.

### File block

Every `.hpp`, `.h`, `.cpp`, `.cu`, `.cuh` file starts with:

```cpp
/**
 * @file benchmark_export.cpp
 * @brief Writes benchmark metadata, kernel statistics, and roofline estimates.
 */
```

At most three further lines saying what the file owns, and only when the
filename does not already say it. No author, date, version, or history.

### Declarations

```cpp
/**
 * @brief Returns the subgrid that owns this cell.
 * Longer explanation, when the brief is not enough.
 * @param[in] row [int] Row index in full-grid coordinates.
 * @return [int] Subgrid index, or -1 when the cell is a halo.
 */
int subgridFor( int row ) const;
```

Every tag starts on its own line. A block is never written on one line.

### Tag order and meaning

Use this order consistently:

| Order | Tag | Carries |
| --- | --- | --- |
| 1 | `@brief` | What the declaration does |
| 2 | free text | The longer explanation, when needed |
| 3 | `@tparam` | One line per template parameter |
| 4 | `@param` | One line per parameter; direction, type and meaning |
| 5 | `@throws` | One line per explicitly thrown exception type |
| 6 | `@return` | The returned value; omitted for `void`, constructors and destructors |
| 7 | `@note`, `@warning`, `@pre`, `@post`, `@see` | Caller-visible facts and obligations |

There is no `@par Implementation` tag. Text that used to live there becomes part
of the free-text explanation after `@brief`.

### Parameter completeness

Every parameter is documented, including defaulted parameters. A parameter line
carries the direction, the declared type in square brackets, and the meaning:

```cpp
 * @param[in] count [Type::uint32] Number of samples to write.
 * @param[in,out] error [std::string&] Receives the failure message.
```

`@param[in]` is the default for values and const references. Use `[out]` or
`[in,out]` when the function writes through the argument. A missing `@param`
must never happen.

### Machine-checked rules

`tools/doc_lint.py` enforces the tag rules on `.hpp`, `.h`, `.cpp`, `.cu`, `.cuh`, `.c`, `.cc`, `.mm`, `.m` and `.inl` files:

| Rule | Level | Checks |
| --- | --- | --- |
| `L109` | error | The word `TODO` inside any Doxygen block or `///<` comment |
| `L110` | error / warning | Every `@param` name exists in the signature (error); every named parameter has an `@param` (warning). Variadic and unnamed parameters are exempt; signatures that cannot be parsed confidently are skipped |
| `L111` | error / warning | `@return` on a function returning `void`, on a constructor or on a destructor (error); a value-returning function without `@return` (warning). `@copydoc` blocks and `= default`/`= delete` members are exempt |
| `L112` | warning | A function, class, struct, union or enum in `include/` without a Doxygen block. `= default`/`= delete` members, `friend` declarations, out-of-class definitions (`Class::member`, documented at the declaration) and `.inl` files are exempt |

### Variables

Data members, enumerators and namespace-scope variables use trailing `///<`
documentation on one line:

```cpp
int count = 0; ///< Number of samples written this step.
```

A leading block is not used for a variable. Local variables inside function
bodies are not documented.

### Classes, structs, enums, aliases and macros

These use the block form, even when the documentation is one sentence:

```cpp
/**
 * @brief Per-subgrid padded-cell origin for the generated helpers.
 * One instance holds two int32 per subgrid and is bound as `phx_env_origin`.
 */
class EnvelopeOrigin { ... };
```

### Placement

- `///<` is the only documentation form for variables.
- Declarations are documented in `include/`. A `.cpp` documents its own file,
  its file-local helpers, and nothing the header already says.
- A `.cpp`/`.cu` function that has a header declaration carries no Doxygen.
- Doxygen is never placed inside a function body.

### Forbidden

- Plain `//` and `/* */` comments, other than `// clang-format` directives.
- One-line Doxygen blocks such as `/** @brief ... */`.
- Multiple tags on one line.
- `@par Implementation`; use the free-text explanation after `@brief`.
- Banner comments (`// ---- section ----`).
- Restatements of the next statement or of the signature.
- Design narrative: "we decided", "originally", "per the plan", plan or
  decision identifiers, names of people, links to prose documents.
- Disabled code.

Prose that survives the ladder must fit on one rung, in one or two sentences. If
it cannot, either the code is carrying too much hidden state or the fact belongs
in `okf/` as architecture documentation.

# Why

Two documentation formats exist because they serve different readers: `okf/` is
for people and agents navigating the project, Doxygen is for people editing a
specific file. Keeping them separate prevents the manual and the code from
disagreeing, which is what happens when the same explanation lives in both.

The comment rules exist because comments that explain *why* the code was
written a certain way decay into misinformation once the code changes, while
they crowd out the *what* that a reader needs at the point of use. Structured
documentation survives refactoring; prose scattered through function bodies does
not.

# Citations

[1] [Open Knowledge Format specification](https://okf.md/spec/)
