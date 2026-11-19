"""Self-test for the C/C++ rules L105 and L109-L112 of ``doc_lint``.

Run with ``python -m pytest tools/test_doc_lint.py``. Each case writes a small
source file into a temporary repository root and lints it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import doc_lint  # noqa: E402

FILE_BLOCK = "/**\n * @file x.hpp\n * @brief Fixture.\n */\n\n"


def lint(tmp_path: Path, body: str, rel: str = "include/x.hpp") -> list[doc_lint.Finding]:
    """Lints *body* as the file *rel* under a temporary root.

    Args:
        tmp_path: Temporary repository root.
        body: C++ text placed after a valid ``@file`` block.
        rel: Repo-relative path of the fixture.

    Returns:
        All findings of the file.
    """
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(FILE_BLOCK + body, encoding="utf-8")
    return doc_lint.lint_cpp_file(tmp_path, path)


def of(findings: list[doc_lint.Finding], code: str, level: str | None = None) -> list[doc_lint.Finding]:
    """Selects the findings of one rule, optionally of one level."""
    return [f for f in findings if f.code == code and (level is None or f.level == level)]


def doc(*tags: str) -> str:
    """Builds a multi-line Doxygen block from tag lines."""
    return "/**\n * @brief Does a thing.\n" + "".join(f" * {t}\n" for t in tags) + " */\n"


class TestL109:
    def test_todo_in_block(self, tmp_path):
        hits = of(lint(tmp_path, doc("@param[in] a [int] TODO") + "void f( int a );\n"), "L109")
        assert len(hits) == 1 and hits[0].level == "error"

    def test_todo_per_line_and_line_numbers(self, tmp_path):
        findings = lint(tmp_path, doc("@param[in] a [int] TODO", "@return [int] TODO") + "int f( int a );\n")
        assert [f.line for f in of(findings, "L109")] == [8, 9]

    def test_trailing_member_doc(self, tmp_path):
        assert len(of(lint(tmp_path, "int count = 0; ///< TODO\n"), "L109")) == 1

    def test_clean_and_lookalikes(self, tmp_path):
        body = doc("@param[in] a [int] The TODOS list and TODOLIST are not placeholders.") + 'void f( int a );\nconst char* s = "TODO";\n'
        assert of(lint(tmp_path, body), "L109") == []


class TestL110:
    def test_stale_and_misspelled_names(self, tmp_path):
        body = doc("@param[in] cnt [int] Misspelled.", "@param[in] gone [int] Removed.") + "void f( int count );\n"
        findings = lint(tmp_path, body)
        errors = of(findings, "L110", "error")
        assert sorted(e.message.split("'")[1] for e in errors) == ["cnt", "gone"]
        assert len(of(findings, "L110", "warning")) == 1

    def test_param_on_parameterless_function(self, tmp_path):
        assert len(of(lint(tmp_path, doc("@param[in] x [int] Stale.") + "void f();\n"), "L110", "error")) == 1

    def test_missing_param_is_a_warning(self, tmp_path):
        findings = lint(tmp_path, doc("@param[in] a [int] A.") + "void f( int a, int b );\n")
        assert of(findings, "L110", "error") == []
        warnings = of(findings, "L110", "warning")
        assert len(warnings) == 1 and "'b'" in warnings[0].message

    @pytest.mark.parametrize(
        "signature, names",
        [
            ("void f( int a, double b )", ["a", "b"]),
            ("template <typename T, int N = ( 1 > 2 )>\nvoid f( const T& value, T (&arr)[N] )", ["value", "arr"]),
            ("void f( int a = 3, const std::string& s = std::string( \"x,y\" ) )", ["a", "s"]),
            ("void f( void ( *callback )( int, int ), int tail )", ["callback", "tail"]),
            ("void f( std::function<void( int, int )> cb, std::map<int, std::vector<int>> m )", ["cb", "m"]),
            ("[[nodiscard]] int f( [[maybe_unused]] int a, float b[4] ) const noexcept", ["a", "b"]),
            ("void f( const std::vector<std::array<int, 3>>& rows,\n       unsigned long long\n           count,\n       int* ptr )", ["rows", "count", "ptr"]),
            ("PHOENIX_HOST_DEVICE inline void f( Type::uint32 n, int&& r )", ["n", "r"]),
            ("template <typename... Args>\nvoid f( int first, Args&&... rest )", ["first", "rest"]),
            ("auto f( int a ) -> std::vector<int>", ["a"]),
            ("bool operator()( int a, int b ) const", ["a", "b"]),
            ("Foo& operator<<( Foo& out, int v )", ["out", "v"]),
            ("virtual void f( int a ) = 0", ["a"]),
        ],
    )
    def test_tricky_signatures_match(self, tmp_path, signature, names):
        tags = [f"@param[in] {n} [T] Doc." for n in names]
        findings = lint(tmp_path, doc(*tags) + signature + ";\n")
        assert of(findings, "L110") == []

    @pytest.mark.parametrize(
        "signature",
        [
            "void f( void ( *callback )( int, int ), int tail )",
            "void f( std::function<void( int, int )> cb, int tail )",
            "template <typename T, int N = ( 1 > 2 )>\nvoid f( const T& value, int tail )",
            "void f( const std::vector<std::array<int, 3>>& rows, int tail )",
        ],
    )
    def test_tricky_signatures_flag_a_wrong_name(self, tmp_path, signature):
        findings = lint(tmp_path, doc("@param[in] wrong [int] Stale.", "@param[in] tail [int] Last.") + signature + ";\n")
        assert [e.message.split("'")[1] for e in of(findings, "L110", "error")] == ["wrong"]

    def test_unnamed_and_variadic_parameters_are_not_required(self, tmp_path):
        body = doc("@param[in] a [int] A.") + "void f( int a, unsigned, const std::string&, double* , ... );\n"
        assert of(lint(tmp_path, body), "L110") == []

    def test_macro_and_function_pointer_variable_are_skipped(self, tmp_path):
        body = doc("@param[in] anything [int] Not a function.") + "PHX_DECLARE( thing, 3 );\n"
        body += doc("@param[in] anything [int] Not a function.") + "void ( *handler )( int ) = nullptr;\n"
        body += doc("@param[in] anything [int] Not a function.") + "#define MACRO( a ) a\n"
        assert of(lint(tmp_path, body), "L110") == []

    def test_constructor_with_initializer_list_and_body(self, tmp_path):
        body = "class A {\n  public:\n" + doc("@param[in] x [int] X.", "@param[in] y [int] Y.") + (
            "    A( int x, int y ) : x_{ x }, y_( y ) {\n        run( x );\n    }\n"
            "  private:\n    int x_;\n    int y_;\n};\n"
        )
        assert of(lint(tmp_path, body), "L110") == []

    def test_definition_in_source_file_and_doc_between_template_and_function(self, tmp_path):
        body = "template <typename T>\n" + doc("@param[in] a [T] A.") + "void f( T a ) {\n    g( a );\n}\n"
        assert of(lint(tmp_path, body, "source/x.cpp"), "L110") == []
        bad = "template <typename T>\n" + doc("@param[in] b [T] Stale.") + "void f( T a ) {\n}\n"
        assert len(of(lint(tmp_path, bad, "source/y.cpp"), "L110", "error")) == 1

    def test_class_block_with_parameter_text_is_not_checked(self, tmp_path):
        body = doc("@param[in] ctor_arg [int] Mentioned on the class.") + "class A {\n    int x;\n};\n"
        assert of(lint(tmp_path, body), "L110") == []


class TestL111:
    def test_return_on_void(self, tmp_path):
        findings = lint(tmp_path, doc("@return [void] Nothing.") + "void f();\n")
        assert len(of(findings, "L111", "error")) == 1

    @pytest.mark.parametrize(
        "signature",
        [
            "static inline void f( int a )",
            "template <typename T>\nconstexpr void f( T a )",
            "PHOENIX_HOST_DEVICE void f( int a )",
            "auto f( int a ) -> void",
            "[[nodiscard]] void f( int a )",
        ],
    )
    def test_return_on_void_variants(self, tmp_path, signature):
        assert len(of(lint(tmp_path, doc("@returns Nothing.") + signature + ";\n"), "L111")) == 1

    def test_return_on_constructor_and_destructor(self, tmp_path):
        body = "class Foo {\n  public:\n" + doc("@return [Foo] A foo.") + "    explicit Foo( int a );\n"
        body += doc("@return [void] Nothing.") + "    ~Foo();\n};\n"
        body += doc("@return [Foo] A foo.") + "Foo::Foo( int a ) {\n}\n"
        assert len(of(lint(tmp_path, body, "source/x.cpp"), "L111")) == 3

    def test_return_on_value_returning_functions_is_fine(self, tmp_path):
        body = ""
        for signature in (
            "void* f()",
            "const void* f()",
            "auto f() -> int",
            "[[nodiscard]] int f()",
            "std::vector<void*> f()",
            "operator bool() const",
            "Foo make()",
        ):
            body += doc("@return [T] Something.") + signature + ";\n"
        assert of(lint(tmp_path, "class Foo {\n  public:\n" + body.replace("operator bool() const;\n", "operator bool() const;\n") + "};\n"), "L111") == []

    def test_void_without_return_tag_is_fine(self, tmp_path):
        assert of(lint(tmp_path, doc() + "void f();\n"), "L111") == []

    def test_missing_return_on_value_returning_function_is_a_warning(self, tmp_path):
        hits = of(lint(tmp_path, doc() + "int f();\n"), "L111")
        assert len(hits) == 1 and hits[0].level == "warning"

    @pytest.mark.parametrize(
        "body",
        [
            "void f();\n",
            "int f() = default;\n",
            "int f() = delete;\n",
        ],
    )
    def test_no_missing_return_warning_without_a_returned_value(self, tmp_path, body):
        assert of(lint(tmp_path, doc() + body), "L111") == []

    def test_no_missing_return_warning_on_constructor_and_destructor(self, tmp_path):
        body = "class Foo {\n  public:\n" + doc() + "    Foo();\n" + doc() + "    ~Foo();\n};\n"
        assert of(lint(tmp_path, body), "L111") == []

    def test_copydoc_and_return_present_are_not_flagged(self, tmp_path):
        body = "/** @copydoc other */\nint f();\n" + doc("@return [int] Value.") + "int g();\n"
        assert of(lint(tmp_path, body), "L111") == []


class TestL112:
    def test_undocumented_function_class_enum(self, tmp_path):
        body = "void f( int a );\nstruct S {\n};\nenum class E {\n    A,\n};\n"
        hits = of(lint(tmp_path, body), "L112")
        assert [h.level for h in hits] == ["warning"] * 3
        assert [h.line for h in hits] == [6, 7, 9]

    def test_undocumented_member_functions(self, tmp_path):
        body = doc() + "class C {\n  public:\n    C();\n    ~C();\n    int get() const;\n    C( const C& ) = delete;\n    C& operator=( C&& ) = default;\n};\n"
        assert [h.message.split("'")[1] for h in of(lint(tmp_path, body), "L112")] == ["C", "~C", "get"]

    def test_documented_declarations_are_clean(self, tmp_path):
        body = doc() + "void f();\n" + doc() + "struct S {\n    int a; ///< Member.\n};\n"
        body += "/// Brief.\n/// More.\nenum E {\n    A,\n};\n"
        body += "template <typename T>\n" + doc() + "T g( T v );\n"
        body += "void h(); ///< Trailing doc.\n"
        assert of(lint(tmp_path, body), "L112") == []

    def test_out_of_class_definitions_and_friends_are_clean(self, tmp_path):
        body = doc() + "class C {\n  public:\n" + doc() + "    int get() const;\n    friend void swap( C&, C& );\n};\n"
        body += "inline int C::get() const {\n    return 1;\n}\n"
        assert of(lint(tmp_path, body), "L112") == []

    def test_macros_forward_declarations_and_variables_are_clean(self, tmp_path):
        body = "class Fwd;\nPHX_REGISTER( thing );\nextern int counter;\nusing Alias = int;\nstatic const int kValue = compute( 3 );\n"
        assert of(lint(tmp_path, body), "L112") == []

    def test_scope_is_headers_under_include_only(self, tmp_path):
        assert of(lint(tmp_path, "void f();\n", "source/x.cpp"), "L112") == []
        assert of(lint(tmp_path, "void f();\n", "include/detail/x.inl"), "L112") == []

    def test_third_party_is_excluded(self, tmp_path):
        assert lint(tmp_path, "void f();\n", "include/core/half.hpp") == []


class TestInlFiles:
    def test_inl_is_scanned_and_out_of_class_definitions_are_not_flagged(self, tmp_path):
        header = tmp_path / "include" / "solver" / "thing.hpp"
        header.parent.mkdir(parents=True)
        header.write_text(
            FILE_BLOCK + doc("@param[in] a [int] A.") + "class Thing {\n  public:\n" + doc("@param[in] a [int] A.") + "    void set( int a );\n};\n",
            encoding="utf-8",
        )
        inl = tmp_path / "include" / "solver" / "detail" / "thing.inl"
        inl.parent.mkdir(parents=True)
        inl.write_text(FILE_BLOCK + "template <typename T>\nvoid Thing<T>::set( int a ) {\n    value = a;\n}\n\nvoid Thing::set( int a ) {\n}\n", encoding="utf-8")
        assert [f for f in doc_lint.lint_cpp_file(tmp_path, inl) if f.code.startswith("L1") and f.code != "L101"] == []
        assert inl.suffix in doc_lint.SOURCE_SUFFIXES

    def test_inl_todo_is_reported(self, tmp_path):
        findings = lint(tmp_path, "/**\n * @brief TODO\n */\nvoid f();\n", "include/detail/y.inl")
        assert len(of(findings, "L109")) == 1
