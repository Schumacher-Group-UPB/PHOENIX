#pragma once

/**
 * @file editor_types.hpp
 * @brief The editor types behind the uniform editor header: icon, name, and "open or focus" action.
 */
#ifdef SFML_RENDER

#include <vector>

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Editor types, in the order of the type switcher popup.
 */
enum class EditorKind {
    Matrix, TimeEvolution, Spectrum, Kymograph, Topology, Observables, Mode, Monitor, RunReport, Timeline,
    History, SnapshotCompare, Benchmark, Runstring, Envelope, DtSchedule, Shortcuts,
};

/**
 * @brief Display data of one editor type.
 */
struct EditorType {
    EditorKind  kind; ///< The type.
    const char* icon; ///< Semantic icon (Icon::).
    const char* name; ///< Name shown on the type chip and in the switcher.
};

/**
 * @brief All editor types in switcher order.
 * @return [const std::vector<EditorType>&] The table.
 */
const std::vector<EditorType>& editorTypes();

/**
 * @brief The editor type of a window, from its ImGui id.
 * @param[in] title_id [const char*] Window id as passed to beginWindow().
 * @return [const EditorType*] The type, or nullptr for windows that are not editors (Properties, Parameters, dialogs).
 */
const EditorType* editorTypeOf( const char* title_id );

/**
 * @brief Opens (or focuses) an editor of a type: a new matrix view or envelope editor, or the singleton window.
 * @param[in,out] ctx [GuiContext&] GUI context whose windows, panels and editors are used.
 * @param[in] kind [EditorKind] Type to open.
 * @param[in] new_instance [bool] true from the header split button: matrix views and envelope editors always get a
 *        new instance; singleton editors are focused.
 */
void openEditorType( GuiContext& ctx, EditorKind kind, bool new_instance = false );

}

#endif
