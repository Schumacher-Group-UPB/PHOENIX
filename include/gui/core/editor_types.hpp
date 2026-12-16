#pragma once

/**
 * @file editor_types.hpp
 * @brief The editor types behind the uniform editor header: icon, name, and "open or focus" action.
 */
#ifdef SFML_RENDER

#include <string>
#include <vector>

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Editor types, in the order of the type switcher popup.
 */
enum class EditorKind {
    Matrix, TimeEvolution, Spectrum, Kymograph, Topology, Observables, Mode, Monitor, RunReport, Timeline,
    History, SnapshotCompare, Benchmark, Runstring, Envelope, EnvelopeView, DtSchedule, Shortcuts,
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
 * @brief A queued request to open an editor, raised from inside a window's render and executed at the frame boundary.
 * Opening an editor adds to the panel vectors that the window table indexes while it renders, so it must never run
 * inside a window's render; the header and the menus queue it here and processEditorRequests() executes it.
 * Result panels queued by PanelManager::queueResult() are created by the same call.
 */
struct EditorRequest {
    EditorKind  kind;      ///< Type to open.
    std::string source_id; ///< ImGui id of the editor whose header or menu raised the request; empty for a menu.
    bool        replace;   ///< true: the new editor takes the dock node of the source and the source closes (type switcher); false: a further editor of the type.
};

/**
 * @brief The editor type of a window, from its ImGui id.
 * @param[in] title_id [const char*] Window id as passed to beginWindow().
 * @return [const EditorType*] The type, or nullptr for windows that are not editors (Properties, Parameters, dialogs).
 */
const EditorType* editorTypeOf( const char* title_id );

/**
 * @brief Queues opening an editor of a type; safe to call from inside a window's render.
 * @param[in,out] ctx [GuiContext&] GUI context whose request queue receives the request.
 * @param[in] kind [EditorKind] Type to open: a new matrix view or envelope editor, or the singleton window.
 * @param[in] source_id [const std::string&] ImGui id of the calling editor, or empty.
 * @param[in] replace [bool] true to replace the calling editor in place (see EditorRequest::replace).
 */
void requestEditor( GuiContext& ctx, EditorKind kind, const std::string& source_id = {}, bool replace = false );

/**
 * @brief Executes the queued editor requests. Call once per frame after the frame has begun and before the window table is built.
 * Also creates the queued result panels (PanelManager::flushResults()). A replace request opens the new editor in the
 * source's dock node (a singleton that is already open moves there) and then closes the source, but only when an
 * editor was actually opened: a request for an envelope editor that already exists only focuses it and leaves the
 * source open. A plain request opens or focuses the editor where it docks by default.
 * @param[in,out] ctx [GuiContext&] GUI context whose windows, panels and editors are used.
 */
void processEditorRequests( GuiContext& ctx );

}

#endif
