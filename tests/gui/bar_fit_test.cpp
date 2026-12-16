/**
 * @file bar_fit_test.cpp
 * @brief Pins the layout choice of the editor header and the top bar (gui/core/bar_fit.hpp): the order in which parts
 * shrink, and that a chosen layout fits whenever the narrowest one does.
 */

#include <cstdio>

#include "gui/core/bar_fit.hpp"

using namespace PHOENIX::Gui;

static int g_failures = 0;
static int g_checks   = 0;

#define CHECK( cond, msg )                                               \
    do {                                                                 \
        ++g_checks;                                                      \
        if ( !( cond ) ) {                                               \
            ++g_failures;                                                \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg ); \
        }                                                                \
    } while ( 0 )

/**
 * @brief Compares an editor header layout with the expected flags.
 * @param[in] f [const EditorHeaderFit&] Layout.
 * @param[in] name [bool] Expected chip_name.
 * @param[in] data [bool] Expected data_inline.
 * @param[in] labels [bool] Expected action_labels.
 * @param[in] menu [bool] Expected menu.
 * @return [bool] true when all flags match.
 */
static bool same( const EditorHeaderFit& f, bool name, bool data, bool labels, bool menu ) {
    return f.chip_name == name && f.data_inline == data && f.action_labels == labels && f.menu == menu;
}

/**
 * @brief Compares a top bar layout with the expected parts.
 * @param[in] f [const TopBarFit&] Layout.
 * @param[in] tabs [TabsFit] Expected tabs.
 * @param[in] state [bool] Expected state.
 * @param[in] labels [bool] Expected transport_labels.
 * @return [bool] true when all parts match.
 */
static bool same( const TopBarFit& f, TabsFit tabs, bool state, bool labels ) {
    return f.tabs == tabs && f.state == state && f.transport_labels == labels;
}

/**
 * @brief The editor header shrinks in order and never overflows while the narrowest layout fits.
 */
static void editorHeader() {
    std::printf( "-- unit: editor header --\n" );
    const EditorHeaderWidths w{ 110.f, 50.f, 300.f, 120.f, 40.f, 150.f, 72.f, 8.f };
    CHECK( same( fitEditorHeader( w, 696.f ), true, true, true, false ), "the exact width keeps everything" );
    CHECK( same( fitEditorHeader( w, 695.f ), true, true, false, false ), "action labels go first" );
    CHECK( same( fitEditorHeader( w, 615.f ), false, true, false, false ), "then the type name" );
    CHECK( same( fitEditorHeader( w, 555.f ), true, false, true, false ), "then the data slot wraps, which frees the labels" );
    CHECK( same( fitEditorHeader( w, 387.f ), true, false, false, false ), "the labels go again" );
    CHECK( same( fitEditorHeader( w, 307.f ), false, false, false, false ), "the name goes again" );
    CHECK( same( fitEditorHeader( w, 247.f ), true, false, false, true ), "then the menu, which frees the name" );
    CHECK( same( fitEditorHeader( w, 189.f ), false, false, false, true ), "the narrowest layout" );
    CHECK( same( fitEditorHeader( w, 0.f ), false, false, false, true ), "nothing fits: the narrowest layout" );

    const EditorHeaderWidths plain{ 110.f, 50.f, 0.f, 0.f, 0.f, 150.f, 72.f, 8.f };
    CHECK( same( fitEditorHeader( plain, 268.f ), true, true, true, false ), "no data slot: no gap is reserved for it" );

    bool fits = true;
    for ( float avail = 130.f; avail <= 800.f; avail += 1.f )
        fits = fits && editorHeaderWidth( w, fitEditorHeader( w, avail ) ) <= avail;
    CHECK( fits, "the chosen header fits at every width from the narrowest layout up" );
}

/**
 * @brief The top bar shrinks in order and never overflows while the narrowest layout fits.
 */
static void topBar() {
    std::printf( "-- unit: top bar --\n" );
    const TopBarWidths w{ 260.f, 200.f, 130.f, 140.f, 270.f, 120.f, 16.f };
    CHECK( same( fitTopBar( w, 686.f ), TabsFit::Full, true, true ), "the exact width keeps everything" );
    CHECK( same( fitTopBar( w, 685.f ), TabsFit::Full, false, true ), "the run state goes first" );
    CHECK( same( fitTopBar( w, 545.f ), TabsFit::Tight, false, true ), "then the tab padding" );
    CHECK( same( fitTopBar( w, 485.f ), TabsFit::Tight, false, false ), "then the transport labels" );
    CHECK( same( fitTopBar( w, 335.f ), TabsFit::List, false, false ), "then the tabs become a list" );
    CHECK( same( fitTopBar( w, 0.f ), TabsFit::List, false, false ), "nothing fits: the narrowest layout" );

    const TopBarWidths many{ 900.f, 700.f, 130.f, 140.f, 270.f, 120.f, 16.f };
    CHECK( same( fitTopBar( many, 600.f ), TabsFit::List, false, true ), "many workbenches: the list keeps the transport labels" );

    bool fits = true;
    for ( float avail = 266.f; avail <= 800.f; avail += 1.f ) {
        const TopBarFit f = fitTopBar( w, avail );
        fits              = fits && topBarTabsWidth( w, f ) + w.gap + topBarRightWidth( w, f ) <= avail;
    }
    CHECK( fits, "the chosen top bar fits at every width from the narrowest layout up" );
}

/**
 * @brief Runs every check.
 * @return [int] 0 when all checks pass.
 */
int main() {
    editorHeader();
    topBar();
    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
