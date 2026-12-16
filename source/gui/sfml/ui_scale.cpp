/**
 * @file ui_scale.cpp
 * @brief Platform query of the inputs of the automatic UI scale.
 */

#ifdef SFML_RENDER

#include "gui/core/ui_scale.hpp"

#include <cstdlib>
#include <SFML/Window/VideoMode.hpp>

#ifdef _WIN32
#include <windows.h>
#endif

namespace PHOENIX::Gui {

namespace {

/**
 * @brief The value of an environment variable.
 * @param[in] name [const char*] Variable name.
 * @return [std::string] Its value, or an empty string when unset.
 */
std::string envValue( const char* name ) {
    const char* v = std::getenv( name );
    return v ? std::string( v ) : std::string();
}

#ifdef _WIN32
/**
 * @brief Makes the process per-monitor DPI aware once, exactly as SFML does when it creates its first window.
 * Until then Windows reports every DPI as 96 to the process. SFML's own later call then fails with
 * E_ACCESSDENIED, which it treats as success. Without Shcore.dll (before Windows 8.1) nothing happens.
 */
void ensurePerMonitorDpiAware() {
    static const bool done = [] {
        using SetAwarenessFn = HRESULT( WINAPI* )( int );
        if ( HMODULE shcore = ::LoadLibraryW( L"Shcore.dll" ) ) {
            if ( const auto set = reinterpret_cast<SetAwarenessFn>(
                     reinterpret_cast<void*>( ::GetProcAddress( shcore, "SetProcessDpiAwareness" ) ) ) )
                (void)set( 2 );
            ::FreeLibrary( shcore );
        }
        return true;
    }();
    (void)done;
}

/**
 * @brief The DPI of the monitor showing a window.
 * GetDpiForWindow (Windows 10 1607+) is looked up at run time, so older systems fall back to the
 * system DPI of the screen device context, which is also what a null window gives (the primary monitor's).
 * @param[in] hwnd [HWND] Window; may be null.
 * @return [double] The DPI, or 0 when it cannot be determined.
 */
double windowDpi( HWND hwnd ) {
    using GetDpiForWindowFn = UINT( WINAPI* )( HWND );
    static const auto get_dpi = reinterpret_cast<GetDpiForWindowFn>(
        reinterpret_cast<void*>( ::GetProcAddress( ::GetModuleHandleW( L"user32.dll" ), "GetDpiForWindow" ) ) );
    if ( hwnd && get_dpi )
        if ( const UINT dpi = get_dpi( hwnd ) ) return (double)dpi;
    HDC screen = ::GetDC( nullptr );
    if ( !screen ) return 0.0;
    const int dpi = ::GetDeviceCaps( screen, LOGPIXELSY );
    ::ReleaseDC( nullptr, screen );
    return dpi > 0 ? (double)dpi : 0.0;
}
#endif

}

UiScaleEnv queryUiScaleEnv( sf::WindowHandle window ) {
    UiScaleEnv env;
#ifdef _WIN32
    ensurePerMonitorDpiAware();
    env.dpi = windowDpi( static_cast<HWND>( window ) );
#else
    (void)window;
#endif
    env.gdk_scale = envValue( "GDK_SCALE" );
    env.qt_scale  = envValue( "QT_SCALE_FACTOR" );
    if ( env.dpi <= 0.0 ) env.desktop_height = sf::VideoMode::getDesktopMode().size.y;
    return env;
}

}

#endif
