/**
 * @file notifications.cpp
 * @brief The notification queue and the per-frame toast and modal renderer.
 */

#ifdef SFML_RENDER

#include "gui/core/notifications.hpp"

#include <algorithm>
#include "imgui.h"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

void NotificationCenter::push( NotificationLevel level, std::string title, std::string message ) {
    std::lock_guard<std::mutex> lock( mtx_ );
    pending_.push_back( { level, std::move( title ), std::move( message ), 0.0 } );
}

std::vector<GuiNotification> NotificationCenter::drain() {
    std::lock_guard<std::mutex> lock( mtx_ );
    std::vector<GuiNotification> out;
    out.reserve( pending_.size() );
    while ( !pending_.empty() ) {
        out.push_back( std::move( pending_.front() ) );
        pending_.pop_front();
    }
    return out;
}

namespace {

constexpr float kToastLifetime = 6.0f; ///< Seconds a toast stays when it is not dismissed.

/**
 * @brief Accent colour of a toast by severity.
 * @param[in] level [NotificationLevel] Severity of the toast.
 * @return [ImVec4] Border and title colour.
 */
ImVec4 toastTint( NotificationLevel level ) {
    switch ( level ) {
        case NotificationLevel::Info:    return Theme::accent();
        case NotificationLevel::Warning: return Theme::warning();
        case NotificationLevel::Error:   return Theme::danger();
        default:                         return Theme::text();
    }
}

/**
 * @brief Draws one toast sized to its content, with its bottom-right corner at @p anchor.
 * @param[in] n [const GuiNotification&] Notification shown.
 * @param[in] index [std::size_t] Position in the stack, which keeps the ImGui window ids apart.
 * @param[in] anchor [ImVec2] Screen position of the toast's bottom-right corner.
 * @param[out] height [float&] Receives the window height, so the next toast stacks above it.
 * @return [bool] false once the user dismissed the toast.
 */
bool renderToast( const GuiNotification& n, std::size_t index, ImVec2 anchor, float& height ) {
    const ImVec4 tint = toastTint( n.level );
    ImGui::SetNextWindowPos( anchor, ImGuiCond_Always, ImVec2( 1.f, 1.f ) );
    ImGui::SetNextWindowBgAlpha( 0.92f );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowRounding, 6.f );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowBorderSize, 1.f );
    ImGui::PushStyleColor( ImGuiCol_Border, Theme::withAlpha( tint, 0.6f ) );

    bool        open = true;
    const std::string id = "##toast_" + std::to_string( index );
    if ( ImGui::Begin( id.c_str(), &open,
                       ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                           ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoDocking |
                           ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoScrollbar |
                           ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing ) ) {
        ImGui::PushTextWrapPos( ImGui::GetCursorPosX() + Layout::px( 340.f ) );
        ImGui::TextColored( tint, "%s", n.title.c_str() );
        ImGui::TextWrapped( "%s", n.message.c_str() );
        ImGui::PopTextWrapPos();
        if ( ghostButton( "Dismiss##toast" ) ) open = false;
        height = ImGui::GetWindowHeight();
    }
    ImGui::End();
    ImGui::PopStyleColor( 1 );
    ImGui::PopStyleVar( 2 );
    return open;
}

}

void renderNotifications( NotificationCenter& center ) {
    static std::vector<GuiNotification> toasts;
    static std::vector<GuiNotification> modals;

    const double now = ImGui::GetTime();

    for ( auto& n : center.drain() ) {
        n.created = now;
        center.last = n;
        if ( n.level == NotificationLevel::Modal ) modals.push_back( std::move( n ) );
        else if ( n.level != NotificationLevel::Info ) toasts.push_back( std::move( n ) );
    }

    toasts.erase( std::remove_if( toasts.begin(), toasts.end(),
                                  [&]( const GuiNotification& n ) { return now - n.created > kToastLifetime; } ),
                  toasts.end() );

    if ( !toasts.empty() ) {
        const ImGuiViewport* vp  = ImGui::GetMainViewport();
        const float          pad = Layout::px( 12.f );
        float                y   = vp->WorkPos.y + vp->WorkSize.y - pad;
        for ( std::size_t i = 0; i < toasts.size(); ++i ) {
            float height = 0.f;
            if ( !renderToast( toasts[i], i, ImVec2( vp->WorkPos.x + vp->WorkSize.x - pad, y ), height ) ) {
                toasts.erase( toasts.begin() + (std::ptrdiff_t)i );
                --i;
            } else {
                y -= height + Layout::px( 8.f );
            }
        }
    }

    if ( !modals.empty() ) {
        static std::string active_key;
        const std::string key = modals.front().title + "\x1f" + modals.front().message;
        if ( key != active_key ) {
            ImGui::OpenPopup( ( modals.front().title + "##notification_modal" ).c_str() );
            active_key = key;
        }
        const std::string id  = modals.front().title + "##notification_modal";
        const std::string msg = modals.front().message;
        if ( renderMessageBox( id.c_str(), msg.c_str(), "OK" ) ) {
            active_key.clear();
            modals.erase( modals.begin() );
        }
    }
}

}

#endif
