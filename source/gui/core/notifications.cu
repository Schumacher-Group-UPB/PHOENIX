#ifdef SFML_RENDER

#include "gui/core/notifications.hpp"

#include <algorithm>
#include "imgui.h"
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

void renderNotifications( NotificationCenter& center ) {
    static constexpr float kToastLifetime = 6.0f;
    static constexpr float kToastWidth    = 360.0f;

    // Active toasts persist across frames until they expire or are dismissed.
    static std::vector<GuiNotification> toasts;
    static std::vector<GuiNotification> modals;

    const double now = ImGui::GetTime();

    // Fold freshly drained items into the active sets.
    for ( auto& n : center.drain() ) {
        n.created = now;
        if ( n.level == NotificationLevel::Modal ) modals.push_back( std::move( n ) );
        else                                     toasts.push_back( std::move( n ) );
    }

    // Expire timed-out toasts.
    toasts.erase( std::remove_if( toasts.begin(), toasts.end(),
                                  [&]( const GuiNotification& n ) { return now - n.created > kToastLifetime; } ),
                  toasts.end() );

    // ---- Toast stack (top-right, on top of everything) ----
    if ( !toasts.empty() ) {
        const ImGuiViewport* vp  = ImGui::GetMainViewport();
        const float          pad = 12.0f;
        float                y   = vp->WorkPos.y + pad;
        for ( size_t i = 0; i < toasts.size(); ++i ) {
            const auto& n = toasts[i];
            ImGui::SetNextWindowPos( ImVec2( vp->WorkPos.x + vp->WorkSize.x - pad, y ),
                                     ImGuiCond_Always, ImVec2( 1.f, 0.f ) );
            ImGui::SetNextWindowContentSize( ImVec2( kToastWidth, 0 ) );
            ImGui::SetNextWindowBgAlpha( 0.92f );

            ImVec4 tint;
            switch ( n.level ) {
                case NotificationLevel::Info:    tint = ImVec4( 0.35f, 0.55f, 0.95f, 1.f ); break;
                case NotificationLevel::Warning: tint = ImVec4( 0.95f, 0.60f, 0.20f, 1.f ); break;
                case NotificationLevel::Error:   tint = ImVec4( 0.90f, 0.35f, 0.35f, 1.f ); break;
                default:                         tint = ImVec4( 1.f, 1.f, 1.f, 1.f );       break;
            }

            const std::string id = "##toast_" + std::to_string( i );
            ImGui::PushStyleVar( ImGuiStyleVar_WindowRounding, 6.f );
            ImGui::PushStyleVar( ImGuiStyleVar_WindowBorderSize, 1.f );
            ImGui::PushStyleColor( ImGuiCol_Border, ImVec4( tint.x, tint.y, tint.z, 0.6f ) );
            bool open = true;
            float h = 0.f;
            if ( ImGui::Begin( id.c_str(), &open,
                               ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                               ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoTitleBar |
                               ImGuiWindowFlags_NoDocking ) ) {
                ImGui::TextColored( tint, "%s", n.title.c_str() );
                ImGui::TextWrapped( "%s", n.message.c_str() );
                if ( ImGui::SmallButton( "Dismiss##toast" ) ) open = false;
                h = ImGui::GetWindowHeight();
            }
            ImGui::End();
            ImGui::PopStyleColor( 1 );
            ImGui::PopStyleVar( 2 );

            if ( !open ) {
                toasts.erase( toasts.begin() + i );
                --i;
            } else {
                y += h + 8.0f;
            }
        }
    }

    // ---- Modal queue (one at a time, requires explicit OK) ----
    if ( !modals.empty() ) {
        static std::string active_key; // opens the popup once per distinct notification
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

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
