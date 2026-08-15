#pragma once

#ifdef SFML_RENDER

#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace PHOENIX::Gui {

enum class NotificationLevel { Info, Warning, Error, Modal };

struct GuiNotification {
    NotificationLevel level;
    std::string      title;
    std::string      message;
    double           created = 0.0; // ImGui::GetTime() at first display (set by the renderer)
};

// Thread-safe queue of user-facing notifications. Pushes are safe from any thread
// (e.g. a future solver-thread signal); the GUI drains it once per frame and
// renders Info/Warning/Error as toasts and Modal as a message box.
class NotificationCenter {
   public:
    void push( NotificationLevel level, std::string title, std::string message );
    std::vector<GuiNotification> drain();

   private:
    mutable std::mutex      mtx_;
    std::deque<GuiNotification> pending_;
};

// Render the drained notification queue: top-right toasts (auto-dismiss, click to
// close) and a blocking message box for Modal-level entries. Call once per frame,
// after the other windows so toasts draw on top.
void renderNotifications( NotificationCenter& center );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
