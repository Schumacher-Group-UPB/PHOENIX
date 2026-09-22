#pragma once

#ifdef SFML_RENDER

/**
 * @file notifications.hpp
 * @brief Thread-safe queue of user-facing notifications and its renderer.
 */

#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace PHOENIX::Gui {

/**
 * @brief Severity of a notification.
 *
 * Info/Warning/Error render as toasts; Modal renders as a blocking message box.
 */
enum class NotificationLevel { Info, Warning, Error, Modal };

/** @brief One queued notification. */
struct GuiNotification {
    NotificationLevel level;        ///< severity; Modal blocks until dismissed.
    std::string      title;         ///< short title.
    std::string      message;       ///< body text.
    double           created = 0.0; ///< ImGui::GetTime() at first display (set by the renderer)
};

/**
 * @brief Thread-safe queue of user-facing notifications. Pushes are safe from any thread
 * (e.g. a solver-thread signal); the GUI drains it once per frame and renders
 * Info/Warning/Error as toasts and Modal as a message box.
 */
class NotificationCenter {
   public:
    /** @brief Queue a notification; safe to call from any thread. */
    void push( NotificationLevel level, std::string title, std::string message );

    /** @brief Remove and return all pending notifications. */
    std::vector<GuiNotification> drain();

   private:
    mutable std::mutex          mtx_;     ///< guards pending_.
    std::deque<GuiNotification> pending_; ///< queued notifications awaiting drain().
};

/**
 * @brief Render the drained notification queue: top-right toasts (auto-dismiss, click to
 * close) and a blocking message box for Modal-level entries. Call once per frame,
 * after the other windows so toasts draw on top.
 */
void renderNotifications( NotificationCenter& center );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
