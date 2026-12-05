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
 * Warning/Error render as toasts, Info goes to the status bar only; Modal renders as a blocking message box.
 */
enum class NotificationLevel { Info, Warning, Error, Modal };

/**
 * @brief One queued notification.
 */
struct GuiNotification {
    NotificationLevel level;        ///< severity; Modal blocks until dismissed.
    std::string      title;         ///< short title.
    std::string      message;       ///< body text.
    double           created = 0.0; ///< ImGui::GetTime() at first display (set by the renderer)
};

/**
 * @brief Thread-safe queue of user-facing notifications, safe to push from any
 * thread, e.g. a solver-thread signal.
 *
 * The GUI drains it once per frame and renders Warning and Error as toasts, Info in the status
 * bar and Modal as a message box.
 */
class NotificationCenter {
   public:
    /**
     * @brief Queue a notification; safe to call from any thread.
     * @param[in] level [NotificationLevel] Severity, which selects the toast or modal presentation.
     * @param[in] title [std::string] Short heading.
     * @param[in] message [std::string] Body text.
     */
    void push( NotificationLevel level, std::string title, std::string message );

    /**
     * @brief Moves every queued notification into the caller's vector.
     * @return [std::vector<GuiNotification>] The drained notifications, oldest first; the queue is left empty.
     */
    std::vector<GuiNotification> drain();

    GuiNotification last; ///< The most recent notification of any level, set by renderNotifications() on the main thread; the status bar shows it.

   private:
    mutable std::mutex          mtx_;     ///< guards pending_.
    std::deque<GuiNotification> pending_; ///< queued notifications awaiting drain().
};

/**
 * @brief Render the drained notification queue.
 *
 * Top-right toasts auto-dismiss and close on click; Modal entries show a blocking
 * message box.
 * The live toasts and modals are function-local statics so they survive between
 * frames until they expire or are dismissed. A modal popup is opened only when
 * the front notification differs from the one currently shown, which keeps
 * ImGui from reopening it every frame.
 * @param[in,out] center [NotificationCenter&] Queue drained and displayed.
 * @note Call once per frame, after the other windows, so toasts draw on top.
 */
void renderNotifications( NotificationCenter& center );

}

#endif
