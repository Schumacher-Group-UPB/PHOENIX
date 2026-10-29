#pragma once

#ifdef SFML_RENDER

/**
 * @file history_index.hpp
 * @brief Lazy index over PHOENIX history-matrix files (.txt/.npy/.ash).
 */

#include <future>
#include <map>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "system/filehandler.hpp"

namespace PHOENIX {
class FileHandler;
}

namespace PHOENIX::Gui {

/** @brief One history-matrix frame discovered on disk. */
struct HistoryFrame {
    std::string key;         ///< e.g. "wavefunction_plus"
    double      t  = 0;      ///< simulation time from the file header / name
    int         Nc = 0, Nr = 0; ///< grid columns/rows from the file header
    double      Lx = 0, Ly = 0, dx = 0, dy = 0; ///< physical extent and spacing
    std::string path;        ///< full path to the history file
};

/**
 * @brief Lazy index over PHOENIX history-matrix files (the matrices/<batch>/ subfolder).
 * scan() reads only the header of every `.txt`/`.npy`/`.ash` file (cheap);
 * matrix data is loaded on demand via loadFrame(). Physical geometry is not in a
 * binary header, so it is supplied by the caller (the run's grid); a `.txt`
 * header carries its own. Kept independent of the viewer UI so the
 * diff/derivative/multi-frame work can reuse the same data layer.
 */
class HistoryIndex {
   public:
    /**
     * @brief Scan a directory for history matrices; clears previous contents.
     * @param dir  the `matrices/<batch>/` folder.
     * @param Lx,Ly,dx,dy  fallback geometry for binary frames (no header).
     * @return the number of frames found (0 when the dir is missing/empty).
     */
    int scan( const std::string& dir, double Lx = 0, double Ly = 0, double dx = 0, double dy = 0 );

    /** @brief All discovered frames, sorted by (key, t). */
    const std::vector<HistoryFrame>& frames() const { return frames_; }

    /** @brief Sorted unique matrix keys (e.g. "wavefunction_plus", "reservoir_plus"). */
    [[nodiscard]] std::vector<std::string> keys() const;

    /** @brief Number of frames stored under @p key. */
    int frameCount( const std::string& key ) const;

    /**
     * @brief Index into the key's frames (sorted by time).
     * @return nullptr on invalid index.
     */
    [[nodiscard]] const HistoryFrame* frameAt( const std::string& key, int index ) const;

    /**
     * @brief Load a frame's full complex data (Nc*Nr complex values: the real block
     * followed by the imaginary block).
     * @return false on read failure.
     */
    [[nodiscard]] bool loadFrame( const FileHandler& fh, const HistoryFrame& f, std::vector<Type::complex>& out ) const;

    /**
     * @brief Asynchronous equivalents: thin forwarders to FileHandler's read pool that
     * compute Nc*Nr from the frame (so the loader never re-parses the header)
     * and apply the kMaxFrameElements guard. requestFrame never blocks; the
     * returned shared future becomes ready when the read completes. Prefetched
     * paths already cached or in flight are ignored.
     */
    [[nodiscard]] std::shared_future<std::shared_ptr<const FileHandler::LoadResult>>
        requestFrame( const FileHandler& fh, const HistoryFrame& f ) const;

    /** @brief Queue asynchronous loads for several frames at once. */
    void prefetchFrames( const FileHandler& fh, const std::vector<const HistoryFrame*>& fs ) const;

   private:
    std::vector<HistoryFrame> frames_;                    ///< sorted by (key, t)
    std::map<std::string, size_t> key_offsets_;           ///< key -> first frame index
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER

