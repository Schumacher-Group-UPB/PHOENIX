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

/**
 * @brief One history-matrix frame discovered on disk.
 */
struct HistoryFrame {
    std::string key;         ///< e.g. "wavefunction_plus"
    double      t  = 0;      ///< simulation time from the file header / name
    int         Nc = 0, Nr = 0; ///< grid columns/rows from the file header
    double      Lx = 0, Ly = 0, dx = 0, dy = 0; ///< physical extent and spacing
    std::string path;        ///< full path to the history file
};

/**
 * @brief Lazy index over PHOENIX history-matrix files (the matrices/<batch>/ folder).
 *
 * scan() reads only the header of each `.txt`/`.npy`/`.ash` file; matrix data is
 * loaded on demand. Physical geometry is not in a binary header, so the caller
 * supplies it; a `.txt` header carries its own. Independent of the viewer UI so
 * diff, derivative and multi-frame work can reuse the same data layer.
 */
class HistoryIndex {
   public:
    /**
     * @brief Indexes every matrix file in @p dir without reading its data.
     * Shape and complexity come from a cheap header probe, never from the data. A
     * text header also carries geometry and time; a binary file carries neither, so
     * the caller's grid geometry is used and the time is taken from the filename.
     * The key is the stem up to its last underscore, because keys contain underscores
     * themselves, and the suffix must parse as a complete number.
     * @param[in] dir [const std::string&] The `matrices/<batch>/` folder.
     * @param[in] Lx [double] Fallback geometry for binary frames, which have no header.
     * @param[in] Ly [double] Fallback geometry for binary frames, which have no header.
     * @param[in] dx [double] Fallback geometry for binary frames, which have no header.
     * @param[in] dy [double] Fallback geometry for binary frames, which have no header.
     * @return [int] The number of frames found, 0 when the directory is missing or empty.
     */
    int scan( const std::string& dir, double Lx = 0, double Ly = 0, double dx = 0, double dy = 0 );

    /**
     * @brief All discovered frames, sorted by (key, t).
     * @return [const std::vector<HistoryFrame>&] Frames of every key, sorted by key then time.
     */
    const std::vector<HistoryFrame>& frames() const { return frames_; }

    /**
     * @brief Lists the distinct matrix keys in map order.
     * @return [std::vector<std::string>] Distinct matrix keys, in map order.
     */
    [[nodiscard]] std::vector<std::string> keys() const;

    /**
     * @brief Number of consecutive frames recorded under @p key.
     * @param[in] key [const std::string&] Matrix key to count frames for.
     * @return [int] Frame count, 0 for an unknown key.
     */
    int frameCount( const std::string& key ) const;

    /**
     * @brief Returns the frame at @p index within @p key's run, or null when out of range.
     * @param[in] key [const std::string&] Matrix key.
     * @param[in] index [int] Zero-based frame index within the key's run.
     * @return [const HistoryFrame*] nullptr on invalid index.
     */
    [[nodiscard]] const HistoryFrame* frameAt( const std::string& key, int index ) const;

    /**
     * @brief Loads a frame's full complex data: Nc*Nr values, the real block followed
     * by the imaginary block.
     * @param[in] fh [const FileHandler&] File handler providing the read access.
     * @param[in] f [const HistoryFrame&] Frame to load.
     * @param[in,out] out [std::vector<Type::complex>&] Receives Nc*Nr complex values.
     * @return [bool] false when the element count is unusable or the read fails.
     */
    [[nodiscard]] bool loadFrame( const FileHandler& fh, const HistoryFrame& f, std::vector<Type::complex>& out ) const;

    /**
     * @brief The asynchronous equivalent: a forwarder to FileHandler's read pool.
     *
     * Computes Nc*Nr from the frame, so the loader never re-parses the header, and
     * applies the kMaxFrameElements guard. Never blocks: the returned shared future
     * becomes ready when the read completes. Paths already cached or in flight are
     * ignored.
     * @param[in] fh [const FileHandler&] File handler providing the read pool.
     * @param[in] f [const HistoryFrame&] Frame to load.
     * @return [std::shared_future<std::shared_ptr<const FileHandler::LoadResult>>] Future of the shared load result, resolved by the read pool.
     */
    [[nodiscard]] std::shared_future<std::shared_ptr<const FileHandler::LoadResult>>
        requestFrame( const FileHandler& fh, const HistoryFrame& f ) const;

    /**
     * @brief Queues reads for a list of frames in one call.
     * The element count is taken from the first frame, so a prefetch batch is assumed
     * to hold frames of one grid; the guard on that count also covers the whole batch.
     * @param[in] fh [const FileHandler&] File handler providing the read pool.
     * @param[in] fs [const std::vector<const HistoryFrame*>&] Frames to prefetch; null entries are not allowed.
     */
    void prefetchFrames( const FileHandler& fh, const std::vector<const HistoryFrame*>& fs ) const;

   private:
    std::vector<HistoryFrame> frames_;                    ///< sorted by (key, t)
    std::map<std::string, size_t> key_offsets_;           ///< key -> first frame index
};

}

#endif

