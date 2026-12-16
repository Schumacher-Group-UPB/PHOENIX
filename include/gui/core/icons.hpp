#pragma once

/**
 * @file icons.hpp
 * @brief FontAwesome 6 (solid) glyphs used by the GUI, embedded at configure time.
 *
 * Each macro is the raw UTF-8 byte sequence of the glyph's Private-Use-Area
 * codepoint rather than a "\uXXXX" escape, which is not portable across MSVC
 * source charsets; the codepoint is in the trailing doc for lookup.
 *
 * The whole FA6 solid font is linked in and merged into the UI font, so a new icon
 * only needs its codepoint added here as a macro. The ICON_* macros are the legacy flat names;
 * new code uses the semantic `Icon::k*` table at the end of the file.
 */

/**
 * @brief U+F5FD layer-group
 */
#define ICON_LAYER_GROUP   "\xEF\x97\xBD"
/**
 * @brief U+F1C0 database
 */
#define ICON_DATABASE      "\xEF\x87\x80"
/**
 * @brief U+E473 chart-simple (scale)
 */
#define ICON_CHART_SIMPLE  "\xEE\x91\xB3"
/**
 * @brief U+F06E eye (view)
 */
#define ICON_EYE           "\xEF\x81\xAE"
/**
 * @brief U+F070 eye-slash (hide)
 */
#define ICON_EYE_SLASH     "\xEF\x81\xB0"
/**
 * @brief U+F1DE sliders (interaction)
 */
#define ICON_SLIDERS       "\xEF\x87\x9E"
/**
 * @brief U+F125 crop (history region)
 */
#define ICON_CROP          "\xEF\x84\xA5"
/**
 * @brief U+E4E2 circle-nodes (track)
 */
#define ICON_NODES         "\xEE\x93\xA2"
/**
 * @brief U+F542 diagram-project (topology)
 */
#define ICON_PROJECT       "\xEF\x95\x82"
/**
 * @brief U+F019 download (export)
 */
#define ICON_DOWNLOAD      "\xEF\x80\x99"

/**
 * @brief U+F0C7 floppy-disk (save)
 */
#define ICON_FLOPPY        "\xEF\x83\x87"
/**
 * @brief U+F2EA rotate-left (reset view)
 */
#define ICON_ROTATE_LEFT   "\xEF\x8B\xAA"
/**
 * @brief U+F2DC snowflake (freeze)
 */
#define ICON_SNOWFLAKE     "\xEF\x8B\x9C"
/**
 * @brief U+F0C1 link (link view)
 */
#define ICON_LINK          "\xEF\x83\x81"
/**
 * @brief U+F5CB vector-square (pick region)
 */
#define ICON_VECTOR_SQUARE "\xEF\x97\x8B"
/**
 * @brief U+F05B crosshairs (point)
 */
#define ICON_CROSSHAIRS    "\xEF\x81\x9B"
#define ICON_ZONES         "\xEF\x89\x87"
/**
 * @brief U+F201 chart-line (line cut)
 */
#define ICON_CHART_LINE    "\xEF\x88\x81"
/**
 * @brief U+F03E image (2D view)
 */
#define ICON_IMAGE         "\xEF\x80\xBE"
/**
 * @brief U+F00A table-cells (matrix)
 */
#define ICON_TABLE_CELLS   "\xEF\x80\x8A"
/**
 * @brief U+F013 gear (settings)
 */
#define ICON_GEAR          "\xEF\x80\x93"
/**
 * @brief U+F065 expand (fullscreen)
 */
#define ICON_EXPAND        "\xEF\x81\xA5"
/**
 * @brief U+F0C8 square
 */
#define ICON_SQUARE        "\xEF\x83\x88"
/**
 * @brief U+F3C5 location-dot
 */
#define ICON_LOCATION_DOT  "\xEF\x8F\x85"
/**
 * @brief U+F00D xmark (close/collapse)
 */
#define ICON_XMARK         "\xEF\x80\x8D"
/**
 * @brief U+F078 chevron-down
 */
#define ICON_CHEVRON_DOWN  "\xEF\x81\xB8"
/**
 * @brief U+F04B play (resume)
 */
#define ICON_PLAY          "\xEF\x81\x8B"
/**
 * @brief U+F04C pause (park)
 */
#define ICON_PAUSE         "\xEF\x81\x8C"
/**
 * @brief U+F05A circle-info
 */
#define ICON_CIRCLE_INFO   "\xEF\x81\x9A"
/**
 * @brief U+F071 triangle-exclamation (warning)
 */
#define ICON_TRIANGLE_EXCLAMATION "\xEF\x81\xB1"
/**
 * @brief U+F00C check
 */
#define ICON_CHECK         "\xEF\x80\x8C"
/**
 * @brief U+F111 circle (filled dot)
 */
#define ICON_CIRCLE        "\xEF\x84\x91"
/**
 * @brief U+F192 circle-dot (record)
 */
#define ICON_CIRCLE_DOT    "\xEF\x86\x92"

namespace PHOENIX::Gui::Icon {

/**
 * @brief Semantic icon table: one meaning per icon, so a rail tab, a section header, an editor type and an
 * action are recognisable by the same glyph everywhere. Each constant is the UTF-8 sequence of the
 * FontAwesome 6 solid glyph named in its trailing doc comment. Call sites use these names, not raw macros.
 */

/** @name Rail tabs
 *  @{ */
inline constexpr const char* kRun = "\xEF\x81\x8B"; ///< fa play
inline constexpr const char* kSystem = "\xEF\x97\x92"; ///< fa atom
inline constexpr const char* kGrid = "\xEF\xA1\x8C"; ///< fa border-all
inline constexpr const char* kInitialState = "\xEF\x85\x80"; ///< fa bullseye
inline constexpr const char* kSources = "\xEF\xA0\xBE"; ///< fa wave-square
inline constexpr const char* kTimeSolver = "\xEF\x8B\xB2"; ///< fa stopwatch
inline constexpr const char* kOutput = "\xEF\x95\xAE"; ///< fa file-export
inline constexpr const char* kHardware = "\xEF\x8B\x9B"; ///< fa microchip
inline constexpr const char* kAnalysis = "\xEE\x94\xA2"; ///< fa magnifying-glass-chart
inline constexpr const char* kData = "\xEF\x87\x80"; ///< fa database
inline constexpr const char* kDeveloper = "\xEF\x86\x88"; ///< fa bug
/** @} */

/** @name Section and group icons
 *  @{ */
inline constexpr const char* kLaunch = "\xEF\x84\xB5"; ///< fa rocket
inline constexpr const char* kProgress = "\xEF\x98\xA4"; ///< fa gauge
inline constexpr const char* kSpeed = "\xEF\x98\xA5"; ///< fa gauge-high
inline constexpr const char* kStatistics = "\xEE\x91\xB3"; ///< fa chart-simple
inline constexpr const char* kPhysical = "\xEF\x83\x83"; ///< fa flask
inline constexpr const char* kRates = "\xEF\x80\x97"; ///< fa clock
inline constexpr const char* kInteractions = "\xEE\x92\xBD"; ///< fa arrows-to-circle
inline constexpr const char* kMasses = "\xEF\x97\x8D"; ///< fa weight-hanging
inline constexpr const char* kPolarisation = "\xEE\x92\xBC"; ///< fa arrows-split-up-and-left
inline constexpr const char* kBoundaries = "\xEF\x97\x8B"; ///< fa vector-square
inline constexpr const char* kZones = "\xEF\x89\x87"; ///< fa object-group
inline constexpr const char* kGenerate = "\xEE\x8B\x8A"; ///< fa wand-magic-sparkles
inline constexpr const char* kRestart = "\xEF\x8B\xB9"; ///< fa rotate-right
inline constexpr const char* kNoise = "\xEF\x94\xA2"; ///< fa dice
inline constexpr const char* kEnvelope = "\xEF\x95\x9B"; ///< fa bezier-curve
inline constexpr const char* kPump = "\xEF\x83\xA7"; ///< fa bolt
inline constexpr const char* kPotential = "\xEF\x9B\xBC"; ///< fa mountain
inline constexpr const char* kShape = "\xEF\x98\x9F"; ///< fa shapes
inline constexpr const char* kPlacement = "\xEF\x98\x81"; ///< fa location-crosshairs
inline constexpr const char* kMovement = "\xEF\x81\x87"; ///< fa arrows-up-down-left-right
inline constexpr const char* kTemporal = "\xEF\x80\x97"; ///< fa clock
inline constexpr const char* kDuration = "\xEF\x89\x92"; ///< fa hourglass-half
inline constexpr const char* kSolver = "\xEF\x82\x85"; ///< fa gears
inline constexpr const char* kChannels = "\xEF\x80\x8B"; ///< fa table-list
inline constexpr const char* kPresets = "\xEF\x83\x87"; ///< fa floppy-disk
inline constexpr const char* kMore = "\xEF\x85\x81"; ///< fa ellipsis
inline constexpr const char* kList = "\xEF\x80\xBA"; ///< fa list
inline constexpr const char* kRuns = "\xEF\x87\x9A"; ///< fa clock-rotate-left
inline constexpr const char* kArchive = "\xEF\x86\x87"; ///< fa box-archive
inline constexpr const char* kTools = "\xEF\x9F\x99"; ///< fa screwdriver-wrench
inline constexpr const char* kView = "\xEF\x81\xAE"; ///< fa eye
inline constexpr const char* kSource = "\xEF\x87\x80"; ///< fa database
inline constexpr const char* kScale = "\xEF\x94\xBF"; ///< fa palette
inline constexpr const char* kExport = "\xEF\x95\xAE"; ///< fa file-export
/** @} */

/** @name Editor types
 *  @{ */
inline constexpr const char* kMatrix = "\xEF\x80\x8A"; ///< fa table-cells
inline constexpr const char* kTimeEvolution = "\xEF\x88\x81"; ///< fa chart-line
inline constexpr const char* kSpectrum = "\xEE\x83\xA3"; ///< fa chart-column
inline constexpr const char* kKymograph = "\xEF\x95\x90"; ///< fa bars-staggered
inline constexpr const char* kTopology = "\xEE\x93\xA2"; ///< fa circle-nodes
inline constexpr const char* kObservables = "\xEF\x87\xAC"; ///< fa calculator
inline constexpr const char* kMode = "\xEF\x97\xBD"; ///< fa layer-group
inline constexpr const char* kMonitor = "\xEF\x98\xA5"; ///< fa gauge-high
inline constexpr const char* kRunReport = "\xEF\x85\x9C"; ///< fa file-lines
inline constexpr const char* kTimeline = "\xEE\x8A\x9C"; ///< fa timeline
inline constexpr const char* kHistory = "\xEF\x87\x9A"; ///< fa clock-rotate-left
inline constexpr const char* kSnapshotCompare = "\xEE\x84\xBA"; ///< fa code-compare
inline constexpr const char* kSnapshots = "\xEF\x8C\xB2"; ///< fa camera
inline constexpr const char* kBenchmark = "\xEF\x98\xA4"; ///< fa gauge
inline constexpr const char* kRunstring = "\xEF\x84\xA0"; ///< fa terminal
inline constexpr const char* kEnvelopeView = "\xEF\x80\xBE"; ///< fa image
inline constexpr const char* kEnvelopeViewport = "\xEF\x95\x9B"; ///< fa bezier-curve
inline constexpr const char* kParameters = "\xEF\x87\x9E"; ///< fa sliders
inline constexpr const char* kDtSchedule = "\xEF\x8B\xB2"; ///< fa stopwatch
inline constexpr const char* kShortcuts = "\xEF\x84\x9C"; ///< fa keyboard
/** @} */

/** @name Actions and states
 *  @{ */
inline constexpr const char* kAdd = "\xEF\x81\xA7"; ///< fa plus
inline constexpr const char* kRemove = "\xEF\x81\xA8"; ///< fa minus
inline constexpr const char* kDuplicate = "\xEF\x83\x85"; ///< fa copy
inline constexpr const char* kRename = "\xEF\x8C\x84"; ///< fa pen
inline constexpr const char* kDelete = "\xEF\x87\xB8"; ///< fa trash
inline constexpr const char* kSettings = "\xEF\x80\x93"; ///< fa gear
inline constexpr const char* kPopOut = "\xEF\x8D\x9D"; ///< fa up-right-from-square
inline constexpr const char* kClose = "\xEF\x80\x8D"; ///< fa xmark
inline constexpr const char* kSave = "\xEF\x83\x87"; ///< fa floppy-disk
inline constexpr const char* kOpen = "\xEF\x84\x95"; ///< fa folder-open
inline constexpr const char* kImport = "\xEF\x95\xAF"; ///< fa file-import
inline constexpr const char* kApply = "\xEF\x80\x8C"; ///< fa check
inline constexpr const char* kDiscard = "\xEF\x8B\xAA"; ///< fa rotate-left
inline constexpr const char* kValidate = "\xEF\x81\x9D"; ///< fa circle-check
inline constexpr const char* kLock = "\xEF\x80\xA3"; ///< fa lock
inline constexpr const char* kDisabled = "\xEF\x81\x9E"; ///< fa ban
inline constexpr const char* kLink = "\xEF\x83\x81"; ///< fa link
inline constexpr const char* kUnlink = "\xEF\x84\xA7"; ///< fa link-slash
inline constexpr const char* kInfo = "\xEF\x81\x9A"; ///< fa circle-info
inline constexpr const char* kWarning = "\xEF\x81\xB1"; ///< fa triangle-exclamation
inline constexpr const char* kSuccess = "\xEF\x81\x9D"; ///< fa circle-check
inline constexpr const char* kSearch = "\xEF\x80\x82"; ///< fa magnifying-glass
inline constexpr const char* kChevronRight = "\xEF\x81\x94"; ///< fa chevron-right
inline constexpr const char* kChevronDown = "\xEF\x81\xB8"; ///< fa chevron-down
inline constexpr const char* kDocs = "\xEF\x80\xAD"; ///< fa book
inline constexpr const char* kQuit = "\xEF\x80\x91"; ///< fa power-off
inline constexpr const char* kBrand = "\xEF\x81\xAD"; ///< fa fire
inline constexpr const char* kPlay = "\xEF\x81\x8B"; ///< fa play
inline constexpr const char* kPause = "\xEF\x81\x8C"; ///< fa pause
inline constexpr const char* kStop = "\xEF\x81\x8D"; ///< fa stop
inline constexpr const char* kClear = "\xEF\x84\xAD"; ///< fa eraser
inline constexpr const char* kTrackPoint = "\xEF\x8F\x85"; ///< fa location-dot
inline constexpr const char* kLineCut = "\xEF\x9C\x95"; ///< fa slash
inline constexpr const char* kLayout = "\xEF\x83\x9B"; ///< fa table-columns
/** @} */

}
