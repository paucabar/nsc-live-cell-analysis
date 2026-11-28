#@ String labels_dir
#@ String raw_dir
#@ String out_dir
#@ String movies
#@ String dists
#@ Double (value=707.0) min_area_um2
#@ Double (value=5.659) raw_pixel_um
#@ Integer (value=8) tail_frames
#@ Integer (value=5) max_merges
#@ Double (value=0.0) merge_dist
"""Visual QC of TrackMate track merging (neurosphere fusion): RGB overlay movies for animated GIFs.

For every movie x linking distance: rerun TrackMate on the label time-lapse with the same settings as
trackmate_labels_merging.py (label-image detector, AREA >= min_area_um2 spot filter, LAP tracker with merging,
gap closing over 1 frame, no splitting), display the result on the NATIVE phase movie (positions are in um, so
the overlay registers although the labels were made on upsampled frames), and capture it with TrackMate's
"Capture overlay" action.

Display: objects drawn as filled contours coloured by the NUMBER_MERGES feature of their track (Turbo colormap,
fixed 0..max_merges for all movies; spots without a track in grey); only the backward track tail of the last
tail_frames frames is drawn. Note that NUMBER_MERGES counts every merge event, including those rejected later
by the area-conservation check in 09_tracking_summary.py, and colours the whole track (also before the merge).

The phase movie gets a fixed display range per movie (0.35 % saturated, from the histogram of the WHOLE stack),
so contrast does not depend on ImageJ's per-session auto-contrast.

Needs a display: run Fiji WITHOUT --headless (image windows open and close while it runs). Pass every parameter:
in GUI mode a missing one opens a blocking input form instead of taking its default.
  fiji-windows-x64.exe --run trackmate_merge_gif.py "labels_dir='...',raw_dir='...',out_dir='...',movies='a,b',dists='120,180',min_area_um2=707.0,raw_pixel_um=5.659,tail_frames=8,max_merges=5,merge_dist=0.0"
Writes <out_dir>/<movie>_d<dist>_rgb.tif and exits Fiji. Convert to GIF with
neurospheres_density/scripts/11_rgb_to_gif.py: ImageJ's own 8-bit colour conversion spends most of the 256 GIF
colours on the overlay and leaves ~20 grey levels for the phase image (grainy background).
"""
import os
import time
from java.awt import Color, Font
from java.lang import System
from ij import IJ
from ij.plugin import ContrastEnhancer
from ij.process import StackStatistics
from fiji.plugin.trackmate import Model, Settings, TrackMate, Logger, SelectionModel
from fiji.plugin.trackmate.features import FeatureFilter
from fiji.plugin.trackmate.detection import LabelImageDetectorFactory
from fiji.plugin.trackmate.tracking.jaqaman import SparseLAPTrackerFactory
from fiji.plugin.trackmate.features.track import TrackBranchingAnalyzer
from fiji.plugin.trackmate.gui.displaysettings import DisplaySettings, Colormap
from fiji.plugin.trackmate.gui.displaysettings.DisplaySettings import TrackMateObject, TrackDisplayMode
from fiji.plugin.trackmate.visualization.hyperstack import HyperStackDisplayer
from fiji.plugin.trackmate.action import CaptureOverlayAction


def track(label_path, max_dist):
    """Same detection/tracking settings as trackmate_labels_merging.py (area_penalty = 0)."""
    imp = IJ.openImage(label_path)
    if imp.getNFrames() == 1 and imp.getNSlices() > 1:
        imp.setDimensions(1, 1, imp.getNSlices())
    model = Model()
    model.setLogger(Logger.VOID_LOGGER)
    settings = Settings(imp)
    settings.detectorFactory = LabelImageDetectorFactory()
    settings.detectorSettings = {'TARGET_CHANNEL': 1, 'SIMPLIFY_CONTOURS': False}
    settings.addSpotFilter(FeatureFilter('AREA', min_area_um2, True))
    settings.trackerFactory = SparseLAPTrackerFactory()
    ts = settings.trackerFactory.getDefaultSettings()
    ts['LINKING_MAX_DISTANCE'] = max_dist
    ts['ALLOW_GAP_CLOSING'] = True
    ts['GAP_CLOSING_MAX_DISTANCE'] = max_dist
    ts['MAX_FRAME_GAP'] = 1
    ts['ALLOW_TRACK_MERGING'] = True
    ts['MERGING_MAX_DISTANCE'] = merge_dist if merge_dist > 0 else max_dist   # 0 = same as linking
    ts['ALLOW_TRACK_SPLITTING'] = False
    settings.trackerSettings = ts
    settings.addAllAnalyzers()
    tm = TrackMate(model, settings)
    if not tm.checkInput() or not tm.process():
        raise RuntimeError(str(tm.getErrorMessage()))
    imp.close()
    return model


def display_settings():
    ds = DisplaySettings.defaultStyle().copy("merge QC")
    ds.setColormap(Colormap.Turbo)
    ds.setSpotColorBy(TrackMateObject.TRACKS, TrackBranchingAnalyzer.NUMBER_MERGES)
    # scale starts at -1 so that 0 merges (most tracks) is a visible dark blue, not Turbo's near-black low end
    ds.setSpotMinMax(-1, max_merges)
    ds.setTrackColorBy(TrackMateObject.TRACKS, TrackBranchingAnalyzer.NUMBER_MERGES)
    ds.setTrackMinMax(-1, max_merges)
    ds.setMissingValueColor(Color.GRAY)      # spots that belong to no track
    ds.setUndefinedValueColor(Color.GRAY)
    ds.setSpotDisplayedAsRoi(True)           # label-detector contours, not circles
    ds.setSpotFilled(True)
    ds.setSpotTransparencyAlpha(0.6)
    ds.setSpotShowName(False)
    ds.setTrackDisplayMode(TrackDisplayMode.LOCAL_BACKWARD)   # tail only
    ds.setFadeTracks(True)
    ds.setFadeTrackRange(tail_frames)
    ds.setLineThickness(1.5)
    ds.setUseAntialiasing(True)
    return ds


def annotate(cap, title, interval_h):
    """Burn time stamp, title and a discrete NUMBER_MERGES legend into every frame of the RGB capture."""
    st = cap.getStack()
    font = Font("SansSerif", Font.BOLD, 16)
    small = Font("SansSerif", Font.PLAIN, 13)
    cmap = Colormap.Turbo
    for i in range(1, st.getSize() + 1):
        ip = st.getProcessor(i)
        ip.setAntialiasedText(True)
        ip.setFont(font)
        ip.setColor(Color.WHITE)
        ip.drawString("%s   %d h" % (title, (i - 1) * interval_h), 8, 22, Color.BLACK)
        ip.setFont(small)
        x, y = 8, ip.getHeight() - 10
        ip.drawString("merges on track:", x, y, Color.BLACK)
        x += 112
        for m in range(max_merges + 1):
            ip.setColor(cmap.getPaint(float(m + 1) / (max_merges + 1)))   # same -1..max_merges scale as the overlay
            ip.fillRect(x, y - 13, 14, 14)
            ip.setColor(Color.WHITE)
            lab = "%d+" % m if m == max_merges else str(m)
            ip.drawString(lab, x + 16, y, Color.BLACK)
            x += 22 + 8 * len(lab)
    cap.setStack(st)


if not os.path.isdir(out_dir):
    os.makedirs(out_dir)
LOG = open(os.path.join(out_dir, "trackmate_merge_gif.log"), "a")


def log(msg):
    """GUI-mode Fiji does not forward print() to the terminal, so progress goes to a log file."""
    LOG.write(msg + "\n")
    LOG.flush()


def run():
  ds = display_settings()
  for movie in [m.strip() for m in movies.split(",")]:
    for d in [float(x) for x in dists.split(",")]:
        log("start %s d%d" % (movie, d))
        model = track(os.path.join(labels_dir, movie + "_labels.tif"), d)
        log("  tracked: spots=%d tracks=%d" % (model.getSpots().getNSpots(True), model.getTrackModel().nTracks(True)))
        raw = IJ.openImage(os.path.join(raw_dir, movie + ".tif"))
        if raw.getNFrames() == 1 and raw.getNSlices() > 1:
            raw.setDimensions(1, 1, raw.getNSlices())
        cal = raw.getCalibration()
        cal.pixelWidth = cal.pixelHeight = raw_pixel_um
        cal.setUnit("micron")
        cal.frameInterval = 180.0
        cal.setTimeUnit("min")
        ContrastEnhancer().stretchHistogram(raw.getProcessor(), 0.35, StackStatistics(raw))
        log("  display range %.0f-%.0f" % (raw.getDisplayRangeMin(), raw.getDisplayRangeMax()))
        raw.show()
        view = HyperStackDisplayer(model, SelectionModel(model), raw, ds)
        view.render()
        time.sleep(0.5)   # let the overlay paint; IJ.wait() resolves to Object.wait() in Jython
        log("  displayed")
        cap = CaptureOverlayAction.capture(raw, 1, raw.getNFrames(), Logger.VOID_LOGGER)
        log("  captured %d x %d x %d" % (cap.getWidth(), cap.getHeight(), cap.getStackSize()))
        mtag, mtxt = ("_m%d" % merge_dist, ", merge %d um" % merge_dist) if merge_dist > 0 else ("", "")
        annotate(cap, "%s cells/uL, link %d um%s" % (movie.split("_")[0], d, mtxt), 3)
        out = os.path.join(out_dir, "%s_d%d%s_rgb.tif" % (movie, d, mtag))
        IJ.saveAs(cap, "Tiff", out)
        log("  saved " + out)
        cap.changes = False
        cap.close()
        raw.changes = False
        raw.close()


try:
    run()
    log("DONE")
except:
    import traceback
    log("ERROR\n" + traceback.format_exc())
LOG.close()
# System.exit() hangs in Fiji's shutdown hooks when launched with a display; outputs are already written,
# so terminate the JVM immediately instead.
from java.lang import Runtime
Runtime.getRuntime().halt(0)
