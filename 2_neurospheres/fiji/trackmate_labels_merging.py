#@ String label_path
#@ String out_prefix
#@ Double (value=60.0) max_dist
#@ Double (value=0.0) min_area_um2
#@ Double (value=0.0) area_penalty
#@ Double (value=0.0) merge_dist
#@ Double (value=0.9) cutoff_percentile
#@ Double (value=1.05) alt_cost_factor
"""TrackMate (headless, Jython) on a calibrated label time-lapse: label-image detector + LAP tracker
with track MERGING allowed (neurosphere fusion), gap closing over 1 missing frame, no splitting.
merge_dist (um) sets MERGING_MAX_DISTANCE separately from the linking/gap-closing distance max_dist; 0 = same as
max_dist. A larger merging distance is needed for fusions of unequal spheres: when a medium sphere touches a big
one, their CENTRES are ~R_big + r_medium apart, which exceeds max_dist although the edges are in contact.
Writes <out_prefix>_spots.csv and <out_prefix>_edges.csv.
Run: fiji-windows-x64.exe --headless --console --run trackmate_labels_merging.py "label_path='...',out_prefix='...'"
"""
from ij import IJ
from fiji.plugin.trackmate import Model, Settings, TrackMate, Logger
from fiji.plugin.trackmate.features import FeatureFilter
from fiji.plugin.trackmate.detection import LabelImageDetectorFactory
from fiji.plugin.trackmate.tracking.jaqaman import SparseLAPTrackerFactory
import sys

imp = IJ.openImage(label_path)
nz, nt = imp.getNSlices(), imp.getNFrames()
if nt == 1 and nz > 1:                       # make sure the time axis is T, not Z
    imp.setDimensions(1, 1, nz)
model = Model()
model.setLogger(Logger.IJ_LOGGER)
settings = Settings(imp)
settings.detectorFactory = LabelImageDetectorFactory()
settings.detectorSettings = {'TARGET_CHANNEL': 1, 'SIMPLIFY_CONTOURS': False}
if min_area_um2 > 0:   # drop debris/single cells before linking so they cannot steal links
    settings.addSpotFilter(FeatureFilter('AREA', min_area_um2, True))
settings.trackerFactory = SparseLAPTrackerFactory()
ts = settings.trackerFactory.getDefaultSettings()
ts['LINKING_MAX_DISTANCE'] = max_dist
ts['ALLOW_GAP_CLOSING'] = True
ts['GAP_CLOSING_MAX_DISTANCE'] = max_dist
ts['MAX_FRAME_GAP'] = 1
ts['ALLOW_TRACK_MERGING'] = True
ts['MERGING_MAX_DISTANCE'] = merge_dist if merge_dist > 0 else max_dist
ts['ALLOW_TRACK_SPLITTING'] = False
# LAP "alternative" cost (= not linking, e.g. a track ends) = alt_cost_factor x the cutoff_percentile of all
# candidate costs. Defaults are TrackMate's (0.9, 1.05). Raising them makes long, costly merges (cost = d^2)
# preferable to ending a track; tested for fusions of unequal spheres.
ts['CUTOFF_PERCENTILE'] = cutoff_percentile
ts['ALTERNATIVE_LINKING_COST_FACTOR'] = alt_cost_factor
if area_penalty > 0:   # penalise links/merges between objects of different size (LAP cost multiplied by
    from java.util import HashMap  # 1 + penalty * relative AREA difference); allows longer linking distances
    from java.lang import Double
    for key in ('LINKING_FEATURE_PENALTIES', 'GAP_CLOSING_FEATURE_PENALTIES'):  # not merging: a fused sphere is larger by definition
        hm = HashMap(); hm.put('AREA', Double(area_penalty)); ts[key] = hm
settings.trackerSettings = ts
settings.addAllAnalyzers()
tm = TrackMate(model, settings)
if not tm.checkInput() or not tm.process():
    print("TRACKMATE ERROR: " + str(tm.getErrorMessage()))
    sys.exit(1)

tmodel = model.getTrackModel()
with open(out_prefix + "_spots.csv", "w") as fh:
    fh.write("spot_id,track_id,frame,x_um,y_um,radius_um,area_um2\n")
    for s in model.getSpots().iterable(True):   # visible (= filtered) spots only
        tid = tmodel.trackIDOf(s)
        fh.write("%d,%s,%d,%.3f,%.3f,%.3f,%.3f\n" % (s.ID(), "" if tid is None else tid, int(s.getFeature('FRAME')),
                 s.getFeature('POSITION_X'), s.getFeature('POSITION_Y'), s.getFeature('RADIUS'),
                 s.getFeature('AREA') if s.getFeature('AREA') is not None else -1))
with open(out_prefix + "_edges.csv", "w") as fh:
    fh.write("track_id,source_id,target_id\n")
    for tid in tmodel.trackIDs(True):
        for e in tmodel.trackEdges(tid):
            fh.write("%d,%d,%d\n" % (tid, tmodel.getEdgeSource(e).ID(), tmodel.getEdgeTarget(e).ID()))
print("TRACKMATE DONE spots=%d tracks=%d" % (model.getSpots().getNSpots(True), tmodel.nTracks(True)))
