# Qualisys Post-Processing: Auto-Labeling + DuoMo Alignment

Marker set: 33 markers (see `scripts/markerset.py`). Recordings start with a T-pose.

## Setup
    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
SMPL-X model: `models/smplx/SMPLX_NEUTRAL.npz` (license required).

## GUI (study, multiple subjects)
Start: `start_gui.bat` → separate application window (pywebview / Edge WebView2). The viewer and gait report open
inside the window („← Übersicht“ = back to overview, ◀ ▶ = previous/next recording, Alt+← or mouse back button).
Alternatively in the browser: `.venv\Scripts\python scripts\app.py --browser` (http://localhost:8765);
direct link to a recording: `http://localhost:8765/#open=<uid>` (`&report` opens the gait report).
- **Data:** `data/medscribe/medscribe_<UID>.zip` (duomo.pkl, metadaten.txt, original.mp4) and
  `data/qualisys/*_<uid>.qtm` + the `.c3d` files exported from them (QTM batch, unit m, "Exclude unidentified
  trajectories" **off**). Subject = MedScribe `session_id`; QTM ↔ MedScribe are matched via the UID.
- **Post-processing per subject** (`scripts/pipeline.py --session <id>`):
  1. Labeling of all recordings; T-poses with all 33 markers yield a **subject template**
     (`scripts/person_template.py`). Recordings whose T-pose the rules cannot handle (examiner occluding
     markers during the pull test, stray reflections from chair/foam, missing T-pose) are labeled using the
     template; it also serves as an arbiter and to check whether markers have shifted between recordings.
  2. Left/right decision in the pelvis coordinate system for arms/legs after re-entering the volume.
  3. Temporal/spatial alignment with DuoMo using multiple body points (also works for standing tasks),
     virtual markers, gait parameters (preferred/slow/fast walking only), viewer.
- **Body height correction (option, GUI checkbox or `--height-scale`):** m = measured height /
  SMPL-X height (betas averaged, zero pose, highest − lowest point), applied after the focal length correction:
  `joint_corr = m · (joint + (k − 1) · pelvis_z · e_z)` (camera coordinates). Height is taken from the MedScribe
  metadata (`autoAnalysis.heightCm`) or `metadata/probanden.csv`; without a height, m = 1. Affects only distances,
  not times/angles. Always shown in the viewer as a third source when the height is known.
- **Reference angles to a neutral posture (option, GUI checkbox or `--angle-ref tpose`):** per system and side,
  the standing posture is subtracted – hip/knee: median during the recording's T-pose (fallback: quiet standing
  phase); upper arms (sagittal relative to the trunk): median during quiet standing with hanging arms from the
  subject's „Stand fester Boden“ (standing on firm ground) recordings (in the T-pose the sagittal arm angle is
  undefined). Removes definition differences (pelvic tilt ASIS/PSIS, knee marker axis, SMPL-X rest pose); the
  subtracted values are listed in the gait report. Ranges of motion and times remain unchanged.
- **Results:** `work/<session>/<HHMMSS>_<task>_<uid8>/` (labeled.c3d, viewer.html, gait.json,
  virtual_markers.json, summary.json), subject template + overview in `work/<session>/person.json`.

## Workflow (single files, pilot)
1. Export QTM → C3D (meters, Z up, do **not** exclude unidentified trajectories).
   Place the C3D and the DuoMo `.pkl` with the same UID in the project folder.
2. Labeling:   `.venv\Scripts\python scripts\label_c3d.py <file.c3d>`
   → `output/<name>_labeled.c3d` (33 labeled markers + unassigned leftovers as `U<traj>_<start>`)
   → `output/<name>_labeled_report.json` (coverage, assignments, warnings)
3. Viewer + sync: `.venv\Scripts\python scripts\build_viewer.py` (all recordings with a matching pkl)
   → open `output/<name>_viewer.html` in the browser (requires internet for three.js)
   → `output/<name>_virtual_markers.json` (time offset, alignment, virtual markers + errors)
   Two SMPL sources (switchable in the viewer): DuoMo world stream and camera stream with
   focal length correction (`scripts/kamera.py`): k = fx_iPhone / img_focal(1280); only the pelvis depth
   is scaled by k per frame, then camera -> world via Rwc/Twc from the pkl.
   Focal lengths per recording UID in `metadata/camera_intrinsics.json` (add new recordings there).
   Gait report („Gangreport“ button in the viewer, data in `output/<name>_gait.json`): `scripts/gait_params.py`
   – stride time/length, step width, arm swing, hip/knee angles; turns excluded; identical code
   for Qualisys and DuoMo (deviations from the gait_pipeline: see notes in the report).
4. Quality check (optional): `.venv\Scripts\python scripts\qa.py`
5. Additional analyses (optional, output in `output/*.json`): `gait_distance.py` (walking distance),
   `event_timing.py` (Zeni vs. M7), `wrist_check.py`, `direction_check.py` (errors split by
   walking toward / away from the camera; camera position from Rwc/Twc + alignment),
   `draw_markerset.py` (placement diagram `markerset_33_schema.png/.pdf` on SMPL-X, positions from the data).

## Labeling method (`scripts/label_c3d.py`)
- Find the T-pose (33 visible, still markers, arms abducted) → anatomical rules.
- Assign fragments via rigid-body prediction (head, trunk, pelvis, feet; Kabsch),
  distances to neighboring markers (shoulder–elbow–wrist, thigh–knee–shank–ankle)
  and temporal continuity.
- Re-entry into the volume: search for rigid groups via distance patterns + chirality;
  further still T-poses (e.g. at the end) via whole-body template matching.
- Swaps within a QTM trajectory are detected and the trajectory is split.

## Statistics (`scripts/stats_gait.py`, description: `docs/statistik_gang.md`)
- Validity MedScribe vs. Qualisys per gait item (preferred D1, slow, fast) and pooled across all speeds;
  reliability of preferred walking D1 vs. D2 per system. Only paired strides within the Qualisys capture volume.
- Output `output/stats_gait/` (CSV, plots, `statistik.json`); displayed in the GUI via „📈 Statistik“
  (also „Neu berechnen“ = recompute there). Further items: separate `scripts/stats_<item>.py` with the same JSON format.
