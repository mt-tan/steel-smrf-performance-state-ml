# Performance State Predictor for Steel Moment Frames (release v2.1)

Desktop tool for planar steel moment-resisting frames of the database of the paper. From the design information of a
frame it returns, for the DD-2 and DD-1 hazard levels of the Turkish Building Earthquake Code (TBEC 2018), the predicted
performance state (IO, LS, CP or C: Immediate Occupancy, Life Safety, Collapse Prevention, Collapse) with its four class
probabilities, the predicted capacity quantities, the target displacement and a piecewise-linear capacity curve, a
beyond-peak warning and a low-confidence flag. It works with the design spectra of one site only, Site 1 (Antakya,
Türkiye); there is no input for another site. It uses the models of the paper: a single-stage neural network
classifier (the soft vote of five networks) and a capacity module of neural network regressors (for each quantity the
mean of 25 networks). No structural analysis is run and OpenSees is not needed.

The tool accompanies the article "Machine learning prediction of pushover-based TBEC 2018 performance states of
gravity-sized steel moment-resisting frames".

**Labels.** The labels follow Annex 5C of TBEC 2018 (Tables 5C.1 and 5C.2). The state of every beam end, column end and panel zone
is evaluated, the limits depending on the ductility level of the section (high or limited, Table 9.3 of TBEC 2018). A
column end is evaluated with its axial force P at the instant of its largest plastic rotation (definition of P in
Annex 5C; tension taken as zero, a decision of the study), and a column end that rotates plastically with P/Pc > 0.50
counts as C (plastic rotation above 1e-6 rad, a decision of the study; Pc with K = 1, the story height, the expected
strength and the smaller of the two principal axes). An end of a member whose section satisfies neither the high nor
the limited ductility condition counts as C on the same condition (plastic rotation above 1e-6 rad; a decision of the
study). Panel zones: plastic shear distortion limits of 1, 9 and 12 theta_y,pz (shear-zone row of Table 5C.2); the
yield distortion theta_y,pz is taken from ASCE/SEI 41-17 Eq. 9-3, which is a decision of the study because Annex 5C
gives no yield relation for the panel zone, with P of the column below the joint at the largest plastic distortion of
the panel (tension taken as zero). The state of the frame is the most severe of its beam ends, column ends and panel
zones (a decision of the study). Strength rule: when the pushover analysis stopped, not for a numerical reason, before
reaching the target displacement, or when delta_u < delta_t, the state is C. This label definition differs from that
of the first submission (release v1.0).

**Scope.** Planar gravity-sized steel moment frames of the database (2 to 8 stories, inputs inside the ranges of
Table 2), soil classes ZA to ZE, and the DD-2 and DD-1 design spectra of Site 1 (Antakya, Türkiye) only; the
tool works with the spectra of this site alone and does not extrapolate to other sites or spectra. The labels rest on single-mode pushover analysis, not on the dynamic response, and they
are not an assessment of existing buildings. The tool is a preliminary screening and does not replace a nonlinear
analysis. The frames are gravity-sized without capacity design (not frames designed to current seismic provisions);
the tool reproduces the models of the paper, not a response measured on real buildings.

## Releases

- **v1.0** (first submission): two-stage model (first stage of eight pushover quantities, classifier on the 21 inputs
  with soil and hazard codes and five demand ratios), labels of the first submission, no beyond-peak warning.
- **v2.0** (revision): single-stage classifier of the paper (21 inputs with S_DS and S_D1 in place of the
  soil and hazard codes; no ratios, no first stage), capacity module of the paper (target displacement
  delta_t = c S_de(T_1)), labels of Annex 5C (beam ends, column ends and panel zones), the beyond-peak warning and the low-confidence flag. The ratio panel is
  kept as information only. The frame inputs, derived inputs, spectral table, validity checks, joint-domain check and
  the plotted curve are those of v1.0.
- **v2.1** (this release): interface revision; the models, the predictions and the checks are those of v2.0. The window
  fits the screen and can be resized (the content scrolls, the header with the buttons stays in view), the contrast of
  the text and the buttons is clearer, the title is followed by the line "TBEC 2018 · Site 1 (Antakya) · DD-2 and DD-1 ·
  v2.1", and when an input is invalid the results of the previous prediction are cleared and the export is disabled.
  The predicted states and class probabilities for the 250 frames of the fixture (`--self-test`) are identical to those
  of v2.0.

## Install and run

Two ways to run the tool (version 2.1):

1. **Windows package.** Download `SteelFramePerformanceState_v2.1_windows.zip` from the Releases page of the repository,
   unzip it and start `SteelFramePerformanceState.exe` inside the folder `SteelFramePerformanceState`. No Python
   installation is needed.
2. **From source.** Python 3.12 (the arrays were exported and tested with the versions in `requirements.txt`).

```
python -m pip install -r requirements.txt
python app.py
```

`python app.py --self-test out.json` opens no window: it predicts the 500 test rows of the fixture
(`tests/fixtures/gui_fixture.csv.gz`) with the predictor of the tool and writes the predicted states and class
probabilities to `out.json` (a check that the source version and the Windows package give the same predictions).

## Window and inputs

The window opens at the design size (1200 x 985 logical pixels) when the usable screen area is large enough, otherwise at
the size that fits the screen. It can be resized (smallest size about 665 x 400 logical pixels). When the content is larger
than the window, scroll bars appear (mouse wheel, Shift + wheel for the horizontal direction); the header with the title
and the four buttons (Predict, Default example, Export CSV, Help) always stays in view, and a field that receives
keyboard focus is scrolled into view. It works at the display scalings of Windows (100, 125, 150 %).

**Invalid input.** If an input is empty, is not a number, is NaN or infinite, or is zero or negative where that is
physically meaningless (bay width, first-story and typical story heights, dead and live line loads; also a number of
stories or bays below 1), there is no prediction: the results of the previous prediction are cleared (the state cells
and the tables show a dash, the plots a note), the Export CSV button is disabled, and the message above the plots and
the status line name the field; the invalid entry has a red border. The prediction returns, with the Export CSV button,
as soon as the input is valid again. Export CSV reads the fields again before it opens the file dialog, so a value that
was typed but not yet confirmed with Enter is used, and an invalid value writes no file. A value that is physically valid but outside the database ranges (Table 2) is
predicted as before and reported by the range warning.

## Inputs

Number of stories N_story (2 to 8), number of bays N_bay (2 to 5), bay width L_bay, first-story height h_1, typical
story height h_typ, dead and live line loads G and Q on the beams, steel grade (S235, S275, S355), soil class (ZA to
ZE), column profile (the HE profiles of the database) and beam profile (the IPE profiles of the database). The hazard
level is not an input: both DD-2 and DD-1 are evaluated, and the hazard level enters the models only through S_DS and
S_D1. The default example is test frame 86834 of the database (5 stories, 3 bays, S275, ZC, HE180B columns, IPE220
beams), kept from release v2.0 by decision of the authors; its labels in the full re-run are LS at DD-2 and C at DD-1,
predicted as such, without any warning (at DD-1 the target displacement lies beyond the predicted peak displacement and
the predicted state is C, so the beyond-peak warning is not raised).

Derived inputs, computed and shown read-only with the formulas of the dataset generator: total height
H_tot = h_1 + (N_story - 1) h_typ, total width B_tot = N_bay L_bay, seismic mass M of the modelled frame (beam line load
G + 0.30 Q with the beam self weight over the tributary width, half the column self mass above and below each floor;
no leaning column), the eight section dimensions (depth, flange width, flange and web thickness of the column and of
the beam) from the EN 10365 catalogue of the generator, the seismic weight W = (G + 0.30 Q) B_tot N_story of the ratio
r_W, and the spectral parameters S_DS and S_D1 of the reference site for the soil class and hazard level (the values of
the database). For every frame of the database the GUI reproduces H_tot, B_tot, M and the section dimensions exactly
(tests below).

## Models

- **Classifier.** 21 inputs: N_story, N_bay, L_bay, h_1, h_typ, H_tot, B_tot, G, Q, M, steel grade code, S_DS,
  the eight section dimensions, S_D1. Five networks (128-64, tanh) that differ only in their random initialization
  (random_state 42, 1, 2, 3, 4); the class probabilities are the mean of their softmax outputs divided by their sum; the
  predicted state is the one with the largest probability.
- **Capacity module.** 20 inputs: the classifier inputs without S_D1 (S_DS last). Seven quantities V_y, delta_y, V_max,
  delta_max, delta_u, T_1 and c, each predicted by 25 networks (5 random initializations x 5 cross-validation folds);
  every network output is brought back to physical units (V = exp(z) - 1 for V_y and V_max; delta = exp(z) H_tot for
  the displacements; c = exp(z); T_1 unchanged) and the 25 values are averaged.
- **Target displacement.** delta_t = c S_de(T_1), S_de = S_ae(T_1) g (T_1 / 2 pi)^2 (TBEC 2018 Eq. 2.2, T_L = 6 s,
  g = 9.80665 m/s2). V(delta_t) is read from the curve (0, 0)-(delta_y, V_y)-(delta_max, V_max)-(delta_u, 0.8 V_max),
  continued beyond delta_u with the same slope and not below zero.
- **Beyond-peak warning.** The estimate is beyond peak when delta_t > delta_max. When it is and the predicted state is
  not C, the GUI shows: "Beyond-peak case: the estimated target displacement exceeds the displacement at maximum base
  shear. The pushover-based state is not reliable in this range; a nonlinear time-history analysis is required."
- **Low-confidence flag.** When the largest class probability is below 0.8161 (the 5th percentile of the largest
  probability in the internal validation of the classifier), the GUI shows: "Low-confidence prediction: the highest
  class probability is below the screening threshold. Verification by nonlinear analysis is recommended." The threshold
  is drawn as a dashed line in the probability plots.

**Known limitation.** The weakest predicted capacity quantity is delta_max (median absolute percentage error 1.27 % on
the 62,152 test analyses, against 1.78 % for the first stage of v1.0). The beyond-peak warning rests on it: on the test
analyses its accuracy against the pushover is 0.984 (561 beyond-peak analyses not flagged, 420 flagged without need),
against 0.988 with the delta_max of v1.0.

## Outputs

- For each hazard level: the predicted state and a bar chart of the four class probabilities (one colour per state, as
  in the figures of the paper) with the screening threshold; a warning sign next to the state when the beyond-peak
  warning or the low-confidence flag is raised.
- A table of the capacity quantities (V_y, delta_y, V_max, delta_max, delta_u, T_1), delta_t and V(delta_t), and of the
  five demand ratios in grey (theta_t = delta_t / H_tot, DCR_delta = delta_t / delta_u, mu_d = delta_t / delta_y,
  r_V = V(delta_t) / V_max, r_W = V_y / (W S_a(T_1))), computed from the capacity module and the spectral demand; the
  ratios are information only and not inputs of the classifier. Displacements are shown in mm; the CSV export uses kN,
  m and s.
- A plot of the predicted characteristic points on base shear against roof displacement: yield, peak, ultimate
  (at 0.8 V_max) and the target points of DD-2 and DD-1. For each hazard level a line joins the predicted points in
  increasing displacement: (0, 0), (delta_y, V_y), (delta_max, V_max), (delta_u, 0.8 V_max), with the target point
  inserted at its position when 0 < delta_t <= delta_u (`core/curve.py`). Legend: "Piecewise-linear curve through
  predicted points (not an analysis result)".
- Warnings: the beyond-peak warning and the low-confidence flag (texts above); the predicted yield base shear above the
  predicted peak base shear (the segment from the yield to the peak point then descends; it is not corrected); a target
  displacement beyond the predicted ultimate displacement (the target is then a marker off the line); predicted points
  that are not in the order 0 < delta_y < delta_max < delta_u; inputs outside the ranges of Table 2; a failing screen; a
  combination of inputs farther from the database than 99 percent of the test frames (joint-domain check). On the
  62,152 test analyses V_y > V_max occurs in 1 analysis and delta_t > delta_u in 7,420; the order
  delta_y < delta_max < delta_u holds in all but 2 (delta_max >= delta_u).
- Help window: what the tool returns, the models, the warnings, the label definition and the scope (`core/help.py`).
- Export CSV (enabled only while the inputs give a valid prediction): inputs, derived inputs, the capacity quantities, delta_t, V(delta_t), ratios, probabilities, states and
  flags, the screens, the range check, the joint-domain check, the warnings and the notes.

## Validity checks

- Range check: every frame input and derived input against the minimum and maximum realized in the database (the ranges
  of Table 2 of the paper). S_DS and S_D1 come from the table of the reference site and are not range-checked.
- Closed-form screens of the dataset generator for the chosen column-beam pair, with the tributary axial force of an
  interior base column Pu = (1.2 G + 1.6 Q) L_bay N_story: section ductility of the column and of the beam (TBEC 2018
  Table 9.3, high or limited limits met; the level is shown), column axial load Pu / Pye <= 0.50 (Pye = A Fye), gravity
  admissibility of the ground-story column Pg / Pc <= 0.50 under the DD-2 gravity state G + 0.30 Q + 0.3 Ed(Z)
  (Ed(Z) = (2/3) S_DS G) with Pc = Fcr A about the axis of the smaller radius of gyration, beam gravity flexure
  w_u (L_bay - d_column)^2 / 12 <= 0.90 Wpl Fy with w_u = max(1.4 Gt, 1.2 Gt + 1.6 Q) and Gt = G plus the beam self
  weight, clear lengths above 0.20 m, and H_tot <= 28 m. Fy is the nominal and Fye the expected yield strength (1.5 Fy
  for S235, 1.3 Fy for S275, 1.1 Fy for S355; TBEC 2018 Table 5.1). Every frame of the database passes every screen.
- Joint-domain check (`core/domain.py`): the inputs can each lie inside their ranges and still form a combination
  that the database does not contain, because the sections were chosen conditionally on the frame variables. The
  check computes the distance of the frame to its nearest training frame in the space of 20 frame inputs (the design
  variables, the steel grade code and the soil class code), each standardized with the mean and standard deviation of
  the 72,517 training frames, and passes when it does not exceed the 99th percentile of the same distance for the
  31,076 test frames of the paper (1.94; median 1.25). `assets/domain_reference.npz` (regenerated from the dataset of the full re-run; its arrays are
  identical to those of v1.0) holds the
  standardized training frames and the reference distances. A pass does not validate a
  prediction.
- Listed as not checked, because they need an analysis: the first-mode effective mass ratio (at least 0.70) and the
  ratio P / Pc <= 0.50 of every column under the acceptance axial force of the gravity state of each hazard level.
- The strong-column-weak-beam, beam-depth and seismic strength-and-drift checks were not applied to the database (the
  frames are gravity-sized) and are not checked.

## Models and provenance

`assets/models/classifier_capacity_weights.npz` holds the arrays of the 180 networks (scaler means and scales, weights and
biases) that the GUI evaluates in plain numpy with the operations of scikit-learn, and `model_metadata.json` the input
orders, transforms, layouts, activations, seeds and folds, class order, decision rule, threshold of the low-confidence
flag, definitions of the target displacement and of the beyond-peak warning, the SHA-256 of the source models and of
the export script, and the package versions. They were exported from the fixed models of the paper (no
training or refit; the export scripts need the research data and are not part of this repository); on all 62,152 test analyses every exported network gives the same output
as the fitted scikit-learn pipeline, bit for bit.

Export check (`model_metadata.json`, `export_check.interface_vs_reference`): on all 62,152 test analyses (31,076
frames), from the dataset inputs, the GUI's own predictor on the exported arrays is compared with the test predictions of
the paper: class probabilities to an absolute difference below 1e-9, the capacity quantities and delta_t to a relative
difference below 1e-9, and the predicted state, the beyond-peak estimate, the beyond-peak warning and the
low-confidence flag on every row. The test results of the paper are those of these predictions: macro F1 0.9661, unsafe
rate 1.00 % (predicted state milder than the label), accuracy of the beyond-peak estimate 0.984, low-confidence share 4.86 %.
The CSV export of the results repeats the outcome of this check in its last row.

## Tests

```
python -m pip install -r requirements-dev.txt
python tests/run_all.py          # writes tests/TEST_REPORT.md
```

Model loading; the predictions of the paper on the fixture (500 test analyses of 250 frames) from the dataset inputs
and from the raw frame inputs, with the flags; the reading of V(delta_t) on the curve; the numpy forward pass against the
fitted scikit-learn pipelines (skipped without the model pickles); derived inputs, seismic weight, spectral parameters
and input vectors; every frame passing every screen and inside the ranges; range warnings and screen failures; the
joint-domain distance of test frames against the reference, training frames at distance zero, the default example
inside and an in-range combination outside; a headless start-up of the window with the default example (predicted as
its database labels); the plotted curve and its warnings; the beyond-peak warning, the low-confidence flag and the
yield base shear above the peak base shear on frames of the fixture; the warnings of delta_t > delta_u and
V_y > V_max on exactly the fixture rows where the predictions of the paper have them (including every test analysis
with delta_t > delta_u and a state other than C, and the one with V_y > V_max); the help window; the CSV export; the invalid-input tests (empty, text, NaN, infinite, zero and negative values; the
results are cleared and the export is disabled and silent; the corrected input predicts again); the window-size
simulation (usable areas of 1366 x 768, 1920 x 1080 and 2560 x 1440 pixels at the display scalings 100, 125 and 150 %;
every widget reachable by scrolling, the header always in view; this is a simulation by window geometry, not a test on
physical screens); the contrast of every text and background pair of the window (WCAG ratio at least 4.5:1).
`tests/fixtures/gui_fixture.csv.gz` holds the inputs and the test predictions of the paper for
the fixture frames, and 200 training frame records; no observed response quantity or label. With the dataset of the
paper (environment variable GUI_DATASET) the frame tests run over all 103,593 frames. `tests/screenshot.py` renders the
window with the default example at the design size and captures it with the window's own rendering (PrintWindow);
`docs/gui_main.png` (at least 2,520 px wide).

## Files

`app.py` (window), `core/frame.py` (inputs, derived inputs and input vectors), `core/predictor.py` (numpy classifier and
capacity module), `core/curve.py` (plotted curve and V(delta_t)), `core/screens.py` (validity checks),
`core/domain.py` (joint-domain check), `core/help.py` (help text), `ui/theme.py` (colours, fonts, notation),
`assets/` (profile catalogue, `gui_spec.json` with the profiles, ranges, spectral parameters and default example,
models, `domain_reference.npz`), `tests/`, `build_windows.bat` (one-folder Windows build with PyInstaller; `python -m
pip install -r requirements-build.txt`, then `build_windows.bat`; the package attached to the Release is built with it).
The scripts that exported the deployment arrays, the domain reference, the GUI specification and the test fixture from
the trained models of the study need the research data and are not part of this repository.
