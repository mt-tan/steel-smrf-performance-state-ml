# Performance State Predictor for Steel Moment Frames

Desktop tool (release v2.1) that accompanies the paper "Machine learning prediction of pushover-based TBEC 2018 performance states of
gravity-sized steel moment-resisting frames".

From the design information of a planar steel moment-resisting frame, the tool predicts the TBEC 2018 performance state
(IO, LS, CP or C: Immediate Occupancy, Life Safety, Collapse Prevention, Collapse) at the DD-2 and DD-1 hazard levels
with its four class probabilities, together with the predicted capacity quantities, the target displacement, a
piecewise-linear capacity curve, a beyond-peak warning and a low-confidence flag. No structural analysis is run and
OpenSees is not needed.

## Run

**Windows package (no Python needed).** Download `SteelFramePerformanceState_v2.1_windows.zip` from the
[Releases](../../releases) page, unzip it and start `SteelFramePerformanceState.exe` in the folder
`SteelFramePerformanceState`.

**From source.** Python 3.12:

```
cd "gui program"
python -m pip install -r requirements.txt
python app.py
```

## Inputs and outputs

Inputs: number of stories, number of bays, bay width, first-story and typical story heights, dead and live line loads,
steel grade (S235, S275, S355), soil class (ZA to ZE), and the column and beam profiles. The hazard level is not an
input: DD-2 and DD-1 are both evaluated. The derived inputs (total height, total width, seismic mass, section
dimensions, spectral parameters S_DS and S_D1) are computed by the tool.

Outputs: the predicted state with its class probabilities for DD-2 and DD-1; the capacity quantities (V_y, delta_y,
V_max, delta_max, delta_u, T_1), the target displacement and the base shear at it; a plot of the predicted
characteristic points; validity checks; and a CSV export of the results. The user guide is `gui program/README.md`.

## Warnings of the tool

1. Beyond-peak warning: the estimated target displacement exceeds the displacement at maximum base shear while the
   predicted state is not C; time-history analysis is required for such a prediction.
2. Low-confidence flag: the largest class probability is below the screening threshold; nonlinear analysis is
   recommended.
3. Range and screen warnings: an input lies outside the range of the database, or the frame fails a closed-form screen of
   the dataset generator.
4. Joint-domain warning: the combination of inputs is farther from the database frames than 99 percent of the test
   frames.

## Scope and limits

The models were trained on one site, Site 1 (Antakya, Türkiye), with ten design spectra (the DD-2 and DD-1 spectra of the soil classes
ZA to ZE), and on planar steel moment-resisting frames that are sized for gravity loads (no capacity design). The tool
is meant for a first estimate and for preliminary screening. For an individual building the result must be verified by
nonlinear analysis. It does not extrapolate to other sites or spectra, and the material strength and knowledge level of a surveyed
existing building are not represented.

Accuracy of the models of the paper on the test set: 0.9803 over 62,152 test analyses, and 0.9772 in the group whose
target displacement lies before the capacity peak. The prediction routine of the tool reproduces the state predicted by
the trained model in all 62,152 test analyses.

## Repository layout

```
README.md                      this file
LICENSE                        MIT license
Supplementary_material.pdf     supplementary material of the paper
Supplementary_Data_S1_Sampling.csv       sampling counts, selection probabilities and weight coverage
Supplementary_Data_S2_Records.csv        ground motions and spectral matching parameters
Supplementary_Data_S3_Scale_factors.csv  amplitude multipliers and full-frame subset membership
gui program/
  app.py                       window and entry point (python app.py; python app.py --self-test out.json)
  core/                        inputs, predictor (plain numpy), capacity curve, validity checks, help text
  ui/                          colours, fonts, notation
  assets/                      section catalogue, GUI specification, domain reference, model arrays and metadata
  tests/                       tests, fixture, window capture script
  docs/                        window capture
  README.md                    user guide
  requirements*.txt            run time, test and build requirements
  build_windows.bat            one-folder Windows build with PyInstaller
```

The scripts that exported the deployment arrays from the trained models of the study need the research data and are not
part of this repository.

## Tests

```
cd "gui program"
python -m pip install -r requirements-dev.txt
python tests/run_all.py
```

The tests need no research data. The comparison with the original scikit-learn models is skipped because the models are
not part of the repository.

## Version history

- v1.0: the two-stage model of the first submission.
- v2.0: the single-stage classifier and the capacity module of the paper, trained on data from the model with
  panel zones.
- v2.1: interface revision (window fits the screen and can be resized, clearer contrast, results are cleared on invalid input); same models and predictions as v2.0.

## License

MIT; see `LICENSE`.
