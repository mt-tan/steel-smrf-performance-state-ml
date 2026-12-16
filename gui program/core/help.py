"""Help text of the GUI (Help button) and the short label note of the CSV export.

The label and scope sentences (LABEL_DEFINITION, SCOPE) are kept identical to README.md; they follow the final text of
the paper.
"""
from __future__ import annotations

LABEL_NOTE = (
              'Labels: TBEC 2018 Annex 5C limits (Tables 5C.1 and 5C.2) with the axial force of each member '
              'end at its largest plastic rotation (definition of P in Annex 5C); frame state = the most '
              'severe of its beam ends, column ends and panel zones (a decision of the study); strength rule '
              '(state C when the analysis ended, not for a numerical reason, before the target displacement, '
              'or when delta_u < delta_t); this definition differs from that of the first submission (release '
              'v1.0).')

LABEL_DEFINITION = (
    'The labels follow Annex 5C of TBEC 2018 (Tables 5C.1 and 5C.2). The state of every beam end, column end '
    'and panel zone is evaluated, the limits depending on the ductility level of the section (high or limited, '
    'Table 9.3 of TBEC 2018). A column end is evaluated with its axial force P at the instant of its largest '
    'plastic rotation (definition of P in Annex 5C; tension taken as zero, a decision of the study), and a '
    'column end that rotates plastically with P/Pc > 0.50 counts as C (plastic rotation above 1e-6 rad, a '
    'decision of the study; Pc with K = 1, the story height, the expected strength and the smaller of the two '
    'principal axes). An end of a member whose section satisfies neither the high nor the limited ductility '
    'condition counts as C on the same condition (plastic rotation above 1e-6 rad; a decision of the study). '
    'Panel zones: plastic shear distortion limits of 1, 9 and 12 theta_y,pz (shear-zone row of Table 5C.2); '
    'the yield distortion theta_y,pz is taken from ASCE/SEI 41-17 Eq. 9-3, which is a decision of the study '
    'because Annex 5C gives no yield relation for the panel zone, with P of the column below the joint at the '
    'largest plastic distortion of the panel (tension taken as zero). The state of the frame is the most '
    'severe of its beam ends, column ends and panel zones (a decision of the study). Strength rule: when the '
    'pushover analysis stopped, not for a numerical reason, before reaching the target displacement, or when '
    'delta_u < delta_t, the state is C. This label definition differs from that of the first submission '
    '(release v1.0).')

SCOPE = ('Scope: planar gravity-sized steel moment frames of the database (2 to 8 stories, inputs inside the ranges of '
         'Table 2), soil classes ZA to ZE, and the DD-2 and DD-1 design spectra of Site 1 (Antakya, Türkiye) only; the '
         'tool works with the spectra of this site alone and does not extrapolate to other sites or spectra. The labels rest on single-mode pushover analysis, not on the dynamic response, '
         'and they are not an assessment of existing buildings. The tool is a preliminary screening and does not replace '
         'a nonlinear analysis.')

HELP_SECTIONS = [
    ('What the tool returns',
     'For the DD-2 and DD-1 hazard levels: the predicted performance state (IO, LS, CP or C) with its four class '
     'probabilities, the predicted capacity quantities (V_y, delta_y, V_max, delta_max, delta_u, T_1), the target '
     'displacement delta_t and the base shear V(delta_t), a piecewise-linear curve through the predicted points (not an '
     'analysis result), the demand ratios (information only) and the validity checks. No structural analysis is run.'),
    ('Classifier',
     'Single-stage classifier of the paper: 21 inputs (the design variables, the steel grade, and S_DS and S_D1 '
     'of the soil class and hazard level); the class probabilities are the mean of five neural networks; the predicted '
     'state is the state of the largest probability. The demand ratios and the capacity quantities are not inputs of '
     'the classifier.'),
    ('Capacity module',
     'For each capacity quantity the mean of 25 neural networks (20 inputs: the design variables, the steel grade and '
     'S_DS). Target displacement delta_t = c S_de(T_1) (TBEC 2018 Eq. 2.2, T_L = 6 s). V(delta_t) is read from the curve '
     '(0, 0)-(delta_y, V_y)-(delta_max, V_max)-(delta_u, 0.8 V_max), continued beyond delta_u with the same slope and '
     'not below zero. The weakest predicted quantity is delta_max, on which the beyond-peak warning rests.'),
    ('Inputs',
     'An input that is empty, not a number, not finite, or zero or negative (bay width, story heights, line loads) gives '
     'no prediction: the results of the previous prediction are cleared, the CSV export is disabled and the message '
     'names the field. The inputs are read again from the fields when the CSV export is started, so the file always '
     'belongs to the values shown in the fields. Values outside the ranges of the database that are physically valid are predicted and reported '
     'in the warnings. The window can be resized; when it is smaller than the content, scroll bars appear and the '
     'header with the buttons stays in view.'),
    ('Warnings',
     'Beyond-peak warning: the estimated target displacement exceeds the displacement at maximum base shear and the '
     'predicted state is not C; the pushover-based state is not reliable in this range and a nonlinear time-history '
     'analysis is required. Low-confidence flag: the largest class probability is below the screening threshold '
     '(the 5th percentile of the largest probability in the internal validation of the classifier); verification by '
     'nonlinear analysis is recommended. Also reported: the predicted yield base shear above the predicted peak base '
     'shear, a target displacement beyond the predicted ultimate displacement, predicted points out of physical order, '
     'inputs outside the ranges of Table 2, a failing screen of the database, and a combination of inputs farther from '
     'the database than 99 percent of the test frames.'),
    ('Labels', LABEL_DEFINITION),
    ('Scope', SCOPE),
]


def help_text() -> str:
    return '\n\n'.join(f'{title}\n{body}' for title, body in HELP_SECTIONS)
