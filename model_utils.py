import pandas as pd

FEATURE_COLUMNS = [
    "age",
    "bp",
    "sg",
    "al",
    "su",
    "rbc",
    "pc",
    "pcc",
    "ba",
    "bgr",
    "bu",
    "sc",
    "sod",
    "pot",
    "hemo",
    "pcv",
    "wbcc",
    "rbcc",
    "htn",
    "dm",
    "cad",
    "appet",
    "pe",
    "ane",
]

SG_MAP = {1.005: 0, 1.010: 1, 1.015: 2, 1.020: 3, 1.025: 4}
AL_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
SU_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
RBC_MAP = {"Normal": 1, "Abnormal": 0}
PC_MAP = {"Normal": 1, "Abnormal": 0}
PCC_MAP = {"Not Present": 0, "Present": 1}
BA_MAP = {"Not Present": 0, "Present": 1}
YES_NO_MAP = {"No": 0, "Yes": 1}
APPET_MAP = {"Good": 0, "Poor": 1}


def build_input_frame(
    age,
    bp,
    sg,
    al,
    su,
    rbc,
    pc,
    pcc,
    ba,
    bgr,
    bu,
    sc,
    sod,
    pot,
    hemo,
    pcv,
    wbcc,
    rbcc,
    htn,
    dm,
    cad,
    appet,
    pe,
    ane,
):
    values = {
        "age": float(age),
        "bp": float(bp),
        "sg": SG_MAP[sg],
        "al": AL_MAP[al],
        "su": SU_MAP[su],
        "rbc": RBC_MAP[rbc],
        "pc": PC_MAP[pc],
        "pcc": PCC_MAP[pcc],
        "ba": BA_MAP[ba],
        "bgr": float(bgr),
        "bu": float(bu),
        "sc": float(sc),
        "sod": float(sod),
        "pot": float(pot),
        "hemo": float(hemo),
        "pcv": float(pcv),
        "wbcc": float(wbcc),
        "rbcc": float(rbcc),
        "htn": YES_NO_MAP[htn],
        "dm": YES_NO_MAP[dm],
        "cad": YES_NO_MAP[cad],
        "appet": APPET_MAP[appet],
        "pe": YES_NO_MAP[pe],
        "ane": YES_NO_MAP[ane],
    }
    return pd.DataFrame([values], columns=FEATURE_COLUMNS)
