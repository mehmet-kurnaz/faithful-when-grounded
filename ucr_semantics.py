"""
ucr_semantics.py  --  the "semantic subset" of UCR
=================================================
An LLM explanation is only meaningful if the classes mean something. This file
lists UCR datasets whose classes have a physical interpretation, with a short
domain description that is put into every prompt.

IMPORTANT -- label_map
    The UCR files store classes as raw labels ("1", "2", "-1", ...). Which raw
    label is which physical class is NOT stated on most dataset pages, so every
    label_map below is None. Fill it in only after verifying it against the
    UCR briefing document / the original data donor paper. Until then the
    pipeline uses neutral names ("class 1", "class 2"), which is fine for all
    quantitative metrics (faithfulness, claim verification, simulatability do
    not depend on names). Only the readability of the prose changes.

    Example after verification:
        "label_map": {"1": "gun-draw", "2": "point"}

role:
    "main"    -> real data, used for the headline results
    "sanity"  -> synthetic data with known discriminative shapes (CBF,
                 TwoPatterns): lets you check that explanations point to the
                 regions that are discriminative BY CONSTRUCTION.
"""

DATASETS = {
    # ---------------- motion ----------------
    "GunPoint": {
        "role": "main", "label_map": None,
        "domain": "x-axis position of an actor's hand over time; the actor either "
                  "draws a replica gun from a hip holster and points it, or points "
                  "with the finger without a gun (gun-draw vs point).",
    },
    "GunPointAgeSpan": {
        "role": "main", "label_map": None,
        "domain": "hand x-position during gun/point gestures recorded from actors of "
                  "different age groups; classes are the two gesture types.",
    },
    "ToeSegmentation1": {
        "role": "main", "label_map": None,
        "domain": "toe trajectory extracted from gait video; normal walking vs "
                  "abnormal (simulated pathological) walking.",
    },
    "SonyAIBORobotSurface1": {
        "role": "main", "label_map": None,
        "domain": "x-axis accelerometer of a walking Sony AIBO robot; the robot walks "
                  "on carpet or on cement.",
    },
    # ---------------- ECG / physiology ----------------
    "ECG200": {
        "role": "main", "label_map": None,
        "domain": "one heartbeat of an ECG recording; normal heartbeat vs myocardial "
                  "infarction.",
    },
    "TwoLeadECG": {
        "role": "main", "label_map": None,
        "domain": "ECG heartbeats from two different leads of the same long-term "
                  "recording; the class is which lead the beat came from.",
    },
    "ECGFiveDays": {
        "role": "main", "label_map": None,
        "domain": "ECG heartbeats of one patient recorded on two dates five days apart; "
                  "the class is the recording date.",
    },
    # ---------------- energy / sensors ----------------
    "ItalyPowerDemand": {
        "role": "main", "label_map": None,
        "domain": "24 hourly values of Italian electricity demand for one day; days "
                  "from October-March vs April-September.",
    },
    "PowerCons": {
        "role": "main", "label_map": None,
        "domain": "one day of household electric power consumption sampled every 10 "
                  "minutes; warm season vs cold season.",
    },
    "Computers": {
        "role": "main", "label_map": None,
        "domain": "one day of household electricity use sampled every 2 minutes; "
                  "the device is a desktop or a laptop computer.",
    },
    "FreezerRegularTrain": {
        "role": "main", "label_map": None,
        "domain": "power consumption of a freezer over time; freezer located in a "
                  "kitchen vs in a garage.",
    },
    "Chinatown": {
        "role": "main", "label_map": None,
        "domain": "24 hourly pedestrian counts at one location in Melbourne; weekday "
                  "vs weekend.",
    },
    "Wafer": {
        "role": "main", "label_map": None,
        "domain": "one in-line process-control sensor during semiconductor wafer "
                  "fabrication; normal vs abnormal wafer.",
    },
    "Earthquakes": {
        "role": "main", "label_map": None,
        "domain": "hourly averaged seismic readings; the positive class is a major "
                  "event (magnitude above 5) not preceded by another major event, "
                  "the negative class is background activity.",
    },
    "Lightning2": {
        "role": "main", "label_map": None,
        "domain": "power density of a lightning event recorded by the FORTE satellite; "
                  "cloud-to-ground vs intra-cloud lightning.",
    },
    "FordA": {
        "role": "main", "label_map": None,
        "domain": "engine noise measurements; a certain engine symptom is present or "
                  "absent.",
    },
    # ---------------- spectra ----------------
    "Coffee": {
        "role": "main", "label_map": None,
        "domain": "FTIR spectrum of coffee beans (x-axis is wavenumber, not time); "
                  "Arabica vs Robusta.",
    },
    "Strawberry": {
        "role": "main", "label_map": None,
        "domain": "FTIR spectrum of fruit purees (x-axis is wavenumber); strawberry "
                  "purees vs non-strawberry purees.",
    },
    "Ham": {
        "role": "main", "label_map": None,
        "domain": "spectrum of dry-cured ham samples (x-axis is wavelength); Spanish "
                  "vs French ham.",
    },
    # ---------------- shape outlines ----------------
    "Yoga": {
        "role": "main", "label_map": None,
        "domain": "outline of a person in a yoga pose converted to a 1-D distance "
                  "profile; male vs female actor.",
    },
    # ---------------- synthetic sanity checks ----------------
    "CBF": {
        "role": "sanity", "label_map": None,
        "domain": "synthetic Cylinder-Bell-Funnel data: noise plus one event that is a "
                  "plateau (cylinder), a linearly rising ramp that drops (bell), or a "
                  "sudden jump that decays linearly (funnel).",
    },
    "TwoPatterns": {
        "role": "sanity", "label_map": None,
        "domain": "synthetic data with two embedded step patterns, each going up-down "
                  "or down-up; the class is the ordered pair of patterns.",
    },
}

# =====================================================================
# Revision extension (role "ext"): stratified over UCR problem types and
# series lengths, including long series (>= 1000 points) that stress the
# 64-point compression of the prompt. Run with XAI_DATASETS=ext.
# =====================================================================
_EXT = {
    # simulated
    "SyntheticControl": "synthetic control-chart series; the six classes are normal, cyclic, "
                        "increasing trend, decreasing trend, upward shift and downward shift.",
    "Trace": "synthetic transients that simulate instrumentation failures in a nuclear power "
             "plant; the four classes differ in the shape and timing of the transient.",
    "ShapeletSim": "synthetic random-noise series; in one class a short fixed shape "
                   "(shapelet) is embedded at a random position, the other class is noise only.",
    "Mallat": "synthetic piecewise signals from Mallat's wavelet test set; the eight classes "
              "differ in local events at different positions of a long series.",
    # image outlines (1-D distance profiles)
    "ArrowHead": "outline of a stone projectile point (arrowhead) converted to a 1-D distance "
                 "profile; the three classes are Avonlea, Clovis and Mix types.",
    "BeetleFly": "outline of an insect image converted to a 1-D distance profile; beetle vs fly.",
    "BirdChicken": "outline of an animal image converted to a 1-D distance profile; bird vs chicken.",
    "Herring": "outline of a herring otolith (ear bone) converted to a 1-D distance profile; "
               "the two classes are two herring stocks.",
    "DistalPhalanxOutlineCorrect": "outline of a distal phalanx bone from a hand X-ray as a 1-D "
                                   "profile; the class is whether the automatic outline is "
                                   "correct or incorrect.",
    "Plane": "outline of an aircraft silhouette converted to a 1-D distance profile; seven "
             "aircraft types.",
    # sensors
    "MoteStrain": "humidity/temperature readings from wireless sensor motes; the class is which "
                  "of two motes recorded the series.",
    "StarLightCurves": "brightness of a star over time (light curve); the three classes are "
                       "Cepheid, RR Lyrae and eclipsing binary stars.",
    "Lightning7": "power density of a lightning event recorded by the FORTE satellite; seven "
                  "types of lightning.",
    # devices
    "RefrigerationDevices": "one day of household electricity use sampled every 2 minutes; "
                            "fridge/freezer, refrigerator or upright freezer.",
    "SmallKitchenAppliances": "one day of household electricity use sampled every 2 minutes; "
                              "kettle, microwave or toaster.",
    "ScreenType": "one day of household electricity use sampled every 2 minutes; the device is "
                  "a CRT, LCD or LED screen.",
    "HouseTwenty": "electricity consumption recorded in one house; the class is whether the "
                   "series is the aggregate household load or the load of the washing machine "
                   "and tumble dryer.",
    # ECG / physiology
    "ECG5000": "one heartbeat from a long ECG recording of a patient with heart failure; five "
               "heartbeat classes (normal and four abnormal types).",
    "CinCECGTorso": "ECG recorded with multiple torso-surface electrodes; the four classes are "
                    "four different people.",
    "SemgHandGenderCh2": "surface EMG of the forearm during hand movements; male vs female "
                         "subject.",
    "InsectEPGRegularTrain": "electrical penetration graph (voltage) of an insect feeding on a "
                             "plant; three feeding behaviours.",
    # spectra
    "OliveOil": "FTIR spectrum of extra-virgin olive oil (x-axis is wavenumber); four countries "
                "of origin.",
    "Beef": "spectrum of beef samples (x-axis is wavenumber); pure beef and four types of "
            "adulteration.",
}
for _k, _v in _EXT.items():
    DATASETS.setdefault(_k, {"role": "ext", "label_map": None, "domain": _v})


def dataset_names(role=None):
    return [k for k, v in DATASETS.items() if role is None or v["role"] == role]


def class_names(dset_name, raw_labels):
    """Map raw UCR labels to display names (neutral unless label_map verified)."""
    info = DATASETS.get(dset_name, {})
    lm = info.get("label_map") or {}
    return [lm.get(str(l), f"class {l}") for l in raw_labels]


def domain_text(dset_name):
    return DATASETS.get(dset_name, {}).get("domain", "a univariate time series.")
