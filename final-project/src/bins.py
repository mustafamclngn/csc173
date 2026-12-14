# 3 bins based on RA 9003 (no special waste in the datasets)
BINS = ["recyclable", "biodegradable", "residual"]

BIN_TIPS = {
    "recyclable": "Rinse and dry it, then put it in the recyclables bin.",
    "biodegradable": "Food and plant waste: compost bin.",
    "residual": "Not recyclable (wrappers, sachets, foam): residual bin.",
}

# BGR colors for opencv
BIN_COLORS = {
    "recyclable": (230, 120, 0),
    "biodegradable": (60, 170, 60),
    "residual": (90, 90, 90),
}

# dataset class -> bin, None means ignore
CLASS_TO_BIN = {
    # TACO
    "aluminium foil": "recyclable",
    "bottle cap": "recyclable",
    "bottle": "recyclable",
    "broken glass": "recyclable",
    "can": "recyclable",
    "carton": "recyclable",
    "paper": "recyclable",
    "plastic container": "recyclable",
    "pop tab": "recyclable",
    "cigarette": "residual",
    "cup": "residual",
    "lid": "residual",
    "other litter": "residual",
    "other plastic": "residual",
    "plastic bag - wrapper": "residual",
    "straw": "residual",
    "styrofoam piece": "residual",
    "unlabeled litter": None,
    # Mendeley
    "biodegradable": "biodegradable",
    "cardboard": "recyclable",
    "glass": "recyclable",
    "metal": "recyclable",
    "plastic": "recyclable",
}


def bin_of(class_name):
    key = class_name.strip().lower()
    if key not in CLASS_TO_BIN:
        raise KeyError(f"Unknown class '{class_name}'. Add it to CLASS_TO_BIN in bins.py.")
    return CLASS_TO_BIN[key]
