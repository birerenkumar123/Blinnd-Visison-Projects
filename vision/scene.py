from collections import Counter

def describe_detections(detections):
    if not detections:
        return "No known objects were detected."
    counts = Counter(item["object"] for item in detections)
    parts = [f"{count} {name}{'s' if count > 1 and not name.endswith('s') else ''}" for name, count in counts.items()]
    return "The model detected " + ", ".join(parts) + " in the image."

def estimate_distance(detections):
    """A deliberately rough size heuristic, not physical depth estimation."""
    output = []
    for item in detections:
        width = item.get("box_width_px", 0)
        # Placeholder scale assumption for a passenger car; not valid for arbitrary classes.
        if item["object"] in {"car", "truck", "bus", "motorcycle", "bicycle", "person"} and width > 0:
            rough = round(1200 / width, 1)
            label = "very rough relative estimate"
        else:
            rough = None
            label = "not estimated"
        output.append({
            "object": item["object"],
            "confidence": item["confidence"],
            "rough_relative_value": rough,
            "interpretation": label
        })
    return output
