"""Which slopes make up each map, and how far to push them towards SSX proportions.

`main` / `alts` are OpenStreetMap way ids (see source/geilo_osm.json); ways in one
list are joined end to end. Runs are shaped in this order, earlier ones win where
they meet, so list a run before the ones that branch off it. `xy` and `z` scale the real terrain: SSX courses are
wider, longer and steeper than a Norwegian family resort.
"""
CELL = 2  # real metres between height samples

AREAS = {
    "geilohovda": {
        "title": "Geilohovda Blackout", "difficulty": "Hard",
        "bbox": (60.5310, 8.1700, 60.5440, 8.2160),
        "main": [99731175, 99731149],                      # slope 26
        "alts": {"slope21": [99731179], "slope23_black": [99731183], "slope22": [990457227]},   # 22 and 23 branch off 21
        "xy": 2.0, "z": 2.5, "kickers": 6, "rails": 6, "pipe": None,
    },
    "vestlia": {
        "title": "Vestlia Forest Run", "difficulty": "Medium",
        "bbox": (60.5095, 8.1900, 60.5230, 8.2130),
        "main": [574089402],                               # 59 Asleløypa
        "alts": {"hallingen58": [574089403], "geiloparken55": [574089401, 574089400]},
        "xy": 2.0, "z": 2.8, "kickers": 7, "rails": 7, "pipe": ("geiloparken55", 0.10, 0.42),
    },
    "havsdalen": {
        "title": "Havsdalen Highland", "difficulty": "Medium",
        "bbox": (60.5435, 8.1770, 60.5570, 8.2060),
        "main": [1007026041],                              # slope 47
        "alts": {"slope48": [1007026043], "slope45": [1007026042]},
        "xy": 2.0, "z": 3.4, "kickers": 7, "rails": 6, "pipe": None,
    },
    "kikut": {
        "title": "Kikut Park Session", "difficulty": "Easy",
        "bbox": (60.5050, 8.2010, 60.5175, 8.2310),
        "main": [574089393],                               # 65 Toneløypa, the real snow park
        "alts": {"kikutloypa68": [574089394], "eventyrloypa66": [1020111602]},
        "xy": 2.0, "z": 4.0, "kickers": 8, "rails": 9, "pipe": ("main", 0.52, 0.70),
    },
}

# Extra terrain around the resort, only used for the distant mountains
BACKDROP = {"center": (60.53, 8.20), "radius": 8000, "cell": 50}
