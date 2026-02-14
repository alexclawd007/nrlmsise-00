"""Reference-style test cases adapted from nrlmsise-00_test.c.

These are handy input bundles for quick validation runs.
"""

from __future__ import annotations


def get_reference_cases():
    """Return 17 reference cases mirroring the C test driver."""
    cases = []
    for _ in range(17):
        cases.append(
            {
                "year": 0,
                "doy": 172,
                "sec": 29000.0,
                "alt_km": 400.0,
                "g_lat": 60.0,
                "g_long": -70.0,
                "lst": 16.0,
                "f107a": 150.0,
                "f107": 150.0,
                "ap": 4.0,
            }
        )

    cases[1]["doy"] = 81
    cases[2]["sec"] = 75000.0
    cases[2]["alt_km"] = 1000.0
    cases[3]["alt_km"] = 100.0
    cases[10]["alt_km"] = 0.0
    cases[11]["alt_km"] = 10.0
    cases[12]["alt_km"] = 30.0
    cases[13]["alt_km"] = 50.0
    cases[14]["alt_km"] = 70.0
    cases[16]["alt_km"] = 100.0
    cases[4]["g_lat"] = 0.0
    cases[5]["g_long"] = 0.0
    cases[6]["lst"] = 4.0
    cases[7]["f107a"] = 70.0
    cases[8]["f107"] = 180.0
    cases[9]["ap"] = 40.0

    return cases
