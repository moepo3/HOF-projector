"""
constants.py

Shared reference data used across multiple pipeline scripts.
Centralizing here avoids duplication between features.py, ingest.py, and classifier.py.
"""

# Accolade weights — reflect approximate HOF relevance.
# MVP and Finals MVP are the most predictive single-season signals;
# All-Star is common enough to need lower weight.
AWARD_WEIGHTS = {
    "MVP":          10.0,
    "Finals_MVP":    7.0,
    "DPOY":          5.0,
    "Scoring_Champ": 3.0,
    "ROY":           2.0,
    "All_NBA_1":     5.0,
    "All_NBA_2":     3.0,
    "All_NBA_3":     1.5,
    "All_Defense_1": 3.0,
    "All_Defense_2": 1.5,
    "All_Star":      1.0,
}

# Every NBA champion by season — maps season year to team abbreviation.
# Used to compute championship scores (features.py) and ring quality (classifier.py).
NBA_CHAMPIONS = {
    1947: "PHW", 1948: "BAL", 1949: "MNL", 1950: "MNL", 1951: "ROC",
    1952: "MNL", 1953: "MNL", 1954: "MNL", 1955: "SYR", 1956: "PHW",
    1957: "BOS", 1958: "STL", 1959: "BOS", 1960: "BOS", 1961: "BOS",
    1962: "BOS", 1963: "BOS", 1964: "BOS", 1965: "BOS", 1966: "BOS",
    1967: "PHW", 1968: "BOS", 1969: "BOS", 1970: "NYK", 1971: "MIL",
    1972: "LAL", 1973: "NYK", 1974: "BOS", 1975: "GSW", 1976: "BOS",
    1977: "POR", 1978: "WSB", 1979: "SEA", 1980: "LAL", 1981: "BOS",
    1982: "LAL", 1983: "PHI", 1984: "BOS", 1985: "LAL", 1986: "BOS",
    1987: "LAL", 1988: "LAL", 1989: "DET", 1990: "DET", 1991: "CHI",
    1992: "CHI", 1993: "CHI", 1994: "HOU", 1995: "HOU", 1996: "CHI",
    1997: "CHI", 1998: "CHI", 1999: "SAS", 2000: "LAL", 2001: "LAL",
    2002: "LAL", 2003: "SAS", 2004: "DET", 2005: "SAS", 2006: "MIA",
    2007: "SAS", 2008: "BOS", 2009: "LAL", 2010: "LAL", 2011: "DAL",
    2012: "MIA", 2013: "MIA", 2014: "SAS", 2015: "GSW", 2016: "CLE",
    2017: "GSW", 2018: "GSW", 2019: "TOR", 2020: "LAL", 2021: "MIL",
    2022: "GSW", 2023: "DEN", 2024: "BOS",
}

# Finals loser by season — used to look up opponent strength for ring quality scoring.
# Ring quality rewards beating a strong opponent, not just winning.
FINALS_OPPONENTS = {
    1947: "CHI", 1948: "PHW", 1949: "WSC", 1950: "SYR", 1951: "NYK",
    1952: "NYK", 1953: "NYK", 1954: "SYR", 1955: "FTW", 1956: "FTW",
    1957: "STL", 1958: "BOS", 1959: "MNL", 1960: "STL", 1961: "STL",
    1962: "LAL", 1963: "LAL", 1964: "SFW", 1965: "LAL", 1966: "LAL",
    1967: "SFW", 1968: "LAL", 1969: "LAL", 1970: "LAL", 1971: "BAL",
    1972: "NYK", 1973: "LAL", 1974: "MIL", 1975: "WSB", 1976: "PHO",
    1977: "PHI", 1978: "SEA", 1979: "WSB", 1980: "PHI", 1981: "HOU",
    1982: "PHI", 1983: "LAL", 1984: "LAL", 1985: "BOS", 1986: "HOU",
    1987: "BOS", 1988: "DET", 1989: "LAL", 1990: "POR", 1991: "LAL",
    1992: "POR", 1993: "PHO", 1994: "NYK", 1995: "ORL", 1996: "SEA",
    1997: "UTA", 1998: "UTA", 1999: "NYK", 2000: "IND", 2001: "PHI",
    2002: "NJN", 2003: "NJN", 2004: "LAL", 2005: "DET", 2006: "DAL",
    2007: "CLE", 2008: "LAL", 2009: "ORL", 2010: "BOS", 2011: "MIA",
    2012: "OKC", 2013: "SAS", 2014: "MIA", 2015: "CLE", 2016: "GSW",
    2017: "CLE", 2018: "CLE", 2019: "GSW", 2020: "MIA", 2021: "PHO",
    2022: "BOS", 2023: "MIA", 2024: "DAL",
}

# Finals MVP winners by season, mapped to BBref player_id.
# Award begins in 1969 (Jerry West, the only winner from the losing team).
FINALS_MVP = {
    1969: "westje01",   1970: "reedwi01",   1971: "abdulka01",
    1972: "chambwi01",  1973: "reedwi01",   1974: "cowenda01",
    1975: "barryri01",  1976: "whitejo01",  1977: "waltobi01",
    1978: "unselde01",  1979: "johnsde02",  1980: "johnsma02",
    1981: "maxwece01",  1982: "johnsma02",  1983: "malonmo01",
    1984: "birdla01",   1985: "abdulka01",  1986: "birdla01",
    1987: "johnsma02",  1988: "worthja01",  1989: "thomais02",
    1990: "thomais02",  1991: "jordami01",  1992: "jordami01",
    1993: "jordami01",  1994: "olajuha01",  1995: "olajuha01",
    1996: "jordami01",  1997: "jordami01",  1998: "jordami01",
    1999: "duncati01",  2000: "onealsh01",  2001: "onealsh01",
    2002: "onealsh01",  2003: "duncati01",  2004: "chaunde01",
    2005: "duncati01",  2006: "wadedw01",   2007: "parketo01",
    2008: "piercpa01",  2009: "bryanko01",  2010: "bryanko01",
    2011: "nowitdi01",  2012: "jamesle01",  2013: "jamesle01",
    2014: "leonaka01",  2015: "iguodan01",  2016: "jamesle01",
    2017: "duranke01",  2018: "duranke01",  2019: "leonaka01",
    2020: "jamesle01",  2021: "antetgi01",  2022: "curryst01",
    2023: "jokicni01",  2024: "tatumja01",
}
