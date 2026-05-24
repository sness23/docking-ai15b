"""Static reference data: HET codes that are *not* drug-like ligands.

A ``formula_weight > 100 Da`` filter alone admits buffers, cryoprotectants,
sugars and polyatomic ions. These sets let the curation stage discard the
obvious crystallisation artifacts before the pharmacophore is built.
"""

# Solvent.
WATER_CODES = frozenset({"HOH", "DOD", "WAT"})

# Monatomic and small polyatomic ions / simple inorganics.
ION_CODES = frozenset(
    {
        "NA", "K", "MG", "CA", "ZN", "MN", "FE", "FE2", "CU", "CU1", "NI",
        "CO", "3CO", "CD", "HG", "CL", "BR", "IOD", "F", "SR", "CS", "RB",
        "BA", "AU", "PT", "AG", "PB", "LI", "AL", "GA", "XE", "KR", "NH4",
        "SO4", "PO4", "PO3", "NO3", "NO2", "SCN", "AZI", "CN", "BO3", "BF4",
        "PER", "OH", "O", "OXY", "SO3", "SO2", "CO3", "CO2", "VO4", "WO4",
        "MOO", "TL", "YT3", "SM", "EU3", "GD3", "TB",
    }
)

# Buffers, cryoprotectants, detergents, PEGs, common additives and the most
# frequent crystallographic sugars (glycosylation, not the ligand of interest).
ARTIFACT_CODES = frozenset(
    {
        # polyols / cryoprotectants
        "GOL", "EDO", "PGO", "PGE", "PG0", "PG4", "PG5", "PG6", "1PE", "2PE",
        "P6G", "7PE", "12P", "15P", "MPD", "BU3", "BU1", "DIO", "TRT",
        "PEG", "PE3", "PE4", "PE5", "PE8", "XPE", "P33", "P4C", "MRD",
        # buffers
        "MES", "EPE", "TRS", "BTB", "MPO", "BIS", "B3P", "CIT", "FLC", "PEP",
        "ACT", "ACY", "FMT", "EDT", "CAC", "TAR", "TLA", "MLA", "MLI", "MLT",
        "IPA", "PYR", "ACN", "CCN", "DMS", "DMF", "EOH", "MOH", "TFA", "URE",
        "IMD", "BME", "DTT", "DTV", "DTU", "MB3", "SIN", "SCN", "GAI", "OXL",
        "NHE", "BEZ", "PLM", "MYR", "144", "HED", "TCE", "CYN",
        # sugars (glycans, cryo-sugars)
        "NAG", "NDG", "BMA", "MAN", "BGC", "GLC", "GAL", "GLA", "FUC", "FUL",
        "XYS", "XYP", "SIA", "SUC", "TRE", "MAL", "LAT", "RAM", "A2G",
        # lipids / detergents
        "LDA", "LMT", "DDQ", "OLC", "OLA", "PEE", "PCW", "BOG", "C8E", "HTG",
        "12P", "SOG", "PX4", "F09", "LI1",
        # generic placeholders
        "UNK", "UNL", "UNX", "DUM",
    }
)

# Everything that is definitely not a candidate small-molecule ligand.
NON_LIGAND_CODES = WATER_CODES | ION_CODES | ARTIFACT_CODES

# RDKit feature family -> short pharmacophore code (LigandScout / general use).
FAMILY_CODE = {
    "Donor": "HBD",
    "Acceptor": "HBA",
    "Aromatic": "AR",
    "Hydrophobe": "H",
    "LumpedHydrophobe": "H",
    "PosIonizable": "PI",
    "NegIonizable": "NI",
    "ZnBinder": "ZN",
}

# Family -> display colour, reused by the PyMOL exporter.
FAMILY_COLOR = {
    "Donor": "blue",
    "Acceptor": "red",
    "Aromatic": "orange",
    "Hydrophobe": "yellow",
    "LumpedHydrophobe": "yellow",
    "PosIonizable": "cyan",
    "NegIonizable": "salmon",
    "ZnBinder": "purple",
}
