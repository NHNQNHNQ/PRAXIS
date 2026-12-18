"""Domain identifiers and display names, independent of knowledge content."""

DOMAINS: tuple[str, ...] = (
    "cell", "crispr", "cryo", "dock", "drug", "enzyme", "immuno",
    "md", "microbiome", "omics", "pharma", "protein", "synth",
)

DOMAIN_NAMES: dict[str, str] = {
    "cell": "Cell Biology",
    "crispr": "CRISPR",
    "cryo": "Cryo-EM",
    "dock": "Molecular Docking",
    "drug": "Drug Discovery",
    "enzyme": "Enzymology",
    "immuno": "Immunology",
    "md": "Molecular Dynamics",
    "microbiome": "Microbiome",
    "omics": "Omics",
    "pharma": "Pharmacology",
    "protein": "Protein Science",
    "synth": "Synthetic Biology",
}
