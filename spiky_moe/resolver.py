"""Map any user-described specialty into a weighted blend across the 28-Specialty Atlas + related fields."""
from __future__ import annotations

import re
from collections import defaultdict

# Keywords / synonyms per canonical Atlas specialty
SPECIALTY_KEYWORDS: dict[str, list[str]] = {
    "molecular_biology": [
        "molecular biology", "biology", "genetics", "genomics", "crispr", "rna", "dna",
        "transcription", "protein", "proteomics", "cell biology", "structural biology", "cryo-em", "biochemistry",
    ],
    "immunology": [
        "immunology", "immune", "immunotherapy", "cytokine", "antibody", "antibodies", "car-t",
        "t-cell", "b-cell", "autoimmune", "inflammation", "vaccine", "microbiology", "virology",
    ],
    "neuroscience": [
        "neuroscience", "neuro", "brain", "synaptic", "neurodegeneration", "alzheimer", "parkinson",
        "cns", "psychiatry", "neurology", "cognitive", "neuroimaging",
    ],
    "pharmacology": [
        "pharmacology", "pharma", "gpcr", "receptor", "adenosine", "pharmacokinetics", "pharmacodynamics",
        "pk/pd", "adme", "toxicology", "tox", "drug", "agonist", "antagonist", "ki", "ic50", "dose",
    ],
    "medicinal_chemistry": [
        "medicinal chemistry", "medchem", "sar", "drug design", "lead optimization", "small molecule",
        "inhibitor", "ligand", "docking", "chemoinformatics", "screening",
    ],
    "ophthalmology": [
        "ophthalmology", "ophtho", "eye", "ocular", "cornea", "corneal", "retina", "retinal",
        "glaucoma", "keratitis", "dry eye", "uveitis", "cataract", "macular", "vision",
    ],
    "oncology": [
        "oncology", "cancer", "tumor", "oncologic", "checkpoint", "chemotherapy", "hematology",
        "melanoma", "leukemia", "metastasis", "adc", "bispecific",
    ],
    "clinical_medicine": [
        "medicine", "clinical", "medical", "doctor", "physician", "cardiology", "internal medicine",
        "infectious disease", "nephrology", "endocrinology", "pulmonology", "gastroenterology",
        "dermatology", "surgery", "pathology", "diagnostics",
    ],
    "epidemiology_biostats": [
        "epidemiology", "biostatistics", "biostats", "statistics", "clinical trial", "clinical trials",
        "survival analysis", "causal inference", "power calculation", "randomized", "meta-analysis",
    ],
    "organic_chemistry": [
        "organic chemistry", "organic", "synthesis", "catalysis", "organometallic", "stereochemistry",
        "polymerization", "reaction mechanism", "chemistry",
    ],
    "physical_analytical_chem": [
        "physical chemistry", "analytical chemistry", "chemistry", "spectroscopy", "nmr", "hplc",
        "lc-ms", "mass spectrometry", "chromatography", "thermodynamics", "kinetics", "electrochemistry", "dft",
    ],
    "physics_quantum_condmat": [
        "physics", "quantum", "condensed matter", "superconductivity", "statistical mechanics",
        "hamiltonian", "particle physics", "astrophysics", "relativity", "field theory",
    ],
    "physics_optics_biophysics": [
        "optics", "photonics", "laser", "biophysics", "microscopy", "fluorescence", "interferometry",
        "imaging", "soft matter", "acoustics", "physics",
    ],
    "materials_science": [
        "materials", "materials science", "battery", "batteries", "electrolyte", "semiconductor",
        "polymer", "nanomaterial", "metallurgy", "ceramic", "crystal", "solid-state", "solar",
    ],
    "bioengineering": [
        "bioengineering", "biomedical engineering", "tissue engineering", "hydrogel", "medical device",
        "biosensor", "prosthetics", "biomaterials", "biomechanics", "synthetic biology", "engineering",
    ],
    "electrical_robotics_eng": [
        "electrical engineering", "electronics", "signal processing", "control theory", "robotics",
        "embedded", "fpga", "asic", "chip", "hardware", "rf", "wireless", "autonomous", "engineering",
    ],
    "mechanical_aero_eng": [
        "mechanical engineering", "aerospace", "fluid dynamics", "cfd", "propulsion", "rocket",
        "thermodynamics", "structural", "cad", "fea", "mechatronics", "engineering",
    ],
    "pure_applied_math": [
        "math", "mathematics", "calculus", "pde", "ode", "algebra", "topology", "probability",
        "optimization", "numerical", "linear algebra", "geometry", "combinatorics", "proof", "lean",
    ],
    "computer_science_systems": [
        "computer science", "cs", "coding", "programming", "software", "systems", "compiler",
        "kernel", "metal", "cuda", "gpu", "distributed", "database", "rust", "zig", "c++", "python",
        "algorithms", "operating systems", "networking",
    ],
    "ai_machine_learning": [
        "ai", "machine learning", "ml", "deep learning", "llm", "transformer", "quantization",
        "moe", "reinforcement learning", "neural network", "inference", "training", "vision",
    ],
    "drug_development_cmc": [
        "drug development", "cmc", "formulation", "cgmp", "gmp", "glp", "stability", "ich",
        "cdmo", "cro", "preclinical", "biologics manufacturing", "sterile", "assay",
    ],
    "fda_pharma_regulation": [
        "fda", "ema", "regulatory", "regulation", "pharma regulation", "ind", "nda", "bla",
        "505(b)(2)", "orphan drug", "breakthrough", "fast track", "pre-ind", "compliance", "clinical hold",
    ],
    "patent_law_ip": [
        "patent", "patent law", "ip", "intellectual property", "uspto", "epo", "pct", "hatch-waxman",
        "orange book", "claim construction", "fto", "freedom to operate", "ipr", "ptab", "prior art",
    ],
    "corporate_contract_law": [
        "corporate law", "law", "legal", "contract", "contracts", "m&a law", "delaware", "fiduciary",
        "securities law", "licensing agreement", "antitrust", "governance", "litigation",
    ],
    "biotech_pharma_finance": [
        "pharma financing", "biotech finance", "venture capital", "vc", "term sheet", "rnpv",
        "licensing deal", "royalty", "milestones", "sbir", "sttr", "biotech investing", "series a",
    ],
    "quant_finance_markets": [
        "quant", "quant finance", "quantitative finance", "derivatives", "options", "black-scholes",
        "trading", "portfolio", "risk", "hedge fund", "fixed income", "stochastic", "markets", "finance",
    ],
    "corporate_finance_acct": [
        "finance", "corporate finance", "dcf", "wacc", "valuation", "accounting", "gaap", "ebitda",
        "lbo", "m&a", "balance sheet", "10-k", "capital structure", "private equity",
    ],
    "business_strategy_ops": [
        "business", "strategy", "startup", "founder", "commercialization", "pricing", "reimbursement",
        "heor", "market access", "go-to-market", "gtm", "operations", "management", "economics",
    ],
    # Full ABMS Clinical Medical & Surgical Specialties
    "plastic_reconstructive_surgery": [
        "plastic surgery", "reconstructive", "microsurgery", "free flap", "craniofacial", "burn surgery",
        "oculoplastics", "hand surgery", "aesthetic surgery", "wound closure", "skin graft",
    ],
    "radiology_imaging": [
        "radiology", "imaging", "mri", "ct scan", "pet scan", "ultrasound", "neuroradiology",
        "interventional radiology", "mammography", "fluoroscopy", "x-ray", "radiologist",
    ],
    "rheumatology": [
        "rheumatology", "rheumatoid", "lupus", "sle", "vasculitis", "scleroderma", "sjogren",
        "ankylosing spondylitis", "gout", "dmard", "autoimmune rheumatology", "arthritis",
    ],
    "cardiology": [
        "cardiology", "cardiac", "heart", "heart failure", "atrial fibrillation", "arrhythmia",
        "coronary", "echocardiography", "interventional cardiology", "electrophysiology", "valvular",
    ],
    "dermatology": [
        "dermatology", "dermatopathology", "skin", "psoriasis", "eczema", "atopic dermatitis",
        "cutaneous", "melanoma", "basal cell", "squamous cell", "mohs",
    ],
    "endocrinology": [
        "endocrinology", "endocrine", "diabetes", "insulin", "thyroid", "pituitary", "adrenal",
        "osteoporosis", "metabolic", "hormone", "glp-1",
    ],
    "gastroenterology_hepatology": [
        "gastroenterology", "hepatology", "gi", "liver", "ibd", "crohn", "ulcerative colitis",
        "cirrhosis", "hepatitis", "endoscopy", "colonoscopy", "pancreas",
    ],
    "pulmonology_critical_care": [
        "pulmonology", "pulmonary", "critical care", "icu", "ards", "ventilator", "asthma",
        "copd", "interstitial lung", "sepsis", "respiratory",
    ],
    "nephrology": [
        "nephrology", "renal", "kidney", "ckd", "aki", "glomerulonephritis", "dialysis",
        "electrolytes", "acid-base", "hypertension",
    ],
    "infectious_disease": [
        "infectious disease", "antimicrobial", "antibiotic", "antifungal", "antiviral", "hiv",
        "tuberculosis", "fungal", "bacterial", "parasitic", "stewardship",
    ],
    "hematology": [
        "hematology", "coagulation", "thrombosis", "anemia", "sickle cell", "leukemia", "lymphoma",
        "myeloma", "bone marrow", "platelet", "hemostasis",
    ],
    "general_vascular_surgery": [
        "general surgery", "vascular surgery", "surgery", "surgeon", "trauma surgery", "aneurysm",
        "laparoscopic", "surgical oncology", "hernia", "bypass",
    ],
    "orthopedic_surgery": [
        "orthopedic", "orthopedics", "orthopedic surgery", "arthroplasty", "joint replacement",
        "fracture", "spine surgery", "sports medicine", "musculoskeletal", "acl",
    ],
    "neurology": [
        "neurology", "neurologist", "stroke", "thrombectomy", "epilepsy", "seizure",
        "multiple sclerosis", "parkinson", "neuromuscular", "migraine", "dementia",
    ],
    "psychiatry": [
        "psychiatry", "psychiatrist", "psychopharmacology", "depression", "schizophrenia",
        "bipolar", "anxiety", "addiction", "mental health",
    ],
    "pediatrics_obgyn": [
        "pediatrics", "pediatric", "neonatology", "obgyn", "ob/gyn", "obstetrics", "gynecology",
        "maternal-fetal", "pregnancy", "preeclampsia", "congenital",
    ],
    "emergency_anesthesiology": [
        "emergency medicine", "anesthesiology", "anesthesia", "resuscitation", "airway",
        "perioperative", "er", "ed", "pain medicine", "acute care",
    ],
    "pathology_lab_medicine": [
        "pathology", "histopathology", "pathologist", "immunohistochemistry", "biopsy",
        "cytology", "laboratory medicine", "molecular diagnostics",
    ],
    "urology_ent": [
        "urology", "urologic", "prostate", "ent", "otolaryngology", "head and neck",
        "cochlear", "sinusitis", "laryngology",
    ],
}

# Umbrella presets so broad phrases like "all science", "all medicine", or "doctor" work effortlessly
UMBRELLA_PRESETS: dict[str, list[str]] = {
    "all medicine": [
        "ophthalmology", "oncology", "immunology", "clinical_medicine", "pharmacology",
        "plastic_reconstructive_surgery", "radiology_imaging", "rheumatology", "cardiology",
        "dermatology", "endocrinology", "gastroenterology_hepatology", "pulmonology_critical_care",
        "nephrology", "infectious_disease", "hematology", "general_vascular_surgery",
        "orthopedic_surgery", "neurology", "psychiatry", "pediatrics_obgyn",
        "emergency_anesthesiology", "pathology_lab_medicine", "urology_ent",
    ],
    "physician": [
        "clinical_medicine", "pharmacology", "cardiology", "pulmonology_critical_care",
        "infectious_disease", "endocrinology", "nephrology", "gastroenterology_hepatology",
        "hematology", "oncology", "rheumatology", "neurology", "radiology_imaging",
        "emergency_anesthesiology", "pathology_lab_medicine",
    ],
    "doctor": [
        "clinical_medicine", "pharmacology", "cardiology", "pulmonology_critical_care",
        "infectious_disease", "endocrinology", "nephrology", "gastroenterology_hepatology",
        "hematology", "oncology", "rheumatology", "neurology", "radiology_imaging",
        "emergency_anesthesiology", "pathology_lab_medicine",
    ],
    "all science": [
        "molecular_biology", "immunology", "neuroscience", "pharmacology", "medicinal_chemistry",
        "clinical_medicine", "organic_chemistry", "physical_analytical_chem",
        "physics_quantum_condmat", "physics_optics_biophysics", "materials_science",
        "bioengineering", "electrical_robotics_eng", "mechanical_aero_eng", "pure_applied_math",
    ],
    "science": [
        "molecular_biology", "pharmacology", "clinical_medicine", "organic_chemistry",
        "physical_analytical_chem", "physics_quantum_condmat", "physics_optics_biophysics",
        "bioengineering", "pure_applied_math",
    ],
    "biotech": [
        "molecular_biology", "immunology", "pharmacology", "medicinal_chemistry",
        "drug_development_cmc", "fda_pharma_regulation", "patent_law_ip", "biotech_pharma_finance",
    ],
    "life sciences": [
        "molecular_biology", "immunology", "neuroscience", "pharmacology",
        "medicinal_chemistry", "clinical_medicine", "oncology", "epidemiology_biostats",
    ],
}

# Related-field adjacency graph: automatically gives a smooth precision halo to neighboring specialties!
RELATED_FIELDS: dict[str, list[str]] = {
    "molecular_biology": ["immunology", "medicinal_chemistry", "pharmacology", "oncology", "bioengineering"],
    "immunology": ["molecular_biology", "oncology", "pharmacology", "clinical_medicine"],
    "neuroscience": ["molecular_biology", "pharmacology", "clinical_medicine", "physics_optics_biophysics"],
    "pharmacology": ["medicinal_chemistry", "molecular_biology", "drug_development_cmc", "clinical_medicine", "organic_chemistry"],
    "medicinal_chemistry": ["organic_chemistry", "pharmacology", "physical_analytical_chem", "molecular_biology"],
    "ophthalmology": ["pharmacology", "clinical_medicine", "drug_development_cmc", "physics_optics_biophysics", "immunology"],
    "oncology": ["immunology", "molecular_biology", "clinical_medicine", "pharmacology", "epidemiology_biostats"],
    "clinical_medicine": ["pharmacology", "epidemiology_biostats", "immunology", "oncology", "ophthalmology"],
    "epidemiology_biostats": ["pure_applied_math", "clinical_medicine", "fda_pharma_regulation", "ai_machine_learning"],
    "organic_chemistry": ["medicinal_chemistry", "physical_analytical_chem", "materials_science", "drug_development_cmc"],
    "physical_analytical_chem": ["organic_chemistry", "physics_quantum_condmat", "materials_science", "drug_development_cmc"],
    "physics_quantum_condmat": ["pure_applied_math", "materials_science", "physical_analytical_chem", "physics_optics_biophysics"],
    "physics_optics_biophysics": ["physics_quantum_condmat", "bioengineering", "electrical_robotics_eng", "ophthalmology"],
    "materials_science": ["physical_analytical_chem", "physics_quantum_condmat", "mechanical_aero_eng", "organic_chemistry"],
    "bioengineering": ["molecular_biology", "materials_science", "mechanical_aero_eng", "electrical_robotics_eng", "clinical_medicine"],
    "electrical_robotics_eng": ["computer_science_systems", "pure_applied_math", "mechanical_aero_eng", "ai_machine_learning"],
    "mechanical_aero_eng": ["physics_quantum_condmat", "materials_science", "electrical_robotics_eng", "pure_applied_math"],
    "pure_applied_math": ["ai_machine_learning", "physics_quantum_condmat", "computer_science_systems", "quant_finance_markets", "epidemiology_biostats"],
    "computer_science_systems": ["ai_machine_learning", "electrical_robotics_eng", "pure_applied_math"],
    "ai_machine_learning": ["computer_science_systems", "pure_applied_math", "epidemiology_biostats"],
    "drug_development_cmc": ["fda_pharma_regulation", "pharmacology", "physical_analytical_chem", "medicinal_chemistry"],
    "fda_pharma_regulation": ["drug_development_cmc", "epidemiology_biostats", "patent_law_ip", "clinical_medicine"],
    "patent_law_ip": ["corporate_contract_law", "fda_pharma_regulation", "biotech_pharma_finance"],
    "corporate_contract_law": ["patent_law_ip", "corporate_finance_acct", "business_strategy_ops"],
    "biotech_pharma_finance": ["corporate_finance_acct", "fda_pharma_regulation", "patent_law_ip", "business_strategy_ops", "drug_development_cmc"],
    "quant_finance_markets": ["pure_applied_math", "corporate_finance_acct", "ai_machine_learning"],
    "corporate_finance_acct": ["biotech_pharma_finance", "quant_finance_markets", "business_strategy_ops", "corporate_contract_law"],
    "business_strategy_ops": ["corporate_finance_acct", "biotech_pharma_finance", "corporate_contract_law"],
    "plastic_reconstructive_surgery": ["general_vascular_surgery", "dermatology", "ophthalmology", "orthopedic_surgery", "bioengineering"],
    "radiology_imaging": ["oncology", "neurology", "cardiology", "orthopedic_surgery", "physics_optics_biophysics"],
    "rheumatology": ["immunology", "clinical_medicine", "dermatology", "nephrology", "pharmacology"],
    "cardiology": ["clinical_medicine", "pulmonology_critical_care", "general_vascular_surgery", "pharmacology", "radiology_imaging"],
    "dermatology": ["immunology", "pathology_lab_medicine", "plastic_reconstructive_surgery", "oncology", "rheumatology"],
    "endocrinology": ["clinical_medicine", "pharmacology", "molecular_biology", "nephrology", "cardiology"],
    "gastroenterology_hepatology": ["clinical_medicine", "oncology", "general_vascular_surgery", "immunology", "infectious_disease"],
    "pulmonology_critical_care": ["cardiology", "emergency_anesthesiology", "infectious_disease", "clinical_medicine", "nephrology"],
    "nephrology": ["clinical_medicine", "cardiology", "endocrinology", "rheumatology", "pharmacology"],
    "infectious_disease": ["immunology", "clinical_medicine", "pulmonology_critical_care", "pharmacology", "pathology_lab_medicine"],
    "hematology": ["oncology", "immunology", "pathology_lab_medicine", "clinical_medicine", "pharmacology"],
    "general_vascular_surgery": ["emergency_anesthesiology", "oncology", "plastic_reconstructive_surgery", "gastroenterology_hepatology", "cardiology"],
    "orthopedic_surgery": ["radiology_imaging", "plastic_reconstructive_surgery", "rheumatology", "bioengineering", "emergency_anesthesiology"],
    "neurology": ["neuroscience", "radiology_imaging", "psychiatry", "clinical_medicine", "pharmacology"],
    "psychiatry": ["neurology", "neuroscience", "pharmacology", "clinical_medicine"],
    "pediatrics_obgyn": ["clinical_medicine", "endocrinology", "infectious_disease", "molecular_biology", "emergency_anesthesiology"],
    "emergency_anesthesiology": ["pulmonology_critical_care", "cardiology", "general_vascular_surgery", "pharmacology", "neurology"],
    "pathology_lab_medicine": ["oncology", "hematology", "molecular_biology", "dermatology", "immunology"],
    "urology_ent": ["oncology", "general_vascular_surgery", "nephrology", "radiology_imaging", "ophthalmology"],
}


def resolve_specialty(
    query: str,
    available_specialties: list[str] | None = None,
    related_halo: float = 0.30,
) -> dict[str, float]:
    """Convert a natural-language specialty string into normalized Atlas weights summing to 1.0."""
    q_low = " " + re.sub(r"[^a-z0-9+/\-& ]+", " ", query.lower()) + " "
    scores: dict[str, float] = defaultdict(float)

    # 1. Exact specialty ID matches (highest weight)
    for spec in SPECIALTY_KEYWORDS:
        if spec in q_low or spec.replace("_", " ") in q_low:
            scores[spec] += 2.0

    # 2. Umbrella preset matches
    for phrase, members in UMBRELLA_PRESETS.items():
        if re.search(rf"\b{re.escape(phrase)}\b", q_low):
            for m in members:
                scores[m] += 1.0

    # 3. Keyword / synonym matches (longer multi-word phrases score higher)
    for spec, kws in SPECIALTY_KEYWORDS.items():
        for kw in kws:
            if re.search(rf"\b{re.escape(kw)}\b", q_low):
                scores[spec] += 1.5 if " " in kw else 1.0

    if not scores:
        raise ValueError(
            f"Could not match '{query}' to any Atlas specialty. "
            f"Run `spiky-moe atlas` to view all {len(SPECIALTY_KEYWORDS)} specialties, "
            f"or pass explicit specialty names."
        )

    # 4. Propagate related-field halo so neighboring disciplines stay sharp too!
    primary = dict(scores)
    if related_halo > 0.0:
        for spec, sc in primary.items():
            neighbors = RELATED_FIELDS.get(spec, [])
            if neighbors:
                per_neighbor = (sc * related_halo) / len(neighbors)
                for nb in neighbors:
                    scores[nb] += per_neighbor

    if available_specialties is not None:
        avail = set(available_specialties)
        scores = {k: v for k, v in scores.items() if k in avail and v > 0}

    total = sum(scores.values())
    return {k: v / total for k, v in sorted(scores.items(), key=lambda kv: -kv[1])}
