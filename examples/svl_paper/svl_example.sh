#!/bin/bash
set -e

BASE="$PWD"
PROJECT="${BASE}/synthetic"

DATASETS=(
    "${BASE}/synthetic_tomo1.tif"
    "${BASE}/synthetic_tomo2.tif"
)
MASKS=(
    "${BASE}/synthetic_ground_truth1.tif"
    "${BASE}/synthetic_ground_truth2.tif"
)

# Cross-scan matching
match_particles() {
    # Candidate selection
    python3 -m biomedisa.matching -pr="$PROJECT" -ze
    mpirun -np 12 python3 -m biomedisa.matching -pr="$PROJECT" -mp

    # Correspondence validation
    mpirun -np 2 python3 -m biomedisa.matching -pr="$PROJECT" -r

    # Extract validated particles and evaluate segmentation
    python3 -m biomedisa.matching -pr="$PROJECT" -lmp
    python3 -m biomedisa.matching -pr="$PROJECT" -md "${MASKS[@]}" -ma
}

# 1. Generate a foreground mask
python3 -m biomedisa.matching -pr="$PROJECT" \
    -d "${DATASETS[@]}" -cm=70

# 2. Initialize particle segmentation with SAM
SAM="${BASE}/sam_vit_l_0b3195.pth"

python3 -m biomedisa.matching -pr="$PROJECT" \
    -d "${DATASETS[@]}" -l -ptm="$SAM" -bs=512 -mps=480

match_particles

# 3. Generate training data from validated particles
LABELS=(
    "${PROJECT}/step=0/match1.nrrd"
    "${PROJECT}/step=0/match2.nrrd"
)

python3 -m biomedisa.matching -pr="$PROJECT" \
    -d "${DATASETS[@]}" -ld "${LABELS[@]}" -td

# 4. Train the SVL model
MODEL="${BASE}/svl_step1.h5"

python3 -m biomedisa.matching -pr="$PROJECT" \
    -d training_img.tif validation_img.tif \
    -ld training_labels.nrrd validation_labels.nrrd \
    -t -ptm="$MODEL"

# 5. Identify unresolved regions
python3 -m biomedisa.matching -pr="$PROJECT" \
    -d "${DATASETS[@]}" -pom --step=1 -mps=480

# 6. Segment and validate additional particles
python3 -m biomedisa.matching -pr="$PROJECT" \
    -d "${DATASETS[@]}" -l -ptm="$MODEL" -bs=512 -mps=480

match_particles
