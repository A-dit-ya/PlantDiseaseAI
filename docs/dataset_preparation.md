# Dataset Preparation and Unification

## 1. Overview

PlantDiseaseAI uses a unified multi-source image dataset for plant disease classification. Instead of relying on a single dataset, the project combines images from three publicly available datasets:

- **PlantVillage**
- **PlantDoc**
- **PlantWild**

The objective of dataset unification is to create a consistent and reliable dataset containing images from different collection environments, plant species, disease categories, and image conditions.

The preparation pipeline includes:

1. Loading source dataset manifests.
2. Standardizing source metadata.
3. Harmonizing class labels using a unified taxonomy.
4. Calculating and reusing SHA-256 image hashes.
5. Detecting duplicate images across datasets and splits.
6. Resolving duplicate and label-conflict cases.
7. Filtering images based on training eligibility.
8. Generating unified dataset manifests.
9. Validating the final dataset.

The resulting dataset is used for training and evaluating the PlantDiseaseAI classification model.

---

## 2. Source Datasets

### 2.1 PlantVillage

PlantVillage provides a large collection of plant leaf images covering multiple crops and plant disease categories.

- Source records: **54,284**
- Used for: Plant disease and healthy leaf classification.
- Original dataset splits were retained through the existing training, validation, and test manifests.

### 2.2 PlantDoc

PlantDoc provides plant disease images collected under more varied and less controlled conditions.

- Source records: **2,555**
- Used for: Increasing image diversity and including images captured in more realistic environments.
- Existing split information from the prepared PlantDoc manifest was used.

### 2.3 PlantWild

PlantWild provides plant images collected in more natural environments.

- Source records: **18,542**
- Used for: Increasing visual diversity and improving the dataset's representation of real-world plant images.
- Existing split information was obtained from the `trainval.txt` file.

### 2.4 Source Dataset Summary

| Dataset | Source Records |
|---|---:|
| PlantVillage | 54,284 |
| PlantDoc | 2,555 |
| PlantWild | 18,542 |
| **Total** | **75,381** |

The three datasets differ in their original class names, image conditions, and dataset organization. Therefore, their metadata and labels required standardization before combining them.

---

## 3. Dataset Metadata Standardization

A common metadata structure was established to make records from the three source datasets compatible.

The unified dataset records important information such as:

- Image path
- SHA-256 hash
- Original dataset name
- Original class name
- Canonical class name
- Original split
- Resolved split
- Dataset provenance
- Duplicate-group information
- Eligibility and exclusion decisions

Original source labels were preserved so that the relationship between source labels and unified canonical labels could be traced.

The main metadata files include:

- `source_class_mapping.csv`
- `unified_manifest_candidates.csv`
- `unified_manifest_eligible.csv`
- `unified_class_mapping.json`
- `unified_taxonomy.json`

This standardization makes it possible to track the origin and processing decisions associated with each image.

---

## 4. Unified Taxonomy and Class Harmonization

One of the main challenges in combining multiple plant disease datasets is that the same disease may be represented using different class names.

For example, different datasets may use different naming conventions, abbreviations, or levels of specificity for similar plant disease categories.

To address this, a unified taxonomy was created.

### 4.1 Taxonomy Structure

The taxonomy contains the following categories:

| Category | Count |
|---|---:|
| Original source classes | 154 |
| Canonical classes | 111 |
| Confirmed alias classes | 18 |
| Review-required classes | 5 |
| Unknown or unspecified classes | 30 |
| Training-eligible classes | 76 |

The source class distribution was:

| Dataset | Source Classes |
|---|---:|
| PlantVillage | 38 |
| PlantDoc | 27 |
| PlantWild | 89 |
| **Total** | **154** |

### 4.2 Canonical Class Mapping

A canonical class system was introduced to standardize disease labels across datasets.

The mapping process distinguishes between:

- Confirmed equivalent labels that can be mapped to a common canonical class.
- Labels requiring further review before being merged.
- Unknown or unspecified labels that do not provide sufficient disease information.
- Source-specific labels that cannot be confidently mapped to an existing canonical class.

### 4.3 Conservative Label Harmonization

The taxonomy follows a conservative mapping policy to avoid introducing incorrect training labels.

Important rules include:

1. Labels are merged only when their equivalence is sufficiently established.
2. Uncertain disease-label equivalence is not assumed based only on similar wording.
3. Generic leaf labels are mapped to crop-specific unknown or unspecified categories rather than being treated as healthy.
4. Unknown or unspecified labels are excluded from the supervised disease/healthy classification targets until reviewed.
5. Unverified disease categories remain source-specific unless an explicitly reviewed alias rule exists.
6. Original source labels are preserved for traceability.

This approach helps reduce incorrect label merging and maintains the reliability of the training dataset.

---

## 5. Duplicate Detection and Conflict Resolution

Combining multiple datasets can introduce duplicate images. The same image may appear in more than one dataset or in different dataset splits.

If duplicates are not handled properly, identical images could appear in both training and evaluation data, resulting in data leakage and misleading evaluation results.

### 5.1 SHA-256 Hashing

SHA-256 hashing was used to identify exact duplicate image files.

Each image was associated with a hash value. Images having the same SHA-256 hash were grouped together.

The pipeline also reused previously calculated hashes where available to avoid unnecessary recalculation.

Hash statistics:

| Metric | Count |
|---|---:|
| Total source records | 75,381 |
| Records with valid hashes | 75,381 |
| Existing hashes reused | 911 |
| New hashes calculated | 20,186 |
| Unique hash groups | 74,906 |
| Cross-dataset duplicate groups | 108 |
| Cross-split duplicate groups | 203 |

SHA-256 matching identifies exact file duplicates. It does not guarantee detection of visually similar images that have been resized, compressed, cropped, or otherwise modified.

### 5.2 Duplicate-Group Analysis

Duplicate groups were analyzed using their:

- Dataset membership
- Original split assignments
- Source class labels
- Canonical class labels
- Label conflicts
- Cross-split occurrences

This helped identify duplicate groups that required exclusion or special handling.

### 5.3 Duplicate Issue Categories

The duplicate audit identified the following issue combinations:

| Issue Category | Duplicate Groups | Image Records |
|---|---:|---:|
| Label conflict only | 165 | 340 |
| Label conflict and split leakage | 142 | 311 |
| No flagged issue | 65 | 130 |
| Split leakage only | 61 | 122 |
| Review-required mapping only | 5 | 10 |
| **Total** | **438** | **913** |

These categories describe the audited duplicate groups and their associated image records.

### 5.4 Cross-Split Duplicate Resolution

When an exact duplicate image appeared in multiple splits, the pipeline selected the strictest split according to this priority:

1. Test
2. Validation
3. Training

This means that if an identical image appeared in both training and test data, the test assignment was retained for the duplicate group.

The same rule was applied to other cross-split duplicate combinations.

This prevents an identical image file from being included in multiple final dataset splits.

### 5.5 Label Conflict Handling

Duplicate groups with conflicting canonical class labels were not assigned an arbitrary class.

Instead, conflicting groups were quarantined for review.

This prevents potentially incorrect labels from entering the supervised training dataset.

---

## 6. Training Eligibility and Filtering

Not every source image was suitable for the final supervised classification dataset.

The eligibility pipeline evaluated duplicate groups using their label-mapping status, canonical class consistency, and other validation conditions.

Images were classified into four decision categories.

### 6.1 Eligibility Decision Summary

| Decision | Image Groups |
|---|---:|
| Eligible | 64,867 |
| Excluded: Ineligible label | 8,581 |
| Quarantined: Mapping review | 1,151 |
| Quarantined: Label conflict | 307 |
| **Total** | **74,906** |

### 6.2 Eligible Images

A group was eligible when it satisfied the required conditions for supervised training.

Eligible groups were included in the final unified manifest with:

- A valid image path
- A canonical class
- A resolved dataset split
- A representative dataset
- Source provenance information

### 6.3 Excluded Images

Images associated with ineligible labels were excluded from the supervised classification dataset.

This primarily prevents generic or insufficiently specified labels from being treated as reliable disease or healthy categories.

### 6.4 Quarantined Images

Groups requiring further investigation were quarantined rather than automatically included.

Two important quarantine categories were:

- Mapping review: Labels requiring further taxonomy review.
- Label conflict: Duplicate groups containing conflicting canonical labels.

Keeping these groups separate makes the final training dataset more reliable and allows uncertain cases to be reviewed later.

---

## 7. Unified Dataset Statistics

After taxonomy harmonization, duplicate handling, and eligibility filtering, the final unified dataset contains:

| Metric | Final Value |
|---|---:|
| Total source records | 75,381 |
| Unique SHA-256 hash groups | 74,906 |
| Eligible unique images | **64,867** |
| Excluded unique images | 10,039 |
| Training-eligible classes | **76** |
| Missing source image files | 0 |
| Records without valid hashes | 0 |

### 7.1 Final Dataset Split Distribution

The eligible dataset was divided into training, validation, and test splits.

| Split | Images | Percentage |
|---|---:|---:|
| Training | 45,460 | 70.1% |
| Validation | 9,275 | 14.3% |
| Test | 10,132 | 15.6% |
| **Total** | **64,867** | **100%** |

The split distribution is based on the resolved source split assignments after duplicate-group handling.

### 7.2 Representative Dataset Distribution

The following table shows the representative dataset assigned to eligible images.

| Representative Dataset | Images |
|---|---:|
| PlantVillage | 54,283 |
| PlantWild | 9,432 |
| PlantDoc | 1,152 |
| **Total** | **64,867** |

**Source attribution note:** Representative dataset counts identify the dataset selected to represent each eligible image. Source provenance counts include every dataset associated with an eligible image. Therefore, provenance counts can overlap and should not be summed to calculate the number of unique images.

For PlantWild, 9,432 images have PlantWild as their representative dataset, while 9,481 eligible images include PlantWild in their source provenance.

---

## 8. Split Assignment and Leakage Prevention

The unified dataset preserves the original split assignments provided by the source datasets rather than randomly reassigning all images.

The split sources are:

- **PlantVillage:** Existing training, validation, and test manifests.
- **PlantDoc:** Split information from `plantdoc_manifest_train_val_test.csv`.
- **PlantWild:** Split codes from `trainval.txt`.

For PlantWild, the split codes are interpreted as:

| Original Code | Unified Split |
|---|---|
| 0 | Test |
| 1 | Training |
| 2 | Validation |

Split names are normalized into the following categories:

- `train` → Training
- `val`, `valid`, and `validation` → Validation
- `test` → Test

### 8.1 Duplicate-Aware Split Resolution

All records are grouped by SHA-256 hash.

When identical images occur across multiple source datasets or splits, the strictest holdout split is selected using the following priority:

1. Test
2. Validation
3. Training

The selected split is recorded in the unified manifest.

The `split_resolution` field records whether a group retained a single source split or required duplicate-aware holdout resolution.

Examples include:

- `single_source_split`
- `holdout_priority_test`
- `holdout_priority_validation`
- `holdout_priority_train`

This procedure ensures that exact duplicate files are not distributed across multiple final splits.

**Important limitation:** SHA-256 hashing detects exact file duplicates. It does not guarantee the detection of near-duplicate or visually similar images.

---

## 9. Dataset Validation

After generating the unified dataset, validation checks were performed to verify the consistency and integrity of the resulting manifests.

The validation process checked:

1. Source record counts.
2. Unique hash-group counts.
3. Eligible and excluded image counts.
4. Missing source image files.
5. Missing candidate image files.
6. Duplicate hashes in the eligible manifest.
7. Duplicate hashes in the candidate manifest.
8. Class distribution across dataset splits.
9. Presence of training, validation, and test samples for eligible classes.

### 9.1 Validation Results

| Validation Check | Result |
|---|---|
| Source records | 75,381 |
| Unique hash groups | 74,906 |
| Eligible images | 64,867 |
| Excluded images | 10,039 |
| Invalid records | 0 |
| Missing source files | 0 |
| Missing candidate files | 0 |
| Unique eligible hashes | Passed |
| Unique candidate hashes | Passed |
| Eligible classes | 76 |
| Classes without training images | 0 |
| Classes without validation images | 0 |
| Classes without test images | 0 |
| Classes with fewer than 10 test images | 1 |
| Overall validation | **Passed** |

All recorded validation checks passed.

One eligible class has fewer than ten test images. This is important when interpreting per-class evaluation metrics because a small test sample can make the measured performance less stable.

---

## 10. Generated Metadata and Audit Files

The dataset preparation pipeline generates metadata files to support reproducibility, traceability, model training, and future dataset updates.

Important files include:

| File | Purpose |
|---|---|
| `source_class_mapping.csv` | Maps original source classes to taxonomy decisions. |
| `unified_taxonomy.json` | Stores the unified taxonomy and label-mapping rules. |
| `unified_class_mapping.json` | Stores the final class-to-index mapping. |
| `unified_manifest_candidates.csv` | Contains candidate duplicate groups and eligibility decisions. |
| `unified_manifest_eligible.csv` | Contains the final eligible dataset records. |
| `unified_dataset_build_summary.json` | Stores dataset construction statistics. |
| `unified_validation_summary.json` | Stores dataset validation results. |
| `unified_source_class_coverage_summary.json` | Summarizes source and class coverage. |
| `unified_source_split_coverage.csv` | Summarizes source provenance across splits. |
| `duplicate_group_summary.csv` | Contains duplicate-group audit information. |
| `duplicate_issue_combination_summary.csv` | Summarizes duplicate issue categories. |
| `duplicate_training_eligibility_audit.csv` | Records duplicate-group training eligibility details. |

These files provide an audit trail for the dataset construction process and help maintain consistency between training, evaluation, and inference.

---

## 11. Final Dataset Outcome

The dataset preparation process produced a unified multi-source dataset with:

- **64,867 eligible images**
- **76 training-eligible classes**
- Images from PlantVillage, PlantDoc, and PlantWild
- Standardized canonical class labels
- Exact duplicate detection using SHA-256
- Duplicate-aware split resolution
- Quarantine handling for uncertain mappings and label conflicts
- Training, validation, and test manifests
- Metadata and validation summaries for traceability

The resulting dataset provides the foundation for training the PlantDiseaseAI ResNet50 classification model.

The unified dataset is designed to support further development, including improved generalization to real-world plant images, feedback-driven model improvement, and the eventual deployment of a farmer-facing plant disease detection application.

---

## 12. Limitations and Future Improvements

Although the dataset preparation pipeline performs taxonomy harmonization, duplicate detection, and validation, several improvements remain possible.

### Current Limitations

1. SHA-256 hashing detects exact file duplicates but not all near-duplicate images.
2. Some source classes require additional manual or expert taxonomy review.
3. The number of images varies across classes and source datasets.
4. Some classes have limited test samples.
5. Dataset source distributions are imbalanced, with PlantVillage contributing most of the eligible images.

### Future Improvements

1. Introduce perceptual hashing or image-embedding similarity search to identify near-duplicate images.
2. Review quarantined label mappings and label conflicts.
3. Expand underrepresented crop and disease categories.
4. Improve class balance where appropriate.
5. Add automated dataset quality checks to future dataset updates.
6. Incorporate verified farmer feedback into the dataset improvement pipeline.
7. Maintain versioned dataset manifests and taxonomy mappings to track changes over time.

The long-term objective is to maintain a reliable and continuously improvable dataset that supports the development of a robust, feedback-driven plant disease detection system.