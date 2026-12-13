# Locked model files

## `locked_model_parameters.json`

All numerical parameters needed for inference, stored at full double precision:

| Key | Content |
|---|---|
| `habitat_rad` | Habitat_Rad: 20 features (`H<k>__<PyRadiomics feature>`), training-cohort mean and SD for z-scoring, L2 logistic regression coefficients and intercept |
| `mil_rad` | MIL_Rad: 18 features (11 predicted likelihood histogram, 7 bag of words), mean, SD, coefficients and intercept |
| `mil_bag_of_words` | Vocabularies (101 probability terms, 2 class terms), feature names and inverse document frequencies estimated in the training cohort |
| `combined_model` | `logit(P) = b0 + b1 * age + b2 * PHabitat + b3 * PMIL` and the decision threshold; `as_reported_in_manuscript` gives the rounded values printed in the article |
| `cnn_weights` | File names, sizes and SHA-256 checksums of the three CNN weight files |

The file contains no patient-level information (no identifiers, no training samples).

**Feature naming note.** Predicted likelihood histogram (PLH) bins are indexed by `int(float(term) * 100)` in binary floating point, so the probability term 0.58 is counted in bin 57 (and 0.57 in bin 56); bin 57 receives no other term. The MIL_Rad feature `Hist_prob_057` in `mil_rad.feature_order` therefore counts the term 0.58: it is the feature reported as `Hist_prob_058` / PLH (0.58), coefficient 0.059, in Supplementary Table S5c. The other 17 MIL_Rad features have the same names here and in that table.

## CNN weights

The ResNet50, DenseNet201 and VGG19 weights are plain PyTorch `state_dict`s (single-logit heads;
no optimizer state or training metadata). They are attached to the GitHub release rather than
stored in the repository; see [`../weights/README.md`](../weights/README.md) for download links and checksums.
