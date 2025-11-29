# ADCA: Artifact-Based Dataset Creativity Assessment

Companion repository for the NeurIPS 2025 workshop paper:

> Harrison Sims, Gabriel Ganberg, Robert McCormack, Svitlana Volkova.  
> **ADCA: Artifact-Based Dataset Creativity Assessment.**  
> NeurIPS 2025 Workshop on Evaluating the Evolving LLM Lifecycle.

This repository contains two directories:
- **`\src`:** contains all of the relevant code for running image dataset generation and creativity evaluation
- **`\data`:** contains three 100-image datasets (low-, forced- and prompted-creativity) which were used to evaluate the ADCA creativity metrics

Each directory has a seperate README file which explains the contents in more detail.

## Overview

The purpose of this project is twofold: to generate image-caption datasets and to present a pipeline for dataset creativity evaluation.

## Creativity Operationalization
The difference between images in a single dataset. Operationalized as three seperate measures:

### Attribute Novelty:
The difference between attributes of the same classification within a single dataset.

### Recombination Novelty:
The frequency of unique combinations of artifacts from different classifications.

### Feature Addition:
The frequency with which extra features are added to images and their uniqueness.

## Set-Up Workflow

1. Install hatch.

2. Run `hatch shell`.

3. Download all of the necessary models from `model_download.py`.


## Suggested citation

If you use content from this repository, please cite the paper and this repository.

**BibTeX (paper):**
```bibtex
@inproceedings{sims2025adca,
  title = {ADCA: Artifact-Based Dataset Creativity Assessment},
  author = {Sims, Harrison and Ganberg, Gabriel and McCormack, Robert and Volkova, Svitlana},
  booktitle = {NeurIPS 2025 Workshop on Evaluating the Evolving LLM Lifecycle},
  year = {2025}
}
```

**BibTeX (repository):**
```bibtex
@misc{adca_repo_2025,
  author  = {Sims, Harrison and Ganberg, Gabriel and McCormack, Robert and Volkova, Svitlana},
  title   = {ADCA: Artifact-Based Dataset Creativity Assessment},
  year    = {2025},
  howpublished     = {\url{https://github.com/harrisonsims/ADCA}}
}
```

## License

The code in this repository is licensed under the MIT License (see LICENSE).
The datasets in the `data/` directory are licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0) (see LICENSE-DATA).