# ADCA Image Datasets

Companion datasets for the NeurIPS 2025 workshop paper:

> Harrison Sims, Gabriel Ganberg, Robert McCormack, Svitlana Volkova.  
> **ADCA: Artifact-Based Dataset Creativity Assessment.**  
> NeurIPS 2025 Workshop on Evaluating the Evolving LLM Lifecycle.

This folder contains three 100-image datasets of pickup trucks in natural environments, generated to evaluate the ADCA creativity metrics:
- **Low-Creativity** (100 images)
- **Prompted-Creativity** (100 images)
- **Forced-Creativity** (100 images)

Each dataset includes a `prompts.csv` which lists the image generation prompts for each image in the dataset.


## Generation

All images were generated at **900×900** resolution using **Kandinsky 2.2** with:
- negative prompt: `"low quality, bad quality"`
- prior guidance scale: `2`
- manual screening for prompt adherence and basic realism

See the paper for full details on generation and evaluation methodology.

## Intended use

- Benchmarking dataset-level creativity/diversity metrics (e.g., ADCA).  
- Comparative evaluation across constrained, prompted, and combinatorial diversity regimes.

## Suggested citation

If you use these datasets, please cite the paper and this repository.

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
@dataset{adca_datasets_2025,
  title   = {ADCA Resources: Evaluation Pipeline, Image Generation Pipeline, and Image Datasets},
  author  = {Sims, Harrison and Ganberg, Gabriel and McCormack, Robert and Volkova, Svitlana},
  year    = {2025},
  url     = {https://github.com/<harrisonsims>/<ADCA_Resources>}
}
```

## Acknowledgements

- Kandinsky 2.2 — image generation
- TinyLlama-1.1B — context prompt generation in low/prompted creativity datasets

## License

This project is licensed under the MIT License — see the LICENSE file for details.