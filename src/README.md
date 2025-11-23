# ADCA Code

Companion code for the NeurIPS 2025 workshop paper:

> Harrison Sims, Gabriel Ganberg, Robert McCormack, Svitlana Volkova.  
> **ADCA: Artifact-Based Dataset Creativity Assessment.**  
> NeurIPS 2025 Workshop on Evaluating the Evolving LLM Lifecycle.

This folder contains code for two seperate workflows.
- **`image_generation`:** for the generation of 100-image datasets based on generated prompts
- **`evaluation`:** for the creativity evaluation of image datasets

## Image Generation Workflow

1. Generate prompts using one of the pre-built prompt  generators.

2. Loop over all of the prompts to generate images with `src/image_generation/imageGen.py`.

3. Manually go thorugh the generated images to ensure realism and prompt adherence.

4. Convert all generated .pngs to .jpg with `src/image_generation/imageCorrector.py`.

## Creativity Evaluation Workflow

1. Load a folder with images in .jpg format.

2. Generate a sentence description for each image using `sentencizer` from `src/evaluation/creativity/artifact_extractor.py`.

3. Add the generated sentences to `src/evaluation/creativity/sentences.py`.

3. Generate a list of dictionaries for each image using `dictionizer` from `src/evaluation/creativity/artifact_extractor.py`.

4. Run the desired tests and extract the desired metrics from `src/evaluation/creativity/creativity.py`

## Intended use

- Dataset Generation: Producing synthetic image datasets (low-creativity, prompted-creativity, and forced-creativity conditions) using Kandinsky 2.2 and LLM-based prompt construction
- Dataset Creativity Evaluation: Artifact extraction, embedding computation, and calculation of the three ADCA metrics (attribute novelty, recombination novelty, and feature addition)

## Suggested citation

If you use this code, please cite the paper and this repository.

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

- blip2caption — image caption generation
- blip2qa — image question answering for season attribution
- facebook_blip (MNLI) — artifact category classification via natural language inference
- laion_clip — semantic embedding of artifact text
- spaCy — noun phrase extraction for artifact identification

## License

This project is licensed under the CC BY 4.0 License — see the LICENSE-DATA file for details.