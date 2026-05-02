# Research and Publication Notes

## Should the Unpublished Paper Be Added?

Not yet, unless all authors/supervisors approve and the target venue allows public preprints.

For a polished public GitHub repository, the better approach before publication is to include a research summary, architecture diagrams, demo screenshots, and reproducibility notes while keeping the full manuscript private.

## Recommended Public Wording

Use wording like:

> This implementation is part of an ongoing research project on explainable deepfake detection. A manuscript is currently in preparation or under review. Citation details will be added after publication.

Avoid saying the paper is accepted, peer reviewed, or published until that is actually true.

## After Publication

Add:

- Paper title.
- Author list.
- Venue or journal.
- DOI.
- BibTeX citation.
- Link to the publisher page or accepted preprint.
- Any dataset/model artifact links needed for reproducibility.

## Suggested Citation Section

```bibtex
@article{your_key_here,
  title = {Title Goes Here},
  author = {Author Names},
  journal = {Venue Goes Here},
  year = {2026},
  doi = {DOI goes here}
}
```

## Using Diagrams and PPT Material

Your system architecture diagrams are excellent README material. Export them as PNG or SVG and place them in:

```text
docs/assets/
```

Recommended files:

- `docs/assets/system-architecture.png`
- `docs/assets/model-architecture.png`
- `docs/assets/frontend-demo.png`
- `docs/assets/gradcam-example.png`

Do not upload the whole PPT unless it is polished, stripped of private notes, and safe to share. A better GitHub presentation is to extract the best diagrams and screenshots into the README and docs.
