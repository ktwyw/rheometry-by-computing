# License of text, figures, animations, and notebook outputs

Copyright (c) 2026 Yanwei Wang.

The text of the notebooks and documents, the figures, the animations (`docs/images/*.png`,
`docs/images/*.gif`), and the executed notebook outputs in this repository are licensed under
the Creative Commons Attribution 4.0 International license (CC BY 4.0):
https://creativecommons.org/licenses/by/4.0/

You may share and adapt them, including commercially, provided you give appropriate credit
(see `CITATION.cff`), link to the license, and indicate if changes were made.

The source code (the `rheometrics` package, tests, scripts, and notebook code cells) is
licensed under the MIT License; see `LICENSE`.

## Synthetic data policy

This repository contains no measured experimental datasets. Every dataset in the notebooks
is synthetic: generated directly in the notebook from a stated constitutive law, with
reproducible noise from an explicit random seed where noise is added. Parameter values not
taken from a cited source are labeled as assumed.

## Third-party attributions

- **Primary textbook reference:** This project follows the structure of Chapters 5–8 of
  C. W. Macosko, *Rheology: Principles, Measurements, and Applications* (Wiley-VCH, New York,
  1994; ISBN 978-0-471-18575-8). No text, figure, or table from the textbook is reproduced;
  all derivations, code, and figures were written independently.
- **Figure and animation colormap:** The 14-stop diverging palette (`josey2024` / `josey2024_r`)
  implemented in `rheometrics/plotting.py` and used across all figures and animations is adapted
  from S. A. Josey, A. J. S. Meijers, A. T. Blaker, J. P. Grist, J. Mecking, and H. C. Ayres,
  "Record-low Antarctic sea ice in 2023 increased ocean heat loss and storms," *Nature* 636,
  635–639 (2024), [DOI: 10.1038/s41586-024-08368-y](https://doi.org/10.1038/s41586-024-08368-y).
