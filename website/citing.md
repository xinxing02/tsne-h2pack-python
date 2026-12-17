# Citing

If tsne-h2pack helps your research, please cite the h2-tsne paper ([arXiv:2612.14547](https://arxiv.org/abs/2612.14547)), which describes the method this package implements. You can also cite the software and the H2Pack paper.

```bibtex
@misc{xing2026h2tsne,
  title         = {h2-tsne: Linear-Time t-SNE via H$^2$ Matrix-Vector Multiplication},
  author        = {Xing, Xin},
  year          = {2026},
  eprint        = {2612.14547},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.14547}
}

@software{tsne_h2pack,
  title  = {tsne-h2pack: fast t-SNE for millions of points},
  author = {Xing, Xin},
  year   = {2026},
  url    = {https://github.com/xinxing02/tsne-h2pack-python}
}

@article{huang2020toms,
  title   = {{H2Pack}: High-performance {H}$^2$ Matrix Package for Kernel Matrices Using the Proxy Point Method},
  author  = {Huang, Hua and Xing, Xin and Chow, Edmond},
  journal = {ACM Transactions on Mathematical Software},
  volume  = {47},
  number  = {1},
  pages   = {1--29},
  year    = {2020},
  doi     = {10.1145/3412850}
}
```

## License

tsne-h2pack is released under the MIT License. H2Pack is distributed under its own license in the `H2Pack/` submodule.

The repository also has a [`CITATION.cff`](https://github.com/xinxing02/tsne-h2pack-python/blob/main/CITATION.cff) file, so GitHub's "Cite this repository" button gives the same paper citation.
