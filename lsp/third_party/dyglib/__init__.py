"""Vendored subset of DyGLib (https://github.com/yule-BUAA/DyGLib), MIT licence (see LICENSE).

Source commit 3aacc36b94b8d2d8293d70a74fdf6d39089b4163. Copied files:

* ``models/DyGFormer.py``, ``models/MemoryModel.py`` (TGN is ``MemoryModel(model_name='TGN')``;
  this DyGLib version has no separate ``TGN.py``), ``models/modules.py``;
* ``utils/utils.py`` (``NeighborSampler``, ``get_neighbor_sampler``, ``set_random_seed``) and
  ``utils/DataLoader.py`` (only the ``Data`` container it imports).

The only edit is the import paths, which now read ``lsp.third_party.dyglib.*``.
DyGLib's data loading, negative sampling and training scripts are not included.
"""
