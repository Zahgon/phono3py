"""Phono3py command option and conf file parser."""

# Copyright (C) 2015 Atsushi Togo
# All rights reserved.
#
# This file is part of phono3py.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
# * Redistributions of source code must retain the above copyright
#   notice, this list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright
#   notice, this list of conditions and the following disclaimer in
#   the documentation and/or other materials provided with the
#   distribution.
#
# * Neither the name of the phonopy project nor the names of its
#   contributors may be used to endorse or promote products derived
#   from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

from __future__ import annotations

import argparse
import os
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from phonopy.cui.settings import ConfParser, Settings, fracval


class Phono3pySettings(Settings):
    """Setting parameter container."""

    def __init__(self, load_phono3py_yaml: bool = False) -> None:
        """Init method."""
        super().__init__(load_phonopy_yaml=load_phono3py_yaml)
        self.boundary_mfp: float = (
            1.0e6  # In micrometer. Value is for avoiding divergence.
        )
        self.constant_averaged_pp_interaction: float | None = None
        self.create_forces_fc2: list[str] | None = None
        self.create_forces_fc3: list[str] | None = None
        self.create_forces_fc3_file: str | os.PathLike | None = None
        self.cutoff_fc3_distance: float | None = None
        self.cutoff_pair_distance: float | None = None
        self.grid_addresses: NDArray[np.int64] | None = None
        self.grid_points: NDArray[np.int64] | None = None
        self.grid_matrix: NDArray[np.int64] | None = None
        self.ion_clamped: bool = False
        self.is_bterta: bool = False
        self.is_compact_fc: bool = True
        self.is_fc3_r0_average: bool = True
        self.is_full_pp: bool = False
        self.is_gruneisen: bool = False
        self.is_imag_self_energy: bool = False
        self.is_isotope: bool = False
        self.is_joint_dos: bool = False
        self.is_kappa_star: bool = True
        self.is_lbte: bool = False
        self.is_N_U: bool = False
        self.is_plusminus_displacement_fc2: bool | Literal["auto"] = "auto"
        self.is_real_self_energy: bool = False
        self.is_reducible_collision_matrix: bool = False
        self.is_spectral_function: bool = False
        self.is_symmetrize_fc2: bool = False
        self.is_symmetrize_fc3_q: bool = False
        self.is_symmetrize_fc3_r: bool = False
        self.is_tetrahedron_method: bool = False
        self.lapack_zheev_uplo: Literal["L", "U"] = "L"
        self.mass_variances: list[float] | None = None
        self.max_freepath: float | None = None
        self.num_points_in_batch: int | None = None
        self.read_collision: str | list[int] | None = None
        self.read_fc2: bool = load_phono3py_yaml
        self.read_fc3: bool = load_phono3py_yaml
        self.read_elph: int | None = None
        self.read_gamma: bool = False
        self.read_phonon: bool = False
        self.read_pp: bool = False
        self.output_yaml_filename: str | os.PathLike | None = None
        self.phonon_supercell_matrix: NDArray[np.int64] | None = None
        self.pinv_cutoff: float | None = None
        self.pinv_solver: int = 0
        self.pinv_method: int = 0
        self.pp_conversion_factor: float | None = None
        self.random_displacements_fc2: int | Literal["auto"] | None = None
        self.scattering_event_class: int | None = None  # scattering event class 1 or 2
        self.sigma_cutoff_width: float | None = None
        self.solve_collective_phonon: bool = False
        self.show_symfc_memory_usage: bool = False
        self.use_symfc_projector: bool = False
        self.symfc_memory_size: float | None = None
        self.subtract_forces: str | None = None
        self.subtract_forces_fc2: str | None = None
        self.temperatures: list[float] | None = None
        self.transport_type: str | None = None
        self.use_ave_pp: bool = False
        self.use_grg: bool = False
        self.use_legacy_backend: bool = False
        self.write_collision: bool = False
        self.write_gamma_detail: bool = False
        self.write_gamma: bool = False
        self.write_phonon: bool = False
        self.write_pp: bool = False
        self.write_LBTE_solution: bool = False


class Phono3pyConfParser(ConfParser[Phono3pySettings]):
    """Phonopy conf parser.

    Attributes
    ----------
    settings : Phono3pySettings
        Phono3py settings container.
    confs : dict
        Dictionary of settings read from conf file or command options.

    """

    def __init__(
        self,
        filename: str | os.PathLike | None = None,
        args: argparse.Namespace | None = None,
        load_phono3py_yaml: bool = False,
    ) -> None:
        """Init method."""
        super().__init__()
        if filename is not None:
            self._read_file(filename)
        if args is not None:
            self._read_options(args)
        self._parse_conf()
        self.settings = Phono3pySettings(load_phono3py_yaml=load_phono3py_yaml)
        self._set_settings(self.settings)



